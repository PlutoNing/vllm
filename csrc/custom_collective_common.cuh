#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(USE_ROCM)
typedef __hip_bfloat16 nv_bfloat16;
#endif

#include <iostream>
#include <array>
#include <limits>
#include <map>
#include <unordered_map>
#include <vector>
#include <cstdlib>
#include <cstring>

/*
 * GPU 自定义跨卡集体通信（Custom AllReduce / AllGather / ReduceScatter）公共基础设施头文件。
 * 提供跨卡原子/易失标志位同步栅栏（barrier_at_start / barrier_at_end）、128-bit 向量化打包加载与 FP32 累加原语，
 * 同时兼容 NVIDIA CUDA（PTX 内存序指令）与 AMD ROCm（HIP 系统级内置原子函数）双平台。
 */
namespace vllm {
constexpr int kMaxCustomCollectiveRanks = 16;

#define CUDACHECK(cmd)                                              \
  do {                                                              \
    cudaError_t e = cmd;                                            \
    if (e != cudaSuccess) {                                         \
      printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__, \
             cudaGetErrorString(e));                                \
      exit(EXIT_FAILURE);                                           \
    }                                                               \
  } while (0)

/*
 * 限制参与跨卡栅栏同步的最大线程块（CTA）数量为 36（ROCm 默认取 16）：
 *   1. 防硬件挂死：跨卡自旋栅栏要求所有启动的 CTA 必须同时驻留在 GPU SM 上执行；限制块数远小于单卡 SM 总数可保证 100% 并发驻留；
 *   2. 降总线争用：实测表明少量 CTA 即可打满 NVLink / XGMI 带宽，过多 CTA 同时发起跨卡细粒度事务反而加剧总线仲裁冲突。
 */
constexpr int kMaxBlocks = 36;

#ifndef USE_ROCM
inline constexpr int defaultBlockLimit = 36;
inline CUpointer_attribute rangeStartAddrAttr =
    CU_POINTER_ATTRIBUTE_RANGE_START_ADDR;
#else
inline constexpr int defaultBlockLimit = 16;
inline hipPointer_attribute rangeStartAddrAttr =
    HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR;
#endif

/* 无符号 32 位递增握手计数器（达到上限自然回绕属于 C++ 标准定义行为，不影响相等性轮询）。 */
using FlagType = uint32_t;

/*
 * 存放在每张卡 IPC 共享显存头部（meta_ptrs[rank] 起始处）的跨卡同步信号结构体。
 * 内存对齐与双矩阵隔离设计：
 *   1. alignas(128)：NVIDIA 与 AMD GPU 的 L2 Cache Line / Sector 粒度为 128 字节，强制 128B 对齐使 start、end 与本地 _flag
 *      分处不同缓存行，避免多卡跨链路并发写标志位时发生缓存行伪共享失效；
 *   2. 拆分为 start 与 end 两套独立二维数组：假设快卡 GPU 0 已跑完第 k 次归约的 end 栅栏并立即进入第 k+1 次归约的 start 栅栏写入了 flag+1，
 *      若共用同一套数组，尚停留在第 k 次 end 栅栏轮询等待 == flag 的慢卡 GPU 1 会直接读到 flag+1 而错过相等条件陷入死循环；
 *      隔离为两块物理矩阵后，首尾两次同步互不干扰。
 */
struct Signal {
  alignas(128) FlagType start[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType end[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType _flag[kMaxBlocks]; /* 本卡每个 CTA 私有的单调递增轮次基准值 */
};

/* 单个已注册张量在全组最多 16 张卡上的对应设备虚拟地址表（保存在 GPU 显存 d_rank_data_base_ 数组中供核函数按值拷贝到寄存器）。 */
struct __align__(16) RankData {
  const void* ptrs[kMaxCustomCollectiveRanks];
};

/* 全组所有卡的 Signal 结构体设备指针表（通过 CUDA/HIP IPC 映射后可直接跨卡解引用读写）。 */
struct __align__(16) RankSignals {
  Signal* signals[kMaxCustomCollectiveRanks];
};

/* 按整个数组总字节数自然对齐（如 16 字节对齐）的定长向量容器，促使编译器生成单条 128-bit 向量加载/存储指令（ld.global.v4.u32 / st.global.v4.u32）。 */
template <typename T, int sz>
struct __align__(alignof(T) * sz) array_t {
  T data[sz];
  using type = T;
  static constexpr int size = sz;
};

/*
 * 16 字节（128-bit）向量化打包类型特征：
 *   - P（Packed）：单次跨卡内存读写打包的元素数组（FP32 为 4 个元素，FP16/BF16 为 8 个元素）；
 *   - A（Accumulator）：寄存器内归约求和统一升格使用的 FP32 累加器数组，防止半精度连加损失尾数精度。
 */
template <typename T>
struct packed_t {
  using P = array_t<T, 16 / sizeof(T)>;
  using A = array_t<float, 16 / sizeof(T)>;
};

#define DINLINE __device__ __forceinline__

/* 半精度与单精度标量转换及加法内联封装。 */
DINLINE float upcast_s(half val) { return __half2float(val); }

template <typename T>
DINLINE T downcast_s(float val);
template <>
DINLINE half downcast_s(float val) {
  return __float2half(val);
}

DINLINE half& assign_add(half& a, half b) {
  a = __hadd(a, b);
  return a;
}
DINLINE float& assign_add(float& a, float b) { return a += b; }

#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
DINLINE float upcast_s(nv_bfloat16 val) { return __bfloat162float(val); }
template <>
DINLINE nv_bfloat16 downcast_s(float val) {
  return __float2bfloat16(val);
}
DINLINE nv_bfloat16& assign_add(nv_bfloat16& a, nv_bfloat16 b) {
  a = __hadd(a, b);
  return a;
}
#endif

template <typename T, int N>
DINLINE array_t<T, N>& packed_assign_add(array_t<T, N>& a, array_t<T, N> b) {
#pragma unroll
  for (int i = 0; i < N; i++) {
    assign_add(a.data[i], b.data[i]);
  }
  return a;
}

template <typename T, int N>
DINLINE array_t<float, N> upcast(array_t<T, N> val) {
  if constexpr (std::is_same<T, float>::value) {
    return val;
  } else {
    array_t<float, N> out;
#pragma unroll
    for (int i = 0; i < N; i++) {
      out.data[i] = upcast_s(val.data[i]);
    }
    return out;
  }
}

template <typename O>
DINLINE O downcast(array_t<float, O::size> val) {
  if constexpr (std::is_same<typename O::type, float>::value) {
    return val;
  } else {
    O out;
#pragma unroll
    for (int i = 0; i < O::size; i++) {
      out.data[i] = downcast_s<typename O::type>(val.data[i]);
    }
    return out;
  }
}

#if !defined(USE_ROCM)

/*
 * CUDA 平台系统域（.sys，覆盖跨 NVLink/PCIe 的所有对端 GPU）Release 标志写入：
 * 保证本 CTA 在此之前写往共享显存的所有中间归约数据对全系统完全可见后，对端 GPU 才能观察到 flag 值更新。
 */
static DINLINE void st_flag_release(FlagType* flag_addr, FlagType flag) {
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(flag),
               "l"(flag_addr));
  #else
  asm volatile("membar.sys; st.volatile.global.u32 [%1], %0;" ::"r"(flag),
               "l"(flag_addr));
  #endif
}

/*
 * CUDA 平台系统域 Acquire 标志读取：
 * 一旦读到对端发布的最新 flag，使本地过期的 L1 Cache 失效，确保后续从对端显存拉取到最新写入的载荷。
 */
static DINLINE FlagType ld_flag_acquire(FlagType* flag_addr) {
  FlagType flag;
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(flag)
               : "l"(flag_addr));
  #else
  asm volatile("ld.volatile.global.u32 %0, [%1]; membar.gl;"
               : "=r"(flag)
               : "l"(flag_addr));
  #endif
  return flag;
}

/* 绕过 L1 Cache 的轻量级 volatile 全局写入与读取（用于无需保证前序跨卡内存可见性的核函数入口栅栏与末级退出栅栏）。 */
static DINLINE void st_flag_volatile(FlagType* flag_addr, FlagType flag) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(flag), "l"(flag_addr));
}

static DINLINE FlagType ld_flag_volatile(FlagType* flag_addr) {
  FlagType flag;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(flag)
               : "l"(flag_addr));
  return flag;
}

/*
 * 核函数入口处的跨卡同号 CTA 对齐栅栏（第 blockIdx.x 号块只等其余所有卡的第 blockIdx.x 号块）：
 *   1. 本卡输入张量是由同一个 CUDA Stream 上的前序算子（或 cudaMemcpyAsync）写入的，Stream 边界本身已保证本卡内存就绪，故只需轻量 st/ld_flag_volatile；
 *   2. 前 ngpus 个线程并行执行：第 i 号线程负责向第 i 号卡的 start[blockIdx.x][rank] 推入最新轮次号 flag，并自旋等待本卡的 start[blockIdx.x][i] 变为 flag；
 *   3. 块内 __syncthreads() 汇聚后由 0 号线程更新本地轮次游标 _flag[blockIdx.x]，随后全块线程即可安全跨卡读取对端输入。
 */
template <int ngpus>
DINLINE void barrier_at_start(const RankSignals& sg, Signal* self_sg,
                              int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->start[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->start[blockIdx.x][threadIdx.x];
    st_flag_volatile(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag);
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus>
DINLINE void barrier_at_start_release(const RankSignals& sg, Signal* self_sg,
                                      int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->start[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->start[blockIdx.x][threadIdx.x];
    st_flag_release(peer_counter_ptr, flag);
    while (ld_flag_acquire(self_counter_ptr) != flag);
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

/*
 * 阶段间或核函数末尾的跨卡同步栅栏（操作独立的 end 计数器矩阵）：
 *   - 当 final_sync == false（用于 2-stage 归约第一阶段与第二阶段之间）：先 __syncthreads() 确保全块写完本地 tmp_out，
 *     再用带系统内存序的 st_flag_release / ld_flag_acquire 确保对端第二阶段能读到最新的 tmp_out；
 *   - 当 final_sync == true（用于 1-stage 归约或 AG/RS 核函数退出前）：仅需确认所有对端 CTA 都已读完本卡输入（防止本卡迅速启动下一个算子覆写输入缓冲），
 *     无需跨卡数据可见性屏障，故改用延迟更低的 volatile 读写并省去尾部的块内 __syncthreads()。
 */
template <int ngpus, bool final_sync = false>
DINLINE void barrier_at_end(const RankSignals& sg, Signal* self_sg, int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->end[blockIdx.x][threadIdx.x];
    if constexpr (!final_sync) {
      st_flag_release(peer_counter_ptr, flag);
      while (ld_flag_acquire(self_counter_ptr) != flag);
    } else {
      st_flag_volatile(peer_counter_ptr, flag);
      while (ld_flag_volatile(self_counter_ptr) != flag);
    }
  }
  if constexpr (!final_sync) __syncthreads();

  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

#else

/* AMD ROCm 平台等价的跨卡栅栏实现：使用 HIP 编译器内置的 __scoped_atomic_store_n / load_n（配合构造期分配的 hipDeviceMallocUncached 细粒度一致性显存）。 */
template <int ngpus>
DINLINE void barrier_at_start(const RankSignals& sg, Signal* self_sg,
                              int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    __scoped_atomic_store_n(&sg.signals[threadIdx.x]->start[blockIdx.x][rank],
                            flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    while (__scoped_atomic_load_n(&self_sg->start[blockIdx.x][threadIdx.x],
                                  __ATOMIC_RELAXED,
                                  __MEMORY_SCOPE_DEVICE) < flag);
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus>
DINLINE void barrier_at_start_release(const RankSignals& sg, Signal* self_sg,
                                      int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    __scoped_atomic_store_n(&sg.signals[threadIdx.x]->start[blockIdx.x][rank],
                            flag, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    while (__scoped_atomic_load_n(&self_sg->start[blockIdx.x][threadIdx.x],
                                  __ATOMIC_ACQUIRE,
                                  __MEMORY_SCOPE_DEVICE) < flag);
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus, bool final_sync = false>
DINLINE void barrier_at_end(const RankSignals& sg, Signal* self_sg, int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    __scoped_atomic_store_n(&sg.signals[threadIdx.x]->end[blockIdx.x][rank],
                            flag,
                            final_sync ? __ATOMIC_RELAXED : __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_SYSTEM);
    while (
        __scoped_atomic_load_n(&self_sg->end[blockIdx.x][threadIdx.x],
                               final_sync ? __ATOMIC_RELAXED : __ATOMIC_ACQUIRE,
                               __MEMORY_SCOPE_DEVICE) < flag);
  }
  if constexpr (!final_sync) __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

#endif

/*
 * 从全组 ngpus 张卡的对应第 idx 个 16 字节向量包地址处拉取数据，统一升格为 FP32 顺序累加后再转回目标类型 P 返回。
 * 注意调用方若按统一固定下标顺序 0 .. ngpus-1 传入 ptrs，可保证所有卡的浮点累加顺序严格相同，输出逐位一致。
 */
template <typename P, int ngpus, typename A>
DINLINE P packed_reduce(const P* ptrs[], int idx) {
  A tmp = upcast(ptrs[0][idx]);
#pragma unroll
  for (int i = 1; i < ngpus; i++) {
    packed_assign_add(tmp, upcast(ptrs[i][idx]));
  }
  return downcast<P>(tmp);
}

}  // namespace vllm
