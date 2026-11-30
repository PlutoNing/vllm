#include "cpu/cpu_types.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__powerpc64__)
  #include <atomic>
#endif

/*
 * CPU 多进程 POSIX 共享内存（/dev/shm）无锁双缓冲集体通信与点对点传输引擎。
 * 上游调用方为 vllm/distributed/device_communicators/cpu_communicator.py 中的 _CPUSHMDistributed，
 * 通过 csrc/cpu/torch_bindings.cpp 注册为 torch.ops._C 下的 7 个自定义算子：
 *   - 控制面建链：init_shm_manager -> join_shm_manager；
 *   - 集体通信：shm_allreduce、shm_gather、shm_all_gather；
 *   - 点对点张量列表传输（服务 CPU PP 流水线）：shm_send_tensor_list、shm_recv_tensor_list。
 */
namespace {
/* 单个通信组最多支持 8 个本地 CPU 进程（如 2/4/8 路 NUMA 节点切分 TP）。 */
#define MAX_SHM_RANK_NUM 8
/* 每个 OpenMP 工作线程独享 4 MiB 共享内存数据区，对半切分为两个 2 MiB 槽位做乒乓双缓冲。 */
#define PER_THREAD_SHM_BUFFER_BYTES (4 * 1024 * 1024)
static_assert(PER_THREAD_SHM_BUFFER_BYTES % 2 == 0);
/* 双缓冲第二槽位的字节偏移量：4 MiB >> 1 = 2 MiB (0x200000)。 */
#define PER_THREAD_SHM_BUFFER_OFFSET (PER_THREAD_SHM_BUFFER_BYTES >> 1)
/* 多线程切分数据的最小对齐粒度（256 字节 = 4 条 64B 缓存行），同时保证 P2P 头部的 192B TensorListMeta 完整落在 0 号线程首个切块内。 */
#define MIN_THREAD_PROCESS_SIZE (256)
/* 单次点对点发送允许打包的最大张量数（含 C++ 头部 TensorListMeta 张量与 Python 尾部 key_size 张量，故业务张量最多 6 个）。 */
#define MAX_P2P_SEND_TENSOR_NUM 8

/* 将元素标量类型映射为每次处理 16 个元素的 512-bit / 256-bit SIMD 向量封装类型（定义于 cpu_types.hpp）。 */
template <typename scalar_t>
struct KernelVecType {
  using scalar_vec_t = void;
};

template <>
struct KernelVecType<float> {
  using scalar_vec_t = vec_op::FP32Vec16;
};

template <>
struct KernelVecType<c10::BFloat16> {
  using scalar_vec_t = vec_op::BF16Vec16;
};

template <>
struct KernelVecType<c10::Half> {
  using scalar_vec_t = vec_op::FP16Vec16;
};

/*
 * 单个 OpenMP 线程在共享内存头部的跨进程同步控制块（总大小严格凑齐 64B 缓存行的整数倍，消除线程间伪共享）。
 * 每个进程创建的共享内存段开头连续排列着 thread_num 个 ThreadSHMContext，对端进程 mmap 后直接跨进程读取其中的时间戳字段。
 *
 * 两套下标（[0] 与 [1]）的通道隔离设计：
 *   - 集体通信（allreduce / gather / all_gather）：所有进程保持默认的 local_stamp_buffer_idx = 0, remote_stamp_buffer_idx = 0，共用通道 0；
 *   - 点对点通信（send / recv）：发送方设为 local=0, remote=1，接收方设为 local=1, remote=0，将双向握手的读写状态拆到两个独立通道，
 *     防止同一个组内混合执行集体通信与点对点通信（或连续双向收发）时时间戳互相污染。
 */
struct ThreadSHMContext {
#if defined(__aarch64__) || defined(__powerpc64__)
  /*
   * AArch64 与 PowerPC 采用弱内存序（Weak Memory Ordering）模型，普通读写可能被硬件乱序重排，
   * 因此必须使用无锁原子变量配合 store-release（生产者写完数据再发布时间戳）与 load-acquire（消费者读到时间戳后再读数据）。
   */
  std::atomic<char> _curr_thread_stamp[2];
  std::atomic<char> _ready_thread_stamp[2];
  static_assert(std::atomic<char>::is_always_lock_free);
#else
  /* x86_64 / s390x 具备较强的 TSO（Total Store Order）内存序，使用 volatile 阻止编译器寄存器缓存，并在写入前显式插入 _mm_mfence()。 */
  volatile char _curr_thread_stamp[2];
  volatile char _ready_thread_stamp[2];
#endif
  int local_stamp_buffer_idx;
  int remote_stamp_buffer_idx;
  int thread_id;
  int thread_num;
  int rank;
  int group_size;
  size_t _spinning_count;
  int swizzled_ranks[MAX_SHM_RANK_NUM];
  void* thread_shm_ptrs[MAX_SHM_RANK_NUM];
  ThreadSHMContext* shm_contexts[MAX_SHM_RANK_NUM];
  size_t _thread_buffer_mask[2];
  /* 填充 40 字节使 sizeof(ThreadSHMContext) 恰好对齐到 64 字节缓存行整数倍（静态断言校验）。 */
  char _padding2[40];

  /*
   * 在共享内存预分配槽位上通过 placement new 原地初始化第 thread_id 号线程的上下文。
   * 初始状态算账：_curr_thread_stamp = 1（代表正在准备第 1 轮迭代），_ready_thread_stamp = 0（尚无任何数据就绪），
   * _thread_buffer_mask = 0（初始指向双缓冲的前半段偏移 0）。
   */
  ThreadSHMContext(const int thread_id, const int thread_num, const int rank,
                   const int group_size, void* thread_shm_ptr)
      : local_stamp_buffer_idx(0),
        remote_stamp_buffer_idx(0),
        thread_id(thread_id),
        thread_num(thread_num),
        rank(rank),
        group_size(group_size),
        _spinning_count(0) {
    static_assert(sizeof(ThreadSHMContext) % 64 == 0);
    TORCH_CHECK(group_size <= MAX_SHM_RANK_NUM);
    TORCH_CHECK((size_t)this % 64 == 0);
    TORCH_CHECK((size_t)thread_shm_ptr % 64 == 0);
#if defined(__aarch64__) || defined(__powerpc64__)
    _curr_thread_stamp[0].store(1, std::memory_order_relaxed);
    _curr_thread_stamp[1].store(1, std::memory_order_relaxed);
    _ready_thread_stamp[0].store(0, std::memory_order_relaxed);
    _ready_thread_stamp[1].store(0, std::memory_order_relaxed);
#else
    _curr_thread_stamp[0] = 1;
    _curr_thread_stamp[1] = 1;
    _ready_thread_stamp[0] = 0;
    _ready_thread_stamp[1] = 0;
#endif
    _thread_buffer_mask[0] = 0;
    _thread_buffer_mask[1] = 0;
    /*
     * 预计算错峰访问顺序表 swizzled_ranks[i] = (i + rank) % group_size：
     * 例如 4 进程时，rank 0 依次访问 [0, 1, 2, 3]，rank 1 依次访问 [1, 2, 3, 0]。
     * 这样在跨进程轮询和拉取共享内存时，所有进程不会在同一时刻集中争抢 rank 0 所在 NUMA 节点的内存控制器带宽。
     */
    for (int i = 0; i < MAX_SHM_RANK_NUM; ++i) {
      shm_contexts[i] = nullptr;
      thread_shm_ptrs[i] = nullptr;
      swizzled_ranks[i] = (i + rank) % group_size;
    }
    /* 先登记本进程自身（rank）的控制块指针与线程专属数据区基地址；其余对端 rank 待 join() 阶段填入。 */
    set_context(rank, this, thread_shm_ptr);
  }

  /* 切换本地与远端使用的时间戳/双缓冲掩码通道下标（P2P 收发前调用）。 */
  void set_stamp_buffer_idx(int local, int remote) {
    local_stamp_buffer_idx = local;
    remote_stamp_buffer_idx = remote;
  }

  /* 将目标进程 rank 映射进来的同名线程（相同 thread_id）的控制块与数据缓冲区基址存入本地路由数组。 */
  void set_context(int rank, ThreadSHMContext* ptr, void* thread_shm_ptr) {
    TORCH_CHECK(rank < MAX_SHM_RANK_NUM);
    TORCH_CHECK(ptr);
    TORCH_CHECK(thread_shm_ptr);
    TORCH_CHECK_EQ(ptr->thread_num, thread_num);
    TORCH_CHECK_EQ(ptr->thread_id, thread_id);
    shm_contexts[rank] = ptr;
    thread_shm_ptrs[rank] = thread_shm_ptr;
  }

  /*
   * 获取指定 rank 当前轮次正在使用的 2 MiB 双缓冲半区起始指针：
   * 利用位与掩码无分支计算偏移——当 _thread_buffer_mask 为 0 时偏移为 0（前半区 [0, 2MB)）；
   * 当 _thread_buffer_mask 为全 1 (0xFFFFFFFFFFFFFFFF) 时偏移为 PER_THREAD_SHM_BUFFER_OFFSET（后半区 [2MB, 4MB)）。
   */
  template <typename T>
  T* get_thread_shm_ptr(int rank) {
    return reinterpret_cast<T*>(
        reinterpret_cast<int8_t*>(thread_shm_ptrs[rank]) +
        (PER_THREAD_SHM_BUFFER_OFFSET &
         _thread_buffer_mask[local_stamp_buffer_idx]));
  }

  /* 每完成一轮 2 MiB 分块传输后，将掩码按位异或全 1，在 0 与 0xFFFFFFFFFFFFFFFF 之间翻转以切换乒乓缓冲区。 */
  void next_buffer() {
    _thread_buffer_mask[local_stamp_buffer_idx] ^= 0xFFFFFFFFFFFFFFFF;
  }

  /* 带 acquire 语义读取当前轮次推进时间戳 _curr_thread_stamp（表示该线程目前已走到第几轮分块）。 */
  char get_curr_stamp(int idx) const {
#if defined(__aarch64__) || defined(__powerpc64__)
    return _curr_thread_stamp[idx].load(std::memory_order_acquire);
#else
    return _curr_thread_stamp[idx];
#endif
  }

  /* 带 acquire 语义读取数据就绪时间戳 _ready_thread_stamp（表示该线程最新已完整写入共享内存的是第几轮分块）。 */
  char get_ready_stamp(int idx) const {
#if defined(__aarch64__) || defined(__powerpc64__)
    return _ready_thread_stamp[idx].load(std::memory_order_acquire);
#else
    return _ready_thread_stamp[idx];
#endif
  }

  /* 本轮消费完毕、准备迈入下一轮分块前调用：插入内存屏障确保先前对对端缓冲区的读取彻底完成后，将 _curr_thread_stamp 加 1（8位有符号/无符号自然回绕）。 */
  void next_stamp() {
#if defined(__aarch64__) || defined(__powerpc64__)
    _curr_thread_stamp[local_stamp_buffer_idx].fetch_add(
        1, std::memory_order_release);
#else
    _mm_mfence();
    _curr_thread_stamp[local_stamp_buffer_idx] += 1;
#endif
  }

  /* 本线程将本轮分块数据全部拷入本地共享内存后调用：先刷空写缓冲（release / mfence），再令 _ready_thread_stamp 追平 _curr_thread_stamp，通知对端可读。 */
  void commit_ready_stamp() {
#if defined(__aarch64__) || defined(__powerpc64__)
    _ready_thread_stamp[local_stamp_buffer_idx].store(
        _curr_thread_stamp[local_stamp_buffer_idx].load(
            std::memory_order_relaxed),
        std::memory_order_release);
#else
    _mm_mfence();
    _ready_thread_stamp[local_stamp_buffer_idx] =
        _curr_thread_stamp[local_stamp_buffer_idx];
#endif
  }

  int get_swizzled_rank(int idx) { return swizzled_ranks[idx]; }

  /* 按错峰顺序遍历除自身外的所有对端 rank（idx 从 1 到 group_size - 1），逐个自旋等待其满足谓词条件 cond。 */
  template <typename Cond>
  void wait_for_all(Cond&& cond) {
    for (int idx = 1; idx < group_size; ++idx) {
      int rank = get_swizzled_rank(idx);
      wait_for_one(rank, std::forward<Cond>(cond));
    }
  }

  /*
   * 针对单个对端 rank 的用户态忙等待（Spin-Wait）原语：
   * 循环读取本端与对端的 curr/ready 时间戳交给 cond 判定；未就绪时执行架构专属的低功耗流水线暂停指令
   * （x86 _mm_pause、ARM yield、PowerPC 低优先级提示 or 1,1,1），降低超线程资源争用与内存总线探测风暴。
   */
  template <typename Cond>
  void wait_for_one(int rank, Cond&& cond) {
    ThreadSHMContext* rank_ctx = shm_contexts[rank];
    for (;;) {
      char local_curr_stamp = get_curr_stamp(local_stamp_buffer_idx);
      char local_ready_stamp = get_ready_stamp(local_stamp_buffer_idx);
      char rank_curr_stamp = rank_ctx->get_curr_stamp(remote_stamp_buffer_idx);
      char rank_ready_stamp =
          rank_ctx->get_ready_stamp(remote_stamp_buffer_idx);
      if (cond(local_curr_stamp, local_ready_stamp, rank_curr_stamp,
               rank_ready_stamp)) {
        break;
      }
      ++_spinning_count;
#if defined(__aarch64__)
      __asm__ __volatile__("yield");
#elif defined(__powerpc64__)
      __asm__ __volatile__("or 1,1,1");
#else
      _mm_pause();
#endif /* __aarch64__ */
    }
  }

  /*
   * 双缓冲防覆盖（防快进程套圈踩踏）判定函数：
   * 因为只有 2 个乒乓缓冲区（轮次 k 与轮次 k+2 复用同一半区），当快进程走到第 k+2 轮（local_curr_stamp == rank_curr_stamp + 2）准备写缓冲区时，
   * 若慢进程还停留在第 k 轮（rank_curr_stamp）尚未读完并调用 next_stamp() 推进到 k+1，快进程必须在此等待，否则会覆写慢进程正在读取的半区数据。
   */
  static bool check_no_buffer_conflict(char local_curr_stamp,
                                       char local_ready_stamp,
                                       char rank_curr_stamp,
                                       char rank_ready_stamp) {
    char temp = rank_curr_stamp + 2;
    return local_curr_stamp != temp;
  }

  /*
   * 对端数据就绪判定函数：
   * 当本线程处于第 k 轮（local_curr_stamp == k）等待读取对端第 k 轮数据时：
   *   - 若对端刚提交第 k 轮（rank_ready_stamp == k），数据已就绪；
   *   - 若对端速度更快，不仅完成了第 k 轮甚至已经把第 k+1 轮写入了另一半乒乓缓冲区（rank_ready_stamp == k + 1），
   *     由于双缓冲隔离，第 k 轮所在的当前半区数据依然完好无损（对端要到 k+2 轮才会被上方 check_no_buffer_conflict 拦住），因此同样立即可读。
   */
  static bool check_stamp_ready(char local_curr_stamp, char local_ready_stamp,
                                char rank_curr_stamp, char rank_ready_stamp) {
    char temp = local_curr_stamp + 1;
    return (local_curr_stamp == rank_ready_stamp) || (temp == rank_ready_stamp);
  }

  std::string to_string() const {
    std::stringstream ss;
    ss << "SHMContext:";
    ss << "\nrank: " << rank;
    ss << "\ngroup_size: " << group_size;
    ss << "\nthread_num: " << thread_num;
    ss << "\nthread_id: " << thread_id;

    ss << "\nshm_ctx_stat_loop_seq: [";
    for (int i = 0; i < group_size; ++i) {
      ss << swizzled_ranks[i] << ", ";
    }
    ss << "]";

    ss << "\nshm_contexts: [";
    for (int i = 0; i < group_size; ++i) {
      if (shm_contexts[i]) {
        ss << shm_contexts[i]->rank << ", ";
      }
    }
    ss << "]";

    return ss.str();
  }
};

/*
 * 进程级共享内存生命周期与虚拟地址映射管理器。
 * 每个通信组在本进程中对应一个 SHMManager 实例（托管在全局静态向量 SingletonInstances 中，向 Python 返回整数下标句柄）。
 * 单进程创建的共享内存段物理布局如下：
 *   +----------------------------------------------------------+--------------------------------------------------------+
 *   | ThreadSHMContext[0 .. _thread_num - 1] (64B 对齐)        | DataBuffer[0 .. _thread_num - 1] (每线程 4MiB 双缓冲)  |
 *   +----------------------------------------------------------+--------------------------------------------------------+
 */
class SHMManager {
 public:
  /* 第一阶段（由 init_shm_manager 调用）：创建并 mmap 本进程所属（_rank）的共享内存文件，在头部原地构造所有线程的 ThreadSHMContext。 */
  explicit SHMManager(const std::string& name, const int rank,
                      const int group_size, const int thread_num)
      : _rank(rank),
        _group_size(group_size),
        _thread_num(thread_num),
        _shm_names({""}),
        _shared_mem_ptrs({nullptr}),
        _shm_ctx(nullptr) {
    _shm_names[rank] = get_shm_name(name, rank);
    _shared_mem_ptrs[rank] = init_shm(rank);
    _shm_ctx = reinterpret_cast<ThreadSHMContext*>(_shared_mem_ptrs[rank]);

    for (int i = 0; i < _thread_num; ++i) {
      ThreadSHMContext* ctx = new (_shm_ctx + i)
          ThreadSHMContext(i, _thread_num, _rank, _group_size,
                           compute_thread_shm_ptr(_shm_ctx, i));
    }
  }

  /* 第二阶段（由 join_shm_manager 在跨进程 barrier 之后调用）：打开并 mmap 组内所有其他对端 rank 的共享内存文件，建立全互联指针路由表。 */
  void join(const std::string& name) {
    for (int rank_idx = 0; rank_idx < _group_size; ++rank_idx) {
      if (rank_idx != _rank) {
        TORCH_CHECK(_shm_names[rank_idx].empty());
        TORCH_CHECK(_shared_mem_ptrs[rank_idx] == nullptr);
        _shm_names[rank_idx] = get_shm_name(name, rank_idx);
        _shared_mem_ptrs[rank_idx] = init_shm(rank_idx);
        ThreadSHMContext* target_ctx =
            reinterpret_cast<ThreadSHMContext*>(_shared_mem_ptrs[rank_idx]);
        for (int thread_idx = 0; thread_idx < _thread_num; ++thread_idx) {
          _shm_ctx[thread_idx].set_context(
              rank_idx, target_ctx + thread_idx,
              compute_thread_shm_ptr(target_ctx, thread_idx));
        }
      }
    }
  }

  ~SHMManager() { destroy_shm(); }

  ThreadSHMContext* get_shm_ctx() const { return _shm_ctx; }

  static std::string get_shm_name(const std::string& name, int rank) {
    return name + "_" + std::to_string(rank);
  }

  /* 线程安全地创建新的 SHMManager 实例并返回其在全局表中的整数句柄。 */
  static int64_t create_singleton_instance(const std::string& name,
                                           const int group_size, const int rank,
                                           const int thread_num) {
    std::lock_guard<std::mutex> guard(SingletonInstancesLock);
    SingletonInstances.emplace_back(
        std::make_unique<SHMManager>(name, rank, group_size, thread_num));
    return static_cast<int64_t>(SingletonInstances.size() - 1);
  }

  static SHMManager* get_singleton_instance(int64_t handle) {
    return SingletonInstances[handle].get();
  }

 protected:
  static std::vector<std::unique_ptr<SHMManager>> SingletonInstances;
  static std::mutex SingletonInstancesLock;

 private:
  /* 向上取整到 64 字节（CPU L1/L2 Cache Line 大小）的整数倍。 */
  static size_t round_to_alignment(size_t num) {
    return ((num + 63) / 64) * 64;
  }

  /* 根据某 rank 共享内存起始地址 ctx 计算第 thread_id 号线程的 4 MiB 数据缓冲区起始地址（跳过头部的控制块数组）。 */
  int8_t* compute_thread_shm_ptr(ThreadSHMContext* ctx, int thread_id) {
    int8_t* thread_shm_ptr =
        reinterpret_cast<int8_t*>(ctx) +
        round_to_alignment(_thread_num * sizeof(ThreadSHMContext));
    return thread_shm_ptr +
           thread_id * round_to_alignment(PER_THREAD_SHM_BUFFER_BYTES);
  }

  /* 计算单个 rank 共享内存段所需的总字节数 = 对齐后的控制块区大小 + _thread_num * 4 MiB。 */
  size_t compute_shm_size() {
    const size_t rounded_rank_buffer_size =
        round_to_alignment(PER_THREAD_SHM_BUFFER_BYTES) * _thread_num;
    const size_t rounded_thread_shm_ctx_size =
        round_to_alignment(_thread_num * sizeof(ThreadSHMContext));
    const size_t shm_size =
        rounded_thread_shm_ctx_size + rounded_rank_buffer_size;
    return shm_size;
  }

  /*
   * 执行底层 OS 系统调用创建（target_rank == _rank）或打开（target_rank != _rank）POSIX 共享内存并映射到进程地址空间：
   *   1. 创建方使用 O_CREAT | O_EXCL 防止复用上次异常退出残留的同名脏文件，并用 ftruncate 分配物理页配额；
   *   2. mmap 时指定 MAP_SHARED | MAP_POPULATE：在初始化阶段立即预缺页分配物理内存并建好页表项（PTE），
   *      避免后续推理热点路径首次写入共享内存时陷入内核态触发 Minor Page Fault 抖动；
   *   3. mmap 成功后立即 close(fd) 释放进程文件描述符配额（内核虚拟内存区域 VMA 会继续持有底层 tmpfs inode 引用）。
   */
  void* init_shm(int target_rank) {
    const std::string& shm_name = _shm_names[target_rank];
    const int local_rank = _rank;
    const size_t shm_size = compute_shm_size();

    int fd = -1;
    if (local_rank == target_rank) {
      fd = shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR,
                    S_IRUSR | S_IWUSR);

      if (fd == -1)
        TORCH_CHECK(false, "create shm in SHMManager failed. errno: " +
                               std::to_string(errno));

      if (ftruncate(fd, shm_size) == -1)
        TORCH_CHECK(false, "ftruncate in SHMManager failed. errno: " +
                               std::to_string(errno));
    } else {
      fd = shm_open(shm_name.c_str(), O_RDWR, S_IRUSR | S_IWUSR);

      if (fd == -1)
        TORCH_CHECK(false, "open shm in SHMManager failed. errno: " +
                               std::to_string(errno));
    }

    void* shm_ptr = mmap(nullptr, shm_size, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, fd, 0);

    if (shm_ptr == MAP_FAILED) {
      TORCH_CHECK(false,
                  "mmap in SHMManager failed. errno: " + std::to_string(errno));
    }

    if (close(fd) != 0) {
      TORCH_CHECK(
          false, "close in SHMManager failed. errno: " + std::to_string(errno));
    }

    TORCH_CHECK((size_t)shm_ptr % 64 == 0);

    return shm_ptr;
  }

  /* 进程退出析构时解除所有虚拟地址映射 munmap，并调用 shm_unlink 清理 /dev/shm 下的目录项。 */
  void destroy_shm() {
    std::stringstream ss;
    ss << "local rank " << _rank << ": [";
    for (int thread_id = 0; thread_id < _thread_num; ++thread_id) {
      ss << _shm_ctx[thread_id]._spinning_count << ", ";
    }
    ss << "]\n";

    for (int i = 0; i < MAX_SHM_RANK_NUM; ++i) {
      if (_shared_mem_ptrs[i] != nullptr) {
        munmap(_shared_mem_ptrs[i], compute_shm_size());
      }

      if (!_shm_names[i].empty()) {
        shm_unlink(_shm_names[i].c_str());
      }
    }
  }

  int _rank;
  int _group_size;
  int _thread_num;
  std::array<std::string, MAX_SHM_RANK_NUM> _shm_names;
  std::array<void*, MAX_SHM_RANK_NUM> _shared_mem_ptrs;
  ThreadSHMContext* _shm_ctx;
};

namespace shm_cc_ops {
/*
 * 所有共享内存通信原语共用的 OpenMP 多线程任务静态切分与双缓冲流水迭代框架。
 * 切分与对齐规则算账：
 *   1. 先按 MIN_THREAD_PROCESS_SIZE (256B) 将总字节数划分为若干最小工作单元，再向上取整均分给 thread_num 个线程，
 *      确保每个线程分到的起始地址始终 256B 对齐（天然满足 64B 缓存行与 AVX-512 非时间局部性写指令对齐要求），
 *      且所有进程的第 i 号线程切出的 [offset, end) 区间完全一致；
 *   2. 若单个线程分到的总元素数超过单半区容量 max_per_thread_iteration_elem_num（2 MiB / sizeof(scalar_t)），
 *      则 fast_mode 为 false，在 while 循环内每次搬运最多 2 MiB，每轮末尾调用 next_stamp() + next_buffer() 翻转乒乓缓冲区推进下一轮；
 *      反之若单轮 2 MiB 就能装下本线程全部数据，fast_mode 为 true，内层核函数可省去进入前的 check_no_buffer_conflict 自旋检查。
 */
template <typename scalar_t, typename F>
void shm_cc_loop(ThreadSHMContext* ctx, int64_t elem_num, F&& inner_func) {
  int thread_num = ctx->thread_num;
  int64_t total_bytes = elem_num * sizeof(scalar_t);
  int64_t total_units_num =
      (total_bytes + MIN_THREAD_PROCESS_SIZE - 1) / MIN_THREAD_PROCESS_SIZE;
  int64_t per_thread_units_num =
      (total_units_num + thread_num - 1) / thread_num;
  int64_t per_unit_elem_num = MIN_THREAD_PROCESS_SIZE / sizeof(scalar_t);
  int64_t max_per_thread_iteration_elem_num =
      (PER_THREAD_SHM_BUFFER_BYTES >> 1) /
      sizeof(scalar_t); /* 双缓冲：单轮可用上限为 4 MiB 的一半即 2 MiB */
  int64_t per_thread_elem_num = per_unit_elem_num * per_thread_units_num;

  /* 必须使用 schedule(static, 1) 静态绑定第 i 次循环到固定线程 i，使其与 ctx + i 控制块及各对端的第 i 号线程严格一一对应。 */
#pragma omp parallel for schedule(static, 1)
  for (int i = 0; i < thread_num; ++i) {
    int64_t offset = i * per_thread_elem_num;
    int64_t end = std::min(elem_num, offset + per_thread_elem_num);
    int64_t curr_elem_num =
        std::min(max_per_thread_iteration_elem_num, end - offset);
    ThreadSHMContext* thread_ctx = ctx + i;
    bool fast_mode = ((end - offset) <= max_per_thread_iteration_elem_num);

    while (curr_elem_num > 0) {
      inner_func(thread_ctx, offset, curr_elem_num, fast_mode);

      thread_ctx->next_stamp();
      thread_ctx->next_buffer();
      offset += max_per_thread_iteration_elem_num;
      curr_elem_num = std::min(max_per_thread_iteration_elem_num, end - offset);
    }
  }
}

/* 批量设置本进程全部线程的时间戳通道索引（P2P 发送设 (0, 1)，P2P 接收设 (1, 0)）。 */
void reset_threads_stamp_buffer_idx(ThreadSHMContext* ctx, int local,
                                    int remote) {
  int thread_num = ctx->thread_num;
  for (int i = 0; i < thread_num; ++i) {
    ThreadSHMContext* thread_ctx = ctx + i;
    thread_ctx->set_stamp_buffer_idx(local, remote);
  }
}
};  // namespace shm_cc_ops

namespace shm_cc_ops {

/* 从共享内存读取数据到私有张量：使用带 stream load 标志（如 _mm512_stream_load_si512）的 INT8Vec64，避免一次性的跨进程通信缓冲数据挤占 CPU L1/L2 缓存。 */
void memcpy_from_shm(void* dst, void* src, const int64_t bytes) {
  const int64_t aligned_bytes = ((bytes >> 6) << 6); /* 向下取整到 64 字节整数倍 */
  int64_t i = 0;
#pragma GCC unroll 4
  for (; i < aligned_bytes; i += 64) {
    vec_op::INT8Vec64 data(
        true, (int8_t*)src + i); /* 流式加载共享内存以减少缓存污染 */
    data.save((int8_t*)dst + i);
  }
  if (aligned_bytes < bytes) {
    vec_op::INT8Vec64 data(true, (int8_t*)src + aligned_bytes);
    data.save((int8_t*)dst + aligned_bytes, bytes - aligned_bytes);
  }
}

/*
 * 将本地张量写入共享内存发送区：使用 Non-temporal store（nt_save，如 _mm512_stream_si512）绕过本地缓存写分配（Write-Allocate），
 * 直接通过 Write-Combining 缓冲区推向末级缓存/内存，省去无意义的 Read-For-Ownership 缓存行拉取开销。
 * 注意每线程共享内存区总长 2 MiB 远大于尾部最多 63 字节的越界余量且起始地址 64B 对齐，因此按 64B 步长整块写出是安全的。
 */
void memcpy_to_shm(void* dst, void* src, const int64_t bytes) {
#pragma GCC unroll 4
  for (int64_t i = 0; i < bytes; i += 64) {
    vec_op::INT8Vec64 data((int8_t*)src + i);
    data.nt_save((int8_t*)dst + i);
  }
}

/* 常规 64B 向量化内存拷贝（支持任意非 64B 对齐尾块掩码写入，用于 gather 与 P2P 任意偏移拷贝）。 */
void memcpy(void* dst, void* src, const int64_t bytes) {
  const int64_t aligned_bytes = ((bytes >> 6) << 6); /* 向下取整到 64 字节整数倍 */
  int64_t i = 0;
#pragma GCC unroll 4
  for (; i < aligned_bytes; i += 64) {
    vec_op::INT8Vec64 data((int8_t*)src + i);
    data.save((int8_t*)dst + i);
  }
  if (aligned_bytes < bytes) {
    vec_op::INT8Vec64 data((int8_t*)src + aligned_bytes);
    data.save((int8_t*)dst + aligned_bytes, bytes - aligned_bytes);
  }
}

/*
 * 编译期按进程数 RANKS 特化展开的共享内存原地求和（AllReduce Sum）核心算子。
 * 单轮分块内的四步流水执行过程：
 *   1. 若张量大到需要多轮双缓冲迭代（!fast_mode），先调用 wait_for_all(check_no_buffer_conflict) 确保慢进程已离开上一轮同半区；
 *   2. 调用 memcpy_to_shm 将本线程负责的本地分片通过 Non-temporal store 写出到本 rank 共享内存，并调用 commit_ready_stamp 发布就绪信号；
 *   3. 调用 wait_for_all(check_stamp_ready) 等待其余所有 RANKS - 1 个对端进程的同名线程都写好各自对应的分片；
 *   4. 每次以 16 个元素（vec_elem_num）为单位：从本地热缓存读取本卡数据，流式加载（stream load）其余对端共享内存数据，
 *      全部转换为 FP32Vec16 在寄存器中做高精度累加后再转回原精度（FP32/BF16/FP16）原地写回 data（尾部不足 16 个元素部分做带长度掩码的读写）。
 */
template <typename scalar_t, int RANKS>
void all_reduce_sum_impl(ThreadSHMContext* ctx, scalar_t* data,
                         size_t elem_num) {
  CPU_KERNEL_GUARD_IN(all_reduce_sum_impl)
  using vec_t = typename KernelVecType<scalar_t>::scalar_vec_t;
  constexpr int64_t vec_elem_num = vec_t::get_elem_num();
  const int worldsize = ctx->group_size;

  shm_cc_ops::shm_cc_loop<scalar_t>(
      ctx, elem_num,
      [&](ThreadSHMContext* thread_ctx, int64_t data_offset,
          int64_t data_elem_num, bool fast_mode) {
        int rank = thread_ctx->rank;
        scalar_t* thread_shm_ptr =
            thread_ctx->get_thread_shm_ptr<scalar_t>(rank);
        scalar_t* thread_data_ptr = data + data_offset;
        int64_t thread_data_elem_num = data_elem_num * sizeof(scalar_t);

        /* 按错峰路由顺序预先取出其余 RANKS - 1 个对端当前双缓冲半区的起始地址。 */
        scalar_t* remote_data_ptrs[RANKS - 1];
        vec_op::unroll_loop<int, RANKS - 1>([&](int idx) {
          remote_data_ptrs[idx] = thread_ctx->get_thread_shm_ptr<scalar_t>(
              thread_ctx->get_swizzled_rank(idx + 1));
        });

        if (!fast_mode) {
          thread_ctx->wait_for_all(ThreadSHMContext::check_no_buffer_conflict);
        }

        shm_cc_ops::memcpy_to_shm(thread_shm_ptr, thread_data_ptr,
                                  thread_data_elem_num);
        thread_ctx->commit_ready_stamp();
        int64_t aligned_data_elem_num =
            (data_elem_num / vec_elem_num) * vec_elem_num;
        int64_t i = 0;
        thread_ctx->wait_for_all(ThreadSHMContext::check_stamp_ready);
#pragma GCC unroll 4
        for (; i < aligned_data_elem_num; i += vec_elem_num) {
          vec_t local_data(thread_data_ptr + i); /* 从本地缓存加载自身分片 */
          vec_op::FP32Vec16 local_data_fp32(local_data);
          vec_op::unroll_loop<int, RANKS - 1>([&](int idx) {
            vec_t remote_data(
                true, remote_data_ptrs[idx] + i); /* 流式加载对端共享内存分片 */
            vec_op::FP32Vec16 remote_data_fp32(remote_data);
            local_data_fp32 = local_data_fp32 + remote_data_fp32;
          });
          vec_t reduced_data(local_data_fp32);
          reduced_data.save(thread_data_ptr + i);
        }

        /* 处理末尾不足 16 个元素的余数部分，仅写回实际剩余元素个数避免越界踩踏相邻线程分片。 */
        if (i < data_elem_num) {
          vec_t local_data(thread_data_ptr + i);
          vec_op::FP32Vec16 local_data_fp32(local_data);
          vec_op::unroll_loop<int, RANKS - 1>([&](int idx) {
            vec_t remote_data(
                true, remote_data_ptrs[idx] + i);
            vec_op::FP32Vec16 remote_data_fp32(remote_data);
            local_data_fp32 = local_data_fp32 + remote_data_fp32;
          });
          vec_t reduced_data(local_data_fp32);
          reduced_data.save(thread_data_ptr + i,
                            data_elem_num - aligned_data_elem_num);
        }
      });

  return;
}
};  // namespace shm_cc_ops

std::vector<std::unique_ptr<SHMManager>> SHMManager::SingletonInstances = {};
std::mutex SHMManager::SingletonInstancesLock = {};

/* 按运行时组大小分派到编译期循环展开的 all_reduce_sum_impl 模板实例（支持 2/3/4/8 进程组）。 */
template <typename scalar_t>
void shm_allreduce_sum(ThreadSHMContext* ctx, scalar_t* data, size_t elem_num) {
  switch (ctx->group_size) {
    case 2:
      shm_cc_ops::all_reduce_sum_impl<scalar_t, 2>(ctx, data, elem_num);
      break;
    case 3:
      shm_cc_ops::all_reduce_sum_impl<scalar_t, 3>(ctx, data, elem_num);
      break;
    case 4:
      shm_cc_ops::all_reduce_sum_impl<scalar_t, 4>(ctx, data, elem_num);
      break;
    case 8:
      shm_cc_ops::all_reduce_sum_impl<scalar_t, 8>(ctx, data, elem_num);
      break;
    default:
      TORCH_CHECK(false,
                  "Invalid world size: " + std::to_string(ctx->group_size));
  }
}

/*
 * 共享内存 Gather 与 AllGather 共用的底层收集算子：
 *   - 当由 shm_gather 调用时：所有进程传入同一个目标局部序号 dst（仅 dst 进程的 outputs 非空），
 *     所有进程把本地分片写入各自共享内存后，仅 rank == dst 的进程把本端及所有对端共享内存拷入 outputs[0..worldsize-1]；
 *   - 当由 shm_all_gather 调用时：每个进程各自传入 dst = ctx->rank（即每个进程都认为自己是汇聚目标！），
 *     且 outputs[i] 指向本地连续输出张量的第 i 段切片，于是所有进程同时并行从其余所有对端共享内存拉取全量分片，一次完成 AllGather！
 */
template <typename scalar_t>
void shm_gather_impl(ThreadSHMContext* ctx, scalar_t* data, size_t elem_num,
                     scalar_t** outputs, const int dst) {
  CPU_KERNEL_GUARD_IN(shm_gather_impl)
  const int worldsize = ctx->group_size;
  TORCH_CHECK_LT(dst, worldsize);
  shm_cc_ops::shm_cc_loop<scalar_t>(
      ctx, elem_num,
      [&](ThreadSHMContext* thread_ctx, int64_t data_offset,
          int64_t data_elem_num, bool fast_mode) {
        int rank = thread_ctx->rank;
        scalar_t* thread_shm_ptr =
            thread_ctx->get_thread_shm_ptr<scalar_t>(rank);

        if (!fast_mode) {
          thread_ctx->wait_for_all(ThreadSHMContext::check_no_buffer_conflict);
        }

        /* 每个进程都将自身本轮分片拷入自己的共享内存段并提交就绪时间戳。 */
        shm_cc_ops::memcpy(thread_shm_ptr, data + data_offset,
                           data_elem_num * sizeof(scalar_t));
        thread_ctx->commit_ready_stamp();
        /* 需要汇总输出的进程先直接拷贝自身分片，再按错峰顺序逐个等待对端就绪并拷入对应输出槽位。 */
        if (rank == dst) {
          shm_cc_ops::memcpy(outputs[rank] + data_offset, data + data_offset,
                             data_elem_num * sizeof(scalar_t));
          for (int i = 1; i < worldsize; ++i) {
            int src_rank = thread_ctx->get_swizzled_rank(i);
            scalar_t* src_ptr =
                thread_ctx->get_thread_shm_ptr<scalar_t>(src_rank);
            scalar_t* dst_ptr = outputs[src_rank] + data_offset;
            thread_ctx->wait_for_one(src_rank,
                                     ThreadSHMContext::check_stamp_ready);
            shm_cc_ops::memcpy(dst_ptr, src_ptr,
                               data_elem_num * sizeof(scalar_t));
          }
        }
      });

  return;
}

/* 表示一段连续字节内存碎片的辅助视图，用于在多张量虚拟拼接流中按全局字节偏移切片拷贝。 */
struct MemPiece {
  void* ptr;
  int64_t size;

  template <typename T>
  T* data_ptr() {
    return reinterpret_cast<T*>(ptr);
  }
};

/*
 * 点对点多张量列表传输的固定长度头部描述符（总大小 192 字节，64B 对齐，且严格小于 MIN_THREAD_PROCESS_SIZE = 256B）。
 * 之所以强制要求 sizeof(TensorListMeta) < 256B：
 * 因为 shm_cc_loop 按最小 256B 粒度切分给多线程，小于 256B 保证了整个 TensorListMeta 100% 完整落在 0 号线程的第一块共享内存开头，
 * 接收方主线程只需等待发送方 0 号线程首轮就绪（ctx->wait_for_one），即可从发送方 0 号线程共享内存起始地址一把读出完整头部，
 * 分配好所有接收张量后再启动多线程并行拷完整个拼接字节流。
 */
struct TensorListMeta {
  int64_t tensor_bytes[MAX_P2P_SEND_TENSOR_NUM];
  torch::ScalarType tensor_types[MAX_P2P_SEND_TENSOR_NUM];
  int64_t tensor_num;
  int64_t total_bytes;

  TensorListMeta() : tensor_num(0), total_bytes(0) {
    static_assert(sizeof(TensorListMeta) % 64 == 0);
    static_assert(sizeof(TensorListMeta) <
                  MIN_THREAD_PROCESS_SIZE); /* 确保元数据头部完整落在 0 号线程分片内 */
    for (int i = 0; i < MAX_P2P_SEND_TENSOR_NUM; ++i) {
      tensor_bytes[i] = 0;
      tensor_ptrs[i] = nullptr;
      tensor_types[i] = torch::ScalarType::Undefined;
    }
  }

  /* 绑定待发送或待接收的连续张量列表（第 0 项固定是承载 TensorListMeta 自身的 192B 占位张量），统计总字节数并缓存各张量裸指针。 */
  void bind_tensor_list(std::vector<torch::Tensor>& tensor_list) {
    TORCH_CHECK(tensor_types[0] == torch::ScalarType::Undefined,
                "Re-bind TensorListMeta is not allowed.")
    TORCH_CHECK_LE(tensor_list.size(), MAX_P2P_SEND_TENSOR_NUM);
    tensor_num = tensor_list.size();
    int64_t bytes_sum = 0;
    for (int i = 0; i < tensor_list.size(); ++i) {
      torch::Tensor& t = tensor_list[i];
      TORCH_CHECK(t.is_contiguous());
      tensor_bytes[i] = t.nbytes();
      tensor_types[i] = t.scalar_type();
      tensor_ptrs[i] = t.data_ptr();
      bytes_sum += t.nbytes();
    }
    total_bytes = bytes_sum;
  }

  /* 接收端拿到对端发来的 TensorListMeta 后，按记录的各张量字节数与元素类型分配对应的一维连续 CPU 张量列表。 */
  std::vector<torch::Tensor> generate_tensor_list() {
    std::vector<torch::Tensor> tensor_list;
    tensor_list.reserve(tensor_num);

    for (int i = 0; i < tensor_num; ++i) {
      int64_t bytes = tensor_bytes[i];
      auto type = tensor_types[i];
      int64_t elem_bytes = torch::elementSize(type);

      TORCH_CHECK_EQ(bytes % elem_bytes, 0);
      int64_t elem_num = bytes / elem_bytes;
      auto options = torch::TensorOptions().dtype(type).device(torch::kCPU);
      tensor_list.emplace_back(torch::empty({elem_num}, options));
    }
    return tensor_list;
  }

  /*
   * 将多个物理不相邻的张量在逻辑上视为一条长度为 total_bytes 的连续字节流：
   * 给定全局逻辑字节偏移 offset，定位它落在第 i 个张量内部的具体指针位置，并返回该张量从该位置起剩余的连续字节数。
   */
  MemPiece get_data(int64_t offset) {
    for (int i = 0; i < tensor_num; ++i) {
      if (offset < tensor_bytes[i]) {
        return {reinterpret_cast<int8_t*>(tensor_ptrs[i]) + offset,
                tensor_bytes[i] - offset};
      }
      offset -= tensor_bytes[i];
    }
    return {nullptr, 0};
  }

 private:
  void* tensor_ptrs[MAX_P2P_SEND_TENSOR_NUM];
  int8_t _padding[40];
};

/*
 * 点对点发送张量列表底层实现（由 _CPUSHMDistributed.send_tensor_dict 调用）：
 *   1. 在列表最前面插入一个 192B 的 int8 张量，原地 placement new 构造 TensorListMeta 并绑定包含该头部自身在内的全部张量；
 *   2. 将本发送方的通道下标设为 local=0, remote=1（与接收方的 local=1, remote=0 交叉配对）；
 *   3. 启动 shm_cc_loop 多线程并发将逻辑拼接字节流（含前 192B 头部及后续全部张量）分段拷入本 rank 共享内存并提交时间戳。
 */
void shm_send_tensor_list_impl(ThreadSHMContext* ctx, int64_t dst,
                               const std::vector<torch::Tensor>& tensor_list) {
  CPU_KERNEL_GUARD_IN(shm_send_tensor_list_impl)
  std::vector<torch::Tensor> tensor_list_with_metadata;
  tensor_list_with_metadata.reserve(1 + tensor_list.size());

  auto options = torch::TensorOptions().dtype(torch::kInt8).device(torch::kCPU);
  tensor_list_with_metadata.emplace_back(
      torch::empty({sizeof(TensorListMeta)}, options));
  tensor_list_with_metadata.insert(tensor_list_with_metadata.end(),
                                   tensor_list.begin(), tensor_list.end());

  torch::Tensor& metadata_tensor = tensor_list_with_metadata[0];
  TORCH_CHECK_EQ(metadata_tensor.nbytes(), sizeof(TensorListMeta));

  TensorListMeta* metadata = new (metadata_tensor.data_ptr()) TensorListMeta();
  metadata->bind_tensor_list(tensor_list_with_metadata);

  shm_cc_ops::reset_threads_stamp_buffer_idx(ctx, 0, 1);
  shm_cc_ops::shm_cc_loop<int8_t>(
      ctx, metadata->total_bytes,
      [&](ThreadSHMContext* thread_ctx, int64_t data_offset,
          int64_t data_elem_num, bool fast_mode) {
        int rank = thread_ctx->rank;
        int64_t curr_shm_offset = 0;
        /* 等待接收方 dst 的对应线程释放上一轮双缓冲槽位，防止发送过快踩踏接收方未读完的数据。 */
        thread_ctx->wait_for_one(dst,
                                 ThreadSHMContext::check_no_buffer_conflict);
        /* 若当前线程负责的 [data_offset, data_offset + data_elem_num) 跨越了多个张量边界，通过 while 循环逐段切出 MemPiece 拼入共享内存。 */
        while (curr_shm_offset < data_elem_num) {
          MemPiece frag = metadata->get_data(data_offset + curr_shm_offset);
          frag.size = std::min(frag.size, data_elem_num - curr_shm_offset);
          shm_cc_ops::memcpy(
              thread_ctx->get_thread_shm_ptr<int8_t>(rank) + curr_shm_offset,
              frag.ptr, frag.size);
          curr_shm_offset += frag.size;
        }
        thread_ctx->commit_ready_stamp();
      });
}

/*
 * 点对点接收张量列表底层实现（由 _CPUSHMDistributed.recv_tensor_dict 调用）：
 *   1. 将本接收方的通道下标设为 local=1, remote=0（读取发送方 src 通道 0 的就绪信号，并在本方通道 1 推进已读进度）；
 *   2. 主线程先单独在 0 号线程上下文 ctx 上等待发送方 src 首轮就绪，从发送方 0 号线程共享内存开头读出 192B TensorListMeta；
 *   3. 根据头部元数据分配好所有目标张量并绑定本地接收侧 TensorListMeta；
 *   4. 启动 shm_cc_loop 让全部线程按与发送端完全对称的偏移切分并行从发送方 src 的共享内存中拷出数据填入各个接收张量，
 *      最后剥离掉第 0 个 192B 头部占位张量，将实际张量列表返回给 Python 层还原字典。
 */
std::vector<torch::Tensor> shm_recv_tensor_list_impl(ThreadSHMContext* ctx,
                                                     int64_t src) {
  CPU_KERNEL_GUARD_IN(shm_recv_tensor_list_impl)
  auto options = torch::TensorOptions().dtype(torch::kInt8).device(torch::kCPU);
  torch::Tensor metadata_tensor =
      torch::empty({sizeof(TensorListMeta)}, options);

  shm_cc_ops::reset_threads_stamp_buffer_idx(ctx, 1, 0);
  ctx->wait_for_one(src, ThreadSHMContext::check_stamp_ready);
  shm_cc_ops::memcpy(metadata_tensor.data_ptr(),
                     ctx->get_thread_shm_ptr<void>(src),
                     sizeof(TensorListMeta));
  TensorListMeta* src_metadata =
      reinterpret_cast<TensorListMeta*>(metadata_tensor.data_ptr());
  std::vector<torch::Tensor> tensor_list_with_metadata =
      src_metadata->generate_tensor_list();

  TensorListMeta metadata;
  metadata.bind_tensor_list(tensor_list_with_metadata);
  TORCH_CHECK_EQ(metadata.tensor_num, src_metadata->tensor_num);
  TORCH_CHECK_EQ(metadata.total_bytes, src_metadata->total_bytes);

  shm_cc_ops::shm_cc_loop<int8_t>(
      ctx, metadata.total_bytes,
      [&](ThreadSHMContext* thread_ctx, int64_t data_offset,
          int64_t data_elem_num, bool fast_mode) {
        thread_ctx->wait_for_one(src, ThreadSHMContext::check_stamp_ready);
        int64_t curr_shm_offset = 0;
        while (curr_shm_offset < data_elem_num) {
          MemPiece frag = metadata.get_data(data_offset + curr_shm_offset);
          frag.size = std::min(frag.size, data_elem_num - curr_shm_offset);
          shm_cc_ops::memcpy(
              frag.ptr,
              thread_ctx->get_thread_shm_ptr<int8_t>(src) + curr_shm_offset,
              frag.size);
          curr_shm_offset += frag.size;
        }
      });

  std::vector<torch::Tensor> tensor_list;
  tensor_list.reserve(metadata.tensor_num - 1);
  tensor_list.insert(tensor_list.begin(), tensor_list_with_metadata.begin() + 1,
                     tensor_list_with_metadata.end());

  return tensor_list;
}
}  // namespace

/*
 * PyTorch C++ 算子绑定入口（注册于 csrc/cpu/torch_bindings.cpp）：
 * 将组内各进程的连续浮点张量 data 收集到局部目标进程 dst 的 outputs 张量列表中（非 dst 进程的 outputs 为 nullopt）。
 */
void shm_gather(int64_t handle, torch::Tensor& data,
                const std::optional<std::vector<torch::Tensor>>& outputs,
                int64_t dst) {
  TORCH_CHECK(data.is_contiguous())
  VLLM_DISPATCH_FLOATING_TYPES(data.scalar_type(), "shm_gather_impl", [&] {
    CPU_KERNEL_GUARD_IN(shm_gather_impl)

    if (outputs.has_value()) {
      TORCH_CHECK_LE(outputs->size(), MAX_SHM_RANK_NUM);
      scalar_t* output_ptrs[MAX_SHM_RANK_NUM] = {nullptr};
      for (int i = 0; i < outputs->size(); ++i) {
        output_ptrs[i] = outputs->at(i).data_ptr<scalar_t>();
      }
      shm_gather_impl(SHMManager::get_singleton_instance(handle)->get_shm_ctx(),
                      data.data_ptr<scalar_t>(), data.numel(), output_ptrs,
                      dst);
    } else {
      shm_gather_impl(SHMManager::get_singleton_instance(handle)->get_shm_ctx(),
                      data.data_ptr<scalar_t>(), data.numel(), (scalar_t**)(0),
                      dst);
    }

    CPU_KERNEL_GUARD_OUT(shm_gather_impl)
  });
}

/*
 * PyTorch C++ 算子入口：将组内各进程的连续张量 data 收集平铺写入预分配的连续输出张量 output。
 * 将 output 按 input_elem_num 步长切分为 world_size 个分片指针，并传入 dst = ctx->rank 使所有进程并行拉取全量分片。
 */
void shm_all_gather(int64_t handle, const torch::Tensor& data,
                    torch::Tensor& output) {
  TORCH_CHECK(data.is_contiguous())
  TORCH_CHECK(output.is_contiguous())

  const int64_t input_elem_num = data.numel();
  const int64_t output_elem_num = output.numel();
  TORCH_CHECK_EQ(output_elem_num % input_elem_num, 0);
  const int world_size = output_elem_num / input_elem_num;

  VLLM_DISPATCH_FLOATING_TYPES(data.scalar_type(), "shm_all_gather_impl", [&] {
    CPU_KERNEL_GUARD_IN(shm_all_gather_impl)
    auto ctx = SHMManager::get_singleton_instance(handle)->get_shm_ctx();
    TORCH_CHECK_EQ(ctx->group_size, world_size);

    scalar_t* output_ptrs[MAX_SHM_RANK_NUM] = {nullptr};
    for (int i = 0; i < world_size; ++i) {
      output_ptrs[i] = output.data_ptr<scalar_t>() + i * input_elem_num;
    }
    shm_gather_impl(ctx, data.data_ptr<scalar_t>(), data.numel(), output_ptrs,
                    ctx->rank);
    CPU_KERNEL_GUARD_OUT(shm_all_gather_impl)
  });
}

/* PyTorch C++ 算子入口：对连续浮点张量 data 执行原地跨进程共享内存求和归约。 */
void shm_allreduce(int64_t handle, torch::Tensor& data) {
  TORCH_CHECK(data.is_contiguous())
  VLLM_DISPATCH_FLOATING_TYPES(data.scalar_type(), "shm_allreduce_sum", [&] {
    CPU_KERNEL_GUARD_IN(shm_allreduce_sum)
    shm_allreduce_sum(SHMManager::get_singleton_instance(handle)->get_shm_ctx(),
                      data.data_ptr<scalar_t>(), data.numel());
    CPU_KERNEL_GUARD_OUT(shm_allreduce_sum)
  });
}

/* PyTorch C++ 算子入口：向组内局部目标进程 dst 发送连续 CPU 张量列表。 */
void shm_send_tensor_list(int64_t handle,
                          const std::vector<torch::Tensor>& tensor_list,
                          int64_t dst) {
  CPU_KERNEL_GUARD_IN(shm_send_tensor_list)
  shm_send_tensor_list_impl(
      SHMManager::get_singleton_instance(handle)->get_shm_ctx(), dst,
      tensor_list);
  CPU_KERNEL_GUARD_OUT(shm_send_tensor_list)
}

/* PyTorch C++ 算子入口：从组内局部源进程 src 接收并返回连续 CPU 张量列表。 */
std::vector<torch::Tensor> shm_recv_tensor_list(int64_t handle, int64_t src) {
  CPU_KERNEL_GUARD_IN(shm_recv_tensor_list)
  auto tensor_list = shm_recv_tensor_list_impl(
      SHMManager::get_singleton_instance(handle)->get_shm_ctx(), src);
  CPU_KERNEL_GUARD_OUT(shm_recv_tensor_list)
  return tensor_list;
}

/* PyTorch C++ 算子入口：创建本进程共享内存段及 SHMManager 单例，返回整数槽位句柄。 */
int64_t init_shm_manager(const std::string& name, const int64_t group_size,
                         const int64_t rank, const int64_t thread_num) {
  return SHMManager::create_singleton_instance(name, group_size, rank,
                                               thread_num);
}

/* PyTorch C++ 算子入口：打开并挂载本组其余所有对端进程的共享内存段，返回上下文摘要字符串。 */
std::string join_shm_manager(int64_t handle, const std::string& name) {
  auto shm_manager = SHMManager::get_singleton_instance(handle);
  TORCH_CHECK(shm_manager);
  shm_manager->join(name);
  return shm_manager->get_shm_ctx()->to_string();
}
