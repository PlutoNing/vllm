vim.g.mapleader = " "
vim.opt.number = true
vim.opt.relativenumber = true
vim.opt.signcolumn = "yes"
vim.opt.termguicolors = true
vim.opt.mouse = "a"
-- Two Neovim instances debug rank 0 and rank 1 and may jump to the same
-- source frame. Per-buffer swap files would conflict even though both views
-- are only used for debugging.
vim.opt.swapfile = false

-- Copy through the SSH terminal instead of requiring xclip and a remote X
-- server. The local terminal must support OSC 52.
local has_osc52, osc52 = pcall(require, "vim.ui.clipboard.osc52")
if has_osc52 then
  vim.g.clipboard = {
    name = "OSC 52",
    copy = {
      ["+"] = osc52.copy("+"),
      ["*"] = osc52.copy("*"),
    },
    paste = {
      ["+"] = osc52.paste("+"),
      ["*"] = osc52.paste("*"),
    },
  }
  vim.opt.clipboard = "unnamedplus"
end

-- Merge command/search history whenever either Neovim enters or leaves its
-- command line. This gives the two rank-specific instances bash-like shared
-- history without waiting for either instance to exit.
local history_group =
  vim.api.nvim_create_augroup("vllm_shared_history", { clear = true })
vim.api.nvim_create_autocmd({ "CmdlineEnter", "FocusGained" }, {
  group = history_group,
  callback = function()
    vim.cmd("silent! rshada")
  end,
})
vim.api.nvim_create_autocmd("CmdlineLeave", {
  group = history_group,
  callback = function()
    vim.schedule(function()
      vim.cmd("silent! wshada")
    end)
  end,
})

-- Built-in netrw is sufficient for a small, mouse-enabled source sidebar.
vim.g.netrw_banner = 0
vim.g.netrw_liststyle = 3
vim.g.netrw_browse_split = 4
vim.g.netrw_altv = 1
vim.g.netrw_winsize = 25

local loaded, load_error = pcall(vim.cmd.packadd, "nvim-dap")
if not loaded then
  error(
    "nvim-dap is not installed. Follow docs/notes/tp_debugpy_nvim.md: "
      .. tostring(load_error)
  )
end

local dap = require("dap")
local repl = require("dap.repl")
local widgets = require("dap.ui.widgets")
local port_base = tonumber(vim.env.VLLM_DEBUG_PORT_BASE) or 5678
local scopes_sidebar = widgets.sidebar(widgets.scopes)
local dap_log_dir = vim.env.VLLM_DAP_LOG_DIR or "/tmp/vllm-dap"
local shared_repl_history = dap_log_dir .. "/repl-history.txt"
local active_rank = nil
local repl_logged_line_count = {}
local repl_history_index = {}

vim.fn.mkdir(dap_log_dir, "p")

local function append_file(path, lines)
  if #lines == 0 then
    return
  end
  local ok, write_error = pcall(vim.fn.writefile, lines, path, "a")
  if not ok then
    vim.schedule(function()
      vim.notify(
        "Cannot append DAP log " .. path .. ": " .. tostring(write_error),
        vim.log.levels.ERROR
      )
    end)
  end
end

local function rank_log_path()
  if active_rank == nil then
    return nil
  end
  return string.format("%s/rank%d.txt", dap_log_dir, active_rank)
end

local function append_rank_event(message)
  local path = rank_log_path()
  if path == nil then
    return
  end
  append_file(path, {
    string.format(
      "\n===== %s pid=%d %s =====",
      os.date("%Y-%m-%d %H:%M:%S"),
      vim.fn.getpid(),
      message
    ),
  })
end

-- nvim-dap renders stack frames, threads, scopes, and evaluation results
-- directly into its prompt buffer. Periodically copy every finalized REPL
-- line (excluding the live "dap> " input line) to the rank-specific log.
local function flush_repl_logs()
  local path = rank_log_path()
  if path == nil then
    return
  end

  for _, buf in ipairs(vim.api.nvim_list_bufs()) do
    if vim.api.nvim_buf_is_loaded(buf)
        and vim.bo[buf].filetype == "dap-repl" then
      local finalized = math.max(vim.api.nvim_buf_line_count(buf) - 1, 0)
      local previous = repl_logged_line_count[buf] or 0
      if finalized < previous then
        previous = 0
        append_rank_event("DAP REPL cleared")
      end
      if finalized > previous then
        local lines =
          vim.api.nvim_buf_get_lines(buf, previous, finalized, false)
        append_file(path, lines)
        for _, line in ipairs(lines) do
          local command = line:match("^dap> (.+)$")
          if command ~= nil then
            append_file(shared_repl_history, { command })
            repl_history_index[buf] = nil
          end
        end
      end
      repl_logged_line_count[buf] = finalized
    end
  end
end

local uv = vim.uv or vim.loop
local repl_log_timer = uv.new_timer()
repl_log_timer:start(
  100,
  100,
  vim.schedule_wrap(function()
    pcall(flush_repl_logs)
  end)
)

vim.api.nvim_create_autocmd("VimLeavePre", {
  callback = function()
    if repl_log_timer and not repl_log_timer:is_closing() then
      repl_log_timer:stop()
      repl_log_timer:close()
    end
    pcall(flush_repl_logs)
    vim.cmd("silent! wshada")
  end,
})

local function read_shared_repl_history()
  if vim.fn.filereadable(shared_repl_history) ~= 1 then
    return {}
  end
  local entries = vim.fn.readfile(shared_repl_history)
  local compact = {}
  for _, entry in ipairs(entries) do
    if entry ~= "" and compact[#compact] ~= entry then
      table.insert(compact, entry)
    end
  end
  return compact
end

local function move_shared_repl_history(buf, delta)
  local entries = read_shared_repl_history()
  if #entries == 0 then
    return
  end

  local index = repl_history_index[buf] or (#entries + 1)
  index = math.max(1, math.min(#entries + 1, index + delta))
  repl_history_index[buf] = index
  local command = index <= #entries and entries[index] or ""
  local text = "dap> " .. command
  local line_count = vim.api.nvim_buf_line_count(buf)
  vim.api.nvim_buf_set_lines(
    buf,
    line_count - 1,
    line_count,
    false,
    { text }
  )
  vim.api.nvim_win_set_cursor(0, { line_count, #text })
end

vim.api.nvim_create_autocmd("FileType", {
  pattern = "dap-repl",
  callback = function(args)
    vim.keymap.set("i", "<Up>", function()
      move_shared_repl_history(args.buf, -1)
    end, { buffer = args.buf, silent = true, desc = "Previous shared DAP command" })
    vim.keymap.set("i", "<Down>", function()
      move_shared_repl_history(args.buf, 1)
    end, { buffer = args.buf, silent = true, desc = "Next shared DAP command" })
  end,
})

-- debugpy is already listening inside each vLLM worker. Neovim is only the
-- DAP client, so it must connect to the selected rank rather than launch Python.
dap.adapters.python = function(callback, config)
  local connect = config.connect or {}
  callback({
    type = "server",
    host = connect.host or "127.0.0.1",
    port = assert(connect.port, "debugpy attach configuration has no port"),
    options = {
      source_filetype = "python",
    },
  })
end

dap.configurations.python = {
  {
    type = "python",
    request = "attach",
    name = "Attach vLLM rank 0",
    connect = {
      host = "127.0.0.1",
      port = port_base,
    },
    justMyCode = false,
  },
  {
    type = "python",
    request = "attach",
    name = "Attach vLLM rank 1",
    connect = {
      host = "127.0.0.1",
      port = port_base + 1,
    },
    justMyCode = false,
  },
}

vim.fn.sign_define(
  "DapBreakpoint",
  { text = "B", texthl = "DiagnosticError", linehl = "", numhl = "" }
)
vim.fn.sign_define(
  "DapStopped",
  { text = ">", texthl = "DiagnosticWarn", linehl = "Visual", numhl = "" }
)

local function map(lhs, rhs, description)
  vim.keymap.set("n", lhs, rhs, { silent = true, desc = description })
end

local function attach_rank(rank)
  active_rank = rank
  repl_logged_line_count = {}
  append_rank_event("attach requested")
  dap.run(dap.configurations.python[rank + 1])
end

local function toggle_file_explorer()
  for _, win in ipairs(vim.api.nvim_tabpage_list_wins(0)) do
    local buf = vim.api.nvim_win_get_buf(win)
    if vim.bo[buf].filetype == "netrw" then
      vim.api.nvim_win_close(win, true)
      return
    end
  end

  local root = vim.env.VLLM_PKG
  if root == nil or vim.fn.isdirectory(root) ~= 1 then
    local current_file = vim.api.nvim_buf_get_name(0)
    root = current_file ~= "" and vim.fn.fnamemodify(current_file, ":p:h")
      or vim.fn.getcwd()
  end
  vim.cmd("topleft 32vnew")
  vim.cmd("Explore " .. vim.fn.fnameescape(root))
end

local function add_repl_alias(command, aliases)
  for _, alias in ipairs(aliases) do
    if not vim.tbl_contains(repl.commands[command], alias) then
      table.insert(repl.commands[command], alias)
    end
  end
end

-- Familiar pdb/gdb-like aliases. The REPL still evaluates arbitrary Python
-- expressions; these aliases only cover debugger-control commands.
add_repl_alias("continue", { "c" })
add_repl_alias("next_", { "n" })
add_repl_alias("into", { "s", "step" })
add_repl_alias("out", { "finish" })
add_repl_alias("frames", { "bt", "where" })
add_repl_alias("threads", { "info threads" })
add_repl_alias("scopes", { "info locals" })
repl.commands.custom_commands["b"] = function()
  vim.notify(
    "Set breakpoints in the source window with F9",
    vim.log.levels.WARN
  )
end

local function return_to_source()
  repl.close()
  local window_config = vim.api.nvim_win_get_config(0)
  if window_config.relative ~= "" then
    vim.api.nvim_win_close(0, true)
  end
  dap.focus_frame()
end

-- Function-key workflow: no leader-key timing is required.
map("<F1>", dap.run_to_cursor, "DAP run to cursor")
map("<F2>", function()
  attach_rank(0)
end, "Attach rank 0")
map("<F3>", function()
  attach_rank(1)
end, "Attach rank 1")
map("<F4>", function()
  widgets.centered_float(widgets.threads)
end, "DAP threads")
map("<S-F4>", function()
  widgets.centered_float(widgets.frames)
end, "DAP stack frames")
map("<F5>", dap.continue, "DAP continue")
map("<S-F5>", dap.terminate, "DAP terminate")
map("<F6>", dap.pause, "DAP pause")
map("<F7>", repl.toggle, "DAP console")
map("<F8>", return_to_source, "Return to current source frame")
map("<F9>", dap.toggle_breakpoint, "DAP toggle breakpoint")
map("<F10>", dap.step_over, "DAP step over")
map("<F11>", dap.step_into, "DAP step into")
map("<S-F11>", dap.step_out, "DAP step out")
map("<F12>", dap.step_into, "DAP step into fallback")
map("<S-F12>", dap.step_out, "DAP step out fallback")

-- Leader mappings remain available as secondary controls.
map("<leader>e", toggle_file_explorer, "Toggle file explorer")
map("<leader>db", dap.toggle_breakpoint, "DAP toggle breakpoint")
map("<leader>dB", function()
  dap.set_breakpoint(vim.fn.input("Breakpoint condition: "))
end, "DAP conditional breakpoint")
map("<leader>dc", dap.run_to_cursor, "DAP run to cursor")
map("<leader>di", dap.step_into, "DAP step into")
map("<leader>do", dap.step_out, "DAP step out")
map("<leader>dp", dap.pause, "DAP pause")
map("<leader>dr", dap.repl.open, "DAP open REPL")
map("<leader>dl", dap.run_last, "DAP run last")
map("<leader>dt", dap.terminate, "DAP terminate")
map("<leader>dh", widgets.hover, "DAP inspect value")
map("<leader>ds", function()
  scopes_sidebar.toggle()
end, "DAP scopes")
map("<leader>df", function()
  widgets.centered_float(widgets.frames)
end, "DAP frames and threads")
map("<leader>d0", function()
  attach_rank(0)
end, "Attach rank 0")
map("<leader>d1", function()
  attach_rank(1)
end, "Attach rank 1")

dap.listeners.after.event_initialized["vllm_debug"] = function()
  append_rank_event("debugpy attached")
  vim.notify("debugpy attached", vim.log.levels.INFO)
end

dap.listeners.before.event_terminated["vllm_debug"] = function()
  flush_repl_logs()
  append_rank_event("debugpy session terminated")
  vim.notify("debugpy session terminated", vim.log.levels.INFO)
end

dap.listeners.before.event_exited["vllm_debug"] = function()
  flush_repl_logs()
  append_rank_event("debugpy session exited")
  vim.notify("debugpy session exited", vim.log.levels.INFO)
end
