local ToolView = require("maki.tool_view")
local output_limits = require("maki.output_limits")
local partial = require("maki.partial")
local pwsh_log = require("maki.shell_log")

local LOG_LINE_BYTES = 1024 * 1024
local LOG_EXT = ".log"
local NO_SESSION_ERR = "no chat session to keep the output log under"
local FINISHED_ERR = "the command already finished"
local RECEIPT_TAIL_LINES = 20
local FALLBACK_TAIL_LINES = 2000
local FALLBACK_TAIL_BYTES = 50 * 1024
local LOG_MAX_BYTES = 32 * 1024 * 1024
local LOG_MAX_BYTES_CEILING = 1024 * 1024 * 1024
local FOREGROUND_NOTE = "[Could not start in the background (%s). Ran in the foreground.]"
local EARLIER_IN_LOG = "[%d earlier lines are in the full output log]"
local EARLIER_ROTATED = "[%d earlier lines are in the full output log or %s; the oldest may be gone]"
local EARLIER_DROPPED = "[%d earlier lines dropped]"
local FULL_OUTPUT_PATTERN = "^(.*)\nFull output: ([^\n]+)$"
local FULL_OUTPUT_LINE = "Full output: %s"
local EXPIRE_BACKGROUND = { expire = "background" }

local fallback_log_seq = 0

local function parse_cd_hint(input)
  if input.workdir then
    return input.command, input.workdir
  end
  local verb, rest = input.command:match("^([%a%-]+)%s+(.+)$")
  if not verb then
    return input.command, nil
  end
  local lower = verb:lower()
  if lower ~= "cd" and lower ~= "sl" and lower ~= "set-location" then
    return input.command, nil
  end
  local dir, tail = rest:match("^([^<>&|;$`()*?%[%]{}%s\"']+)%s*&&%s*(.+)$")
  if not dir then
    dir, tail = rest:match("^([^<>&|;$`()*?%[%]{}%s\"']+)%s*;%s*(.+)$")
  end
  if not dir then
    dir, tail = rest:match("^\"([^\"]+)\"%s*&&%s*(.+)$")
  end
  if not dir then
    dir, tail = rest:match("^'([^']+)'%s*&&%s*(.+)$")
  end
  if not dir then
    dir, tail = rest:match("^\"([^\"]+)\"%s*;%s*(.+)$")
  end
  if not dir then
    dir, tail = rest:match("^'([^']+)'%s*;%s*(.+)$")
  end
  if dir and not dir:match("^%-") then
    return tail, dir
  end
  return input.command, nil
end

local function normalize_sep(s)
  return s:gsub("\\", "/")
end

local function relative_path(p)
  local np = normalize_sep(p)
  local cwd = maki.uv.cwd()
  if cwd then
    cwd = normalize_sep(cwd)
    if np:lower():sub(1, #cwd + 1) == cwd:lower() .. "/" then
      local rel = np:sub(#cwd + 2)
      return rel == "" and "." or rel
    end
    if np:lower() == cwd:lower() then
      return "."
    end
  end
  local home = maki.uv.os_homedir()
  if home then
    home = normalize_sep(home)
    if np:lower():sub(1, #home + 1) == home:lower() .. "/" then
      local rel = np:sub(#home + 2)
      return rel == "" and "~" or "~/" .. rel
    end
  end
  return p
end

local function log_path(ctx, session)
  local call_id = ctx:tool_use_id()
  if not call_id then
    fallback_log_seq = fallback_log_seq + 1
    call_id = ("pwsh-%d-%d"):format(os.time(), fallback_log_seq)
  end
  local dir, dir_err = maki.session.data_dir({ session = session })
  if not dir then
    return nil, dir_err
  end
  return maki.fs.joinpath(dir, call_id:gsub("[^%w_%-]", "_") .. LOG_EXT)
end

local function earlier_note(log, dropped)
  if not log or log.broken or log.truncated then
    return EARLIER_DROPPED:format(dropped)
  end
  if log.rotated_path then
    return EARLIER_ROTATED:format(dropped, log.rotated_path)
  end
  return EARLIER_IN_LOG:format(dropped)
end

local function receipt(tail, path, max_bytes)
  local text, count = pwsh_log.tail_text(tail, RECEIPT_TAIL_LINES)
  local progress = FULL_OUTPUT_LINE:format(path)
  if count == 0 then
    return "Running in the background. No output yet.\n" .. progress
  end
  local heading = count == 1 and "Last line:" or ("Last %d lines:"):format(count)
  local shown = output_limits.cut_middle(text, RECEIPT_TAIL_LINES, max_bytes)
  return ("Running in the background. %s\n%s\n%s"):format(heading, shown, progress)
end

local function description_of(input)
  local description = input.description
  if not description or not description:find("%S") then
    return nil
  end
  if description == input.command or description == parse_cd_hint(input) then
    return nil
  end
  return description
end

local function create_pwsh_view(command, ctx, flush_interval_ms)
  local tol = ctx:tool_output_lines()
  local buf = maki.ui.buf()
  local view = ToolView.new(buf, {
    max_lines = (tol and tol.bash) or 3,
    keep = "tail",
    max_line_bytes = output_limits.DEFAULT_MAX_LINE_BYTES,
    flush_interval_ms = flush_interval_ms,
  })
  view:set_header(maki.split(command, "\n"))
  maki.async.run(function()
    local highlighted = maki.ui.highlight(command, "pwsh")
    if highlighted then
      view:set_header(highlighted)
    end
  end)
  buf:on("click", function()
    view:toggle()
  end)
  return buf, view
end

local description = [[Execute a PowerShell 7+ (pwsh) command.
Commands run in the session's working directory (see Environment) by default.

- Read, list, search, and edit files with dedicated tools, not Get-Content/Get-ChildItem/Select-String. pwsh is for git, builds, tests, and file management (Move-Item, Copy-Item, Remove-Item, New-Item).
- Use `workdir` param instead of `Set-Location <dir> && <cmd>` or `cd <dir> && <cmd>` patterns.
- Do NOT use to communicate text to the user.
- Chain dependent commands with `&&`. Use batch for independent ones.
- Provide a short `description` (3-5 words).
- Output sent to the model is cut beyond 2000 lines or 50KB; the reply then names a log with the full output.
- Interactive commands (prompts, ssh prompts) fail immediately.]]

maki.api.register_prompt_hint({
  slot = "tool_usage",
  content = "- Read, list, search, and edit files with dedicated tools, even outside cwd. pwsh is for git, builds, tests, and file management (Move-Item, Copy-Item, Remove-Item, New-Item).",
})

local opts = maki.api.register_options(output_limits.extend({
  timeout_secs = {
    default = 120,
    min = 5,
    desc = "Kill the command after this many seconds. A call's `timeout` param overrides it.",
  },
  background_on_timeout = {
    default = false,
    desc = "Move a command that hits its timeout to the background instead of killing it. Applies to the main agent while background tasks are on; elsewhere the command is killed.",
  },
  background_log_bytes = {
    default = LOG_MAX_BYTES,
    min = 1024,
    desc = "Size at which the output log of a command rotates to `.log.1`. A command gets a log once its output outgrows the reply or it moves to the background. Values above 1 GiB count as 1 GiB.",
  },
}))

maki.api.register_tool({
  name = "pwsh",
  kind = "execute",
  description = description,
  schema = {
    type = "object",
    properties = {
      command = { type = "string", description = "The PowerShell (pwsh) command to execute", required = true },
      timeout = { type = "integer", description = "Timeout in seconds (default 120)" },
      workdir = { type = "string", description = "Working directory (default: cwd)" },
      description = { type = "string", description = "What the command does in 3-5 words, not the command itself" },
      background = {
        type = "boolean",
        description = "Run the command in the background: returns at once, the result arrives as a message in a later turn. Without it, the call waits for the command and returns its output in this turn. Prefer for slow commands whose result your next step doesn't need.",
        needs_background = true,
      },
    },
  },
  permission = "run",
  start_annotation = { field = "timeout", kind = "timeout" },

  header = function(input)
    local _, workdir = parse_cd_hint(input)
    local dir = workdir and relative_path(workdir)
    local title = description_of(input) or ""
    if dir and dir ~= "." then
      title = title == "" and "in " .. dir or title .. " in " .. dir
    end
    return { header = title, compact = input.command }
  end,

  restore = function(input, output, is_error, ctx)
    local command = parse_cd_hint(input)
    local buf, view = create_pwsh_view(command, ctx)
    local timeout_secs = output:match("^tool pwsh timed out after (%d+)s$")
    local text, log_file = output:match(FULL_OUTPUT_PATTERN)
    text = text or output
    if timeout_secs then
      view:append({ { "Timed out after " .. timeout_secs .. "s", "dim" } })
    elseif is_error then
      local body, code = text:match("^(.-)\nExit code: (%d+)$")
      if body then
        view:append_text(body)
        view:append({ { "Exit code: " .. code, "dim" } })
      else
        view:append_text(text)
      end
    else
      if text == "Exit code: 0" or text == "" then
        view:clear()
        view:append({ { "No output", "dim" } })
      else
        view:append_text(text)
      end
    end
    if log_file then
      view:append({ { FULL_OUTPUT_LINE:format(tostring(log_file)), "dim" } })
    end
    view:finish()
    return buf
  end,

  handler = function(input, ctx)
    if not input.command then
      return { llm_output = "error: command is required", is_error = true }
    end

    local started_at = os.time()
    local command, workdir = parse_cd_hint(input)
    local timeout_secs = input.timeout or opts.timeout_secs
    local max_lines, max_bytes = output_limits.resolve(opts, ctx)

    ctx:set_deadline(timeout_secs, opts.background_on_timeout and EXPIRE_BACKGROUND or nil)

    local notes = {}
    local buf, view = create_pwsh_view(command, ctx, ToolView.STREAM_INTERVAL_MS)

    local collected = output_limits.collector(max_lines, max_bytes)
    local tail, log, log_err
    local log_gate = maki.async.semaphore(1)
    local has_output = false
    local finishing, finished = false, false

    local function open_log()
      local permit = log_gate:acquire()
      if not log and not log_err then
        local session = ctx:session_id()
        local path
        if session then
          path, log_err = log_path(ctx, session)
        else
          log_err = NO_SESSION_ERR
        end
        if path then
          local opened, open_err =
            pwsh_log.open(path, math.min(opts.background_log_bytes, LOG_MAX_BYTES_CEILING), "pwsh")
          if opened then
            log = opened
            local lines = collected:newest()
            if #lines > 0 then
              log:push(table.concat(lines, "\n") .. "\n")
            end
          else
            log_err = "cannot open the output log: " .. open_err
          end
        end
      end
      permit:release()
      return log ~= nil, log_err
    end

    local function use_tail()
      if not collected then
        return
      end
      local newest, before = collected:newest()
      collected = nil
      tail = pwsh_log.new_tail(max_lines or FALLBACK_TAIL_LINES, max_bytes or FALLBACK_TAIL_BYTES, before)
      for _, line in ipairs(newest) do
        pwsh_log.tail_push(tail, line)
      end
    end

    local function enter_background()
      if not collected then
        return true
      end
      if finishing or finished then
        return nil, FINISHED_ERR
      end
      local opened, open_err = open_log()
      if not opened then
        return nil, open_err
      end
      if finishing or finished then
        return nil, FINISHED_ERR
      end
      use_tail()
      log:drain()
      return true
    end

    local function capture(line, bytes)
      if not has_output then
        has_output = true
        view:clear()
      end
      if collected and ctx:backgrounded() then
        local entered, enter_err = enter_background()
        if not entered then
          maki.log.warn("pwsh: moved without an output log: " .. enter_err)
          use_tail()
        end
      end
      if collected and not log and not log_err and not collected:fits(bytes) then
        open_log()
      end
      if collected then
        collected:append(line, bytes)
      else
        pwsh_log.tail_push(tail, line)
      end
      if log then
        log:push(line .. "\n")
      end
      view:append(line)
    end

    local function final_output()
      if collected then
        return collected:result()
      end
      local text = output_limits.cut_middle(pwsh_log.tail_text(tail), max_lines, max_bytes)
      local dropped = pwsh_log.tail_dropped(tail)
      if dropped == 0 then
        return text
      end
      return earlier_note(log, dropped) .. "\n" .. text
    end

    local function reply_text(llm_output)
      if log then
        local log_line = FULL_OUTPUT_LINE:format(log.path)
        view:append({ { log_line, "dim" } })
        llm_output = llm_output .. "\n" .. log_line
      end
      view:finish()
      return table.concat(notes, "\n") .. (#notes > 0 and "\n" or "") .. llm_output
    end

    local function finish(exit_code)
      if finishing or finished then
        return
      end
      finishing = true
      if log then
        pcall(log.drain, log)
      end
      if finished then
        return
      end
      finished = true
      local output = final_output()
      local over_full_limit = collected ~= nil and not max_bytes and collected:truncated()

      local is_error = exit_code ~= 0 or over_full_limit
      local llm_output
      if exit_code == 0 then
        llm_output = output == "" and "Exit code: 0" or output
      else
        if output == "" then
          llm_output = "Exit code: " .. exit_code
        else
          llm_output = output .. "\nExit code: " .. exit_code
        end
      end
      if over_full_limit then
        llm_output = llm_output .. "\n" .. output_limits.FULL_LIMIT_NOTE
      end

      if output == "" then
        view:clear()
        view:append({ { "No output", "dim" } })
      end

      if exit_code ~= 0 then
        view:append({ { "Exit code: " .. exit_code, "dim" } })
      end
      if over_full_limit then
        view:append({ { output_limits.FULL_LIMIT_NOTE, "dim" } })
      end
      local reply = reply_text(llm_output)

      ctx:finish({ llm_output = reply, is_error = is_error, body = buf })
    end

    view:append({ { "Waiting for output...", "dim" } })

    local subagent = ctx:task_id() ~= "main"
    local job_env = { GIT_TERMINAL_PROMPT = "0" }
    if subagent then
      job_env.GIT_PAGER = ""
      job_env.PAGER = ""
      job_env.CI = "1"
    end

    local job, err = maki.fn.jobstart(command, {
      cwd = workdir,
      env = job_env,
      max_line_bytes = max_bytes and math.max(max_bytes, LOG_LINE_BYTES),
      on_stdout = function(_, line, _, bytes)
        capture(line, bytes)
      end,
      on_stderr = function(_, line, _, bytes)
        capture(line, bytes)
      end,
      on_exit = function(_, code)
        finish(code)
      end,
    })
    if not job then
      return { llm_output = "error: " .. err, is_error = true }
    end

    ctx:on_background(function()
      local entered, enter_err = enter_background()
      if not entered then
        return nil, enter_err
      end
      return receipt(tail, log.path, max_bytes)
    end)

    maki.async.on_cancel(function(reason)
      if finished then
        return
      end
      finished = true
      local cut = partial.cut(view, final_output(), reason, timeout_secs, started_at)
      cut.llm_output = reply_text(cut.llm_output)
      ctx:finish(cut)
    end)

    if input.background == true then
      local moved, move_err = ctx:background()
      if not moved then
        notes[#notes + 1] = FOREGROUND_NOTE:format(tostring(move_err))
      end
    end

    return nil
  end,
})
