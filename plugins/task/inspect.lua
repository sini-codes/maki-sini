-- task_inspect lets the parent agent list its running background tasks or peek
-- at a specific running subagent's recent activity without polling blindly.

local Asks = require("asks")

local DEFAULT_LAST = 6
local MAX_LAST = 20
local MAX_TEXT_CHARS = 500
local MAX_RESULT_CHARS = 240
local MAX_ARG_CHARS = 80

local DESCRIPTION =
  [[Inspect running background tasks or peek at a running background subagent's recent steps.
- Omit `id` to list all running background tasks (with id, name, status, elapsed time, and any pending question).
- Pass `id` to inspect a specific running subagent's recent messages and tool calls.

Do not poll in a loop: you are notified automatically when a task finishes or asks a question. Use this only when you genuinely need to check progress or decide whether to steer or stop a task.]]

local ID_DESCRIPTION = "Task id from its receipt. Omit to list all running background tasks."
local LAST_DESCRIPTION = "How many recent transcript messages to inspect when `id` is set (default 6, max 20)."

local function truncate(s, max_len)
  if not s or #s <= max_len then
    return s or ""
  end
  return s:sub(1, max_len) .. "... [truncated]"
end

local function one_line(s)
  return (s or ""):gsub("%s+", " "):gsub("^%s+", ""):gsub("%s+$", "")
end

local function format_duration(secs)
  if secs < 0 then
    secs = 0
  end
  if secs < 60 then
    return string.format("%ds", secs)
  elseif secs < 3600 then
    return string.format("%dm%02ds", math.floor(secs / 60), secs % 60)
  end
  return string.format("%dh%02dm", math.floor(secs / 3600), math.floor((secs % 3600) / 60))
end

local function key_arg(input)
  if type(input) ~= "table" then
    return ""
  end
  for _, k in ipairs({ "path", "pattern", "command", "query", "url", "name", "id", "question", "description" }) do
    local v = input[k]
    if type(v) == "string" and v ~= "" then
      return truncate(one_line(v), MAX_ARG_CHARS)
    end
  end
  return ""
end

local function format_messages(msgs)
  if #msgs == 0 then
    return "(no messages yet)"
  end
  local lines = {}
  for _, msg in ipairs(msgs) do
    local role = msg.role or "?"
    local parts = {}
    for _, block in ipairs(msg.content or {}) do
      local btype = block.type
      if btype == "text" then
        local text = one_line(block.text)
        if text ~= "" then
          parts[#parts + 1] = truncate(text, MAX_TEXT_CHARS)
        end
      elseif btype == "tool_use" then
        local arg = key_arg(block.input)
        if arg ~= "" then
          parts[#parts + 1] = string.format("call %s(%s)", block.name or "?", arg)
        else
          parts[#parts + 1] = string.format("call %s()", block.name or "?")
        end
      elseif btype == "tool_result" then
        local status = block.is_error and "err" or "ok"
        local body = type(block.content) == "string" and block.content or ""
        local snippet = truncate(one_line(body), MAX_RESULT_CHARS)
        parts[#parts + 1] = string.format("result[%s, %d chars]: %s", status, #body, snippet)
      elseif btype == "thinking" then
        parts[#parts + 1] = "[thinking]"
      end
    end
    if #parts > 0 then
      lines[#lines + 1] = string.format("[%s] %s", role, table.concat(parts, " | "))
    end
  end
  if #lines == 0 then
    return "(no displayable messages yet)"
  end
  return table.concat(lines, "\n")
end

local function format_list(tasks, session_id)
  if #tasks == 0 then
    return "No running background tasks."
  end
  local now = os.time()
  local lines = {}
  for _, t in ipairs(tasks) do
    local ask = Asks.get(session_id, t.id)
    local status = ask and "waiting_for_parent" or (t.status or "working")
    local elapsed = t.started_at and format_duration(now - t.started_at) or "?"
    local kind = t.subagent and "subagent" or (t.tool or "task")
    local line = string.format("- %s (%s) [%s, %s, %s]", t.id, t.name or "", kind, status, elapsed)
    if t.parent then
      line = line .. string.format(" parent=%s", t.parent)
    end
    if ask then
      line = line .. "\n  pending question: " .. truncate(one_line(ask.question), 240)
    end
    lines[#lines + 1] = line
  end
  return table.concat(lines, "\n")
end

maki.api.register_tool({
  name = "task_inspect",
  description = DESCRIPTION,
  kind = "read",
  audiences = { "main" },
  needs_background = true,
  schema = {
    type = "object",
    additionalProperties = false,
    properties = {
      id = { type = "string", description = ID_DESCRIPTION },
      last = { type = "integer", description = LAST_DESCRIPTION },
    },
  },
  header = function(input)
    return input.id or "running tasks"
  end,
  restore = function()
    return {}
  end,
  handler = function(input, ctx)
    local session_id = ctx:session_id()
    if not input.id or input.id == "" then
      local tasks, err = maki.task.list(ctx)
      if not tasks then
        return { llm_output = err, is_error = true }
      end
      return format_list(tasks, session_id)
    end

    local last = input.last or DEFAULT_LAST
    if last < 1 then
      last = 1
    elseif last > MAX_LAST then
      last = MAX_LAST
    end

    local msgs, err = maki.task.messages(ctx, input.id, { last = last })
    if not msgs then
      return { llm_output = err, is_error = true }
    end

    local header_lines = {}
    local ask = Asks.get(session_id, input.id)
    if ask then
      header_lines[#header_lines + 1] = "Status: waiting_for_parent"
      header_lines[#header_lines + 1] = "Pending question: " .. ask.question
      header_lines[#header_lines + 1] = ""
    end
    header_lines[#header_lines + 1] = format_messages(msgs)
    return table.concat(header_lines, "\n")
  end,
})
