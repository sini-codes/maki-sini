-- task_inspect lets the parent agent discover running background tasks and
-- durable resumable agents in this chat, or peek at a specific running or
-- saved subagent's recent messages without polling blindly.

local Asks = require("asks")
local Store = require("store")

local DEFAULT_LAST = 6
local MAX_LAST = 20
local MAX_SAVED_LIST = 20
local MAX_TEXT_CHARS = 500
local MAX_RESULT_CHARS = 240
local MAX_ARG_CHARS = 80

local DESCRIPTION = [[Inspect running background tasks and persistent resumable agents, or peek at a subagent's recent steps.
- Omit `id` to list all running background tasks AND durable resumable agents in this chat (with agent alias, id, description, model, status, turns, and age).
- Pass `id` (a running task id, persistent agent name, or saved agent id) to inspect its recent messages and tool calls.

Do not poll in a loop: you are notified automatically when a background task finishes or asks a question. Use this to discover persistent agents (e.g. after compaction/restart) or check progress before steering or resuming.]]

local ID_DESCRIPTION =
  "Running task id, persistent agent name, or saved agent id. Omit to list running tasks and resumable agents."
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
  elseif secs < 86400 then
    return string.format("%dh%02dm", math.floor(secs / 3600), math.floor((secs % 3600) / 60))
  end
  return string.format("%dd%02dh", math.floor(secs / 86400), math.floor((secs % 86400) / 3600))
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

local function format_running(tasks, session_id)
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
    local alias = Store.live_alias_for_runtime_id(session_id, t.id)
    local label = alias and string.format("%s (%s, agent=%s)", t.id, t.name or "", alias)
      or string.format("%s (%s)", t.id, t.name or "")
    local line = string.format("- %s [%s, %s, %s]", label, kind, status, elapsed)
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

local function format_saved(entries)
  if #entries == 0 then
    return nil
  end
  local now = os.time()
  local lines = { "Resumable agents:" }
  local limit = math.min(#entries, MAX_SAVED_LIST)
  for i = 1, limit do
    local entry = entries[i]
    local rec = entry.record
    local id = entry.saved.id
    local alias = (type(rec.agent) == "string" and rec.agent ~= "") and rec.agent or nil
    local desc = rec.description or (rec.input and rec.input.description) or ""
    local model = rec.model_spec or "?"
    local status = rec.status or (rec.was_error and "error" or "done")
    local turns = tonumber(rec.turns) or 1
    local age = rec.updated_at and (format_duration(now - rec.updated_at) .. " ago") or "?"
    local head = alias and string.format("- %s (id=%s)", alias, id) or string.format("- %s", id)
    lines[#lines + 1] = string.format(
      "%s: %s [%s, model=%s, %d %s, %s]",
      head,
      truncate(one_line(desc), 80),
      status,
      model,
      turns,
      turns == 1 and "turn" or "turns",
      age
    )
  end
  if #entries > limit then
    lines[#lines + 1] = string.format("... (%d more)", #entries - limit)
  end
  return table.concat(lines, "\n")
end

maki.api.register_tool({
  name = "task_inspect",
  description = DESCRIPTION,
  kind = "read",
  audiences = { "main" },
  schema = {
    type = "object",
    additionalProperties = false,
    properties = {
      id = { type = "string", description = ID_DESCRIPTION },
      last = { type = "integer", description = LAST_DESCRIPTION },
    },
  },
  header = function(input)
    return input.id or "tasks & agents"
  end,
  restore = function()
    return {}
  end,
  handler = function(input, ctx)
    local session_id = ctx:session_id()
    local owner = ctx:task_id()

    if not input.id or input.id == "" then
      local tasks, list_err
      if maki.task and type(maki.task.list) == "function" then
        tasks, list_err = maki.task.list(ctx)
      end
      if not tasks then
        tasks = {}
      end
      local running_text = format_running(tasks, session_id)
      local saved_entries = Store.list_saved(session_id, owner)
      -- Exclude entries currently claimed/running so they aren't shown twice as resumable.
      local resumable = {}
      for _, entry in ipairs(saved_entries) do
        if not Store.is_claimed(entry.saved) then
          resumable[#resumable + 1] = entry
        end
      end
      local saved_text = format_saved(resumable)
      if saved_text then
        return running_text .. "\n\n" .. saved_text
      end
      if list_err and #tasks == 0 and #resumable == 0 then
        return { llm_output = list_err, is_error = true }
      end
      return running_text
    end

    local last = input.last or DEFAULT_LAST
    if last < 1 then
      last = 1
    elseif last > MAX_LAST then
      last = MAX_LAST
    end

    -- Resolve running alias -> runtime id if currently running.
    local live = Store.lookup_live_alias(session_id, input.id, owner)
    local target_id = live and live.runtime_id or input.id

    local msgs, err
    if maki.task and type(maki.task.messages) == "function" then
      msgs, err = maki.task.messages(ctx, target_id, { last = last })
    end
    if msgs then
      local header_lines = {}
      if live then
        header_lines[#header_lines + 1] = string.format("Agent: %s (id=%s, running)", input.id, live.canonical_id)
      end
      local ask = Asks.get(session_id, target_id)
      if ask then
        header_lines[#header_lines + 1] = "Status: waiting_for_parent"
        header_lines[#header_lines + 1] = "Pending question: " .. ask.question
        header_lines[#header_lines + 1] = ""
      end
      header_lines[#header_lines + 1] = format_messages(msgs)
      return table.concat(header_lines, "\n")
    end

    -- Not currently running: look up saved persistent agent by alias or id (owner-filtered).
    local saved_entry = Store.find_saved(session_id, input.id, owner)
    if saved_entry then
      local saved_msgs, read_err = Store.read_saved_messages(saved_entry.saved.transcript, last)
      if not saved_msgs then
        return { llm_output = "could not read saved transcript: " .. tostring(read_err), is_error = true }
      end
      local rec = saved_entry.record
      local alias = (type(rec.agent) == "string" and rec.agent ~= "") and rec.agent or nil
      local status = rec.status or (rec.was_error and "error" or "done")
      local turns = tonumber(rec.turns) or 1
      local model = rec.model_spec or "?"
      local title = alias and string.format("%s (id=%s)", alias, saved_entry.saved.id) or saved_entry.saved.id
      local header_lines = {
        string.format("Saved agent: %s [%s, model=%s, %d %s]", title, status, model, turns, turns == 1 and "turn" or "turns"),
        format_messages(saved_msgs),
      }
      return table.concat(header_lines, "\n")
    end

    return {
      llm_output = err or string.format("no running task or resumable agent with id %q in this chat.", input.id),
      is_error = true,
    }
  end,
})
