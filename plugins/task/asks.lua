-- Pending questions from background subagents blocked in `ask_parent`.
-- Shared across `runner.lua` (which registers and awaits asks), `message.lua`
-- (which resolves them via `task_message`), and `inspect.lua` (which surfaces
-- them in `task_inspect`).
--
-- Keyed by `parent_session_id` -> `task_id` -> entry so sessions stay isolated.

local M = {}

-- pending[session_id][task_id] = {
--   id = task_id,
--   name = task_name,
--   parent = parent_call_id?,
--   question = string,
--   asked_at = os.time(),
--   ch = Oneshot,
-- }
local pending = {}

-- timed_out[session_id][task_id] = true when an ask timed out before a reply,
-- cleared once consumed by `task_message` or when the session ends.
local timed_out = {}

local function key(session_id)
  return session_id or "__headless__"
end

local function bucket(map, session_id, create)
  local k = key(session_id)
  local t = map[k]
  if not t and create then
    t = {}
    map[k] = t
  end
  return t
end

function M.has(session_id, task_id)
  local b = bucket(pending, session_id, false)
  return b ~= nil and b[task_id] ~= nil
end

function M.get(session_id, task_id)
  local b = bucket(pending, session_id, false)
  return b and b[task_id] or nil
end

function M.register(session_id, task_id, entry)
  local b = bucket(pending, session_id, true)
  if b[task_id] then
    return false, "a question from this subagent is already awaiting a reply"
  end
  local t = bucket(timed_out, session_id, false)
  if t then
    t[task_id] = nil
  end
  b[task_id] = entry
  return true
end

function M.clear(session_id, task_id, was_timeout)
  local b = bucket(pending, session_id, false)
  if b then
    b[task_id] = nil
    if next(b) == nil then
      pending[key(session_id)] = nil
    end
  end
  if was_timeout then
    local t = bucket(timed_out, session_id, true)
    t[task_id] = true
  end
end

function M.consume_timed_out(session_id, task_id)
  local t = bucket(timed_out, session_id, false)
  if not t or not t[task_id] then
    return false
  end
  t[task_id] = nil
  if next(t) == nil then
    timed_out[key(session_id)] = nil
  end
  return true
end

-- Resolves a pending question for `task_id`. Returns:
--   "answered", entry
--   "ambiguous", entries   (when `task_id` is a batch parent matching >1 pending child)
--   nil                    (no pending question for `task_id`)
function M.answer(session_id, task_id, reply_text)
  local b = bucket(pending, session_id, false)
  if not b then
    return nil
  end
  local entry = b[task_id]
  if entry then
    b[task_id] = nil
    if next(b) == nil then
      pending[key(session_id)] = nil
    end
    entry.ch:send(reply_text)
    return "answered", entry
  end
  local matches = {}
  for _, e in pairs(b) do
    if e.parent == task_id then
      matches[#matches + 1] = e
    end
  end
  if #matches > 1 then
    table.sort(matches, function(a, c)
      return a.id < c.id
    end)
    return "ambiguous", matches
  elseif #matches == 1 then
    local only = matches[1]
    b[only.id] = nil
    if next(b) == nil then
      pending[key(session_id)] = nil
    end
    only.ch:send(reply_text)
    return "answered", only
  end
  return nil
end

function M.list(session_id)
  local b = bucket(pending, session_id, false)
  if not b then
    return {}
  end
  local out = {}
  for _, entry in pairs(b) do
    out[#out + 1] = entry
  end
  table.sort(out, function(a, c)
    if a.asked_at ~= c.asked_at then
      return a.asked_at < c.asked_at
    end
    return a.id < c.id
  end)
  return out
end

function M.clear_session(session_id)
  local k = key(session_id)
  local b = pending[k]
  if b then
    pending[k] = nil
  end
  timed_out[k] = nil
end

maki.api.create_autocmd("SessionEnd", {
  callback = function(ev)
    if ev.data and ev.data.session_id then
      M.clear_session(ev.data.session_id)
    end
  end,
})

return M
