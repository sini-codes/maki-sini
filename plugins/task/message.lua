-- task_message reaches a subagent the task tool moved to the background, either
-- to answer a pending `ask_parent` question or to steer it.

local Asks = require("asks")

local DESCRIPTION =
  [[Message a running background subagent by id and message: answer its pending `ask_parent` question, or steer it with a new fact, changed scope, or "wrap up now".
- If the subagent is paused waiting on `ask_parent`, this delivers your message directly as its answer and resumes it (`interrupt` is ignored).
- Otherwise it is delivered as steering after its current step (or immediately if `interrupt = true`, cutting the current step and running tools short).]]
local ID_DESCRIPTION =
  "Task id from the '(task <id>)' tag in its receipt (or the child id from a pending question). A batch's id reaches every subagent in it for steering."
local MESSAGE_DESCRIPTION = "Your answer or steering instruction for the subagent"
local INTERRUPT_DESCRIPTION = "Cut the current step short (steering only; ignored when answering a pending question)"
local ANSWERED = "Answered %s's pending question."
local TIMED_OUT_QUEUED = "Question had already timed out; queued as steering for %s."
local TIMED_OUT_INTERRUPTED = "Question had already timed out; interrupted %s with the message."
local QUEUED = "Message queued for %s."
local INTERRUPTED = "Interrupted %s with the message."

local function remaining_asks_note(session_id)
  local remaining = Asks.list(session_id)
  if #remaining == 0 then
    return ""
  end
  local items = {}
  for _, entry in ipairs(remaining) do
    items[#items + 1] = string.format("%s (%s)", entry.id, entry.name)
  end
  return "\nStill waiting for reply: " .. table.concat(items, ", ")
end

maki.api.register_tool({
  name = "task_message",
  description = DESCRIPTION,
  audiences = { "main" },
  needs_background = true,
  schema = {
    type = "object",
    required = { "id", "message" },
    additionalProperties = false,
    properties = {
      id = { type = "string", description = ID_DESCRIPTION },
      message = { type = "string", description = MESSAGE_DESCRIPTION },
      interrupt = { type = "boolean", description = INTERRUPT_DESCRIPTION },
    },
  },
  header = function(input)
    return input.id
  end,
  -- A restore hook that returns nothing would also drop the restored header.
  restore = function()
    return {}
  end,
  handler = function(input, ctx)
    local session_id = ctx:session_id()
    local status, matched = Asks.answer(session_id, input.id, input.message)
    if status == "ambiguous" then
      local ids = {}
      for _, entry in ipairs(matched) do
        ids[#ids + 1] = string.format("%s (%s)", entry.id, entry.name)
      end
      return {
        llm_output = "Multiple subagents under "
          .. input.id
          .. " are waiting for replies. Answer each by its own id: "
          .. table.concat(ids, ", "),
        is_error = true,
      }
    elseif status == "answered" then
      return ANSWERED:format(matched.name) .. remaining_asks_note(session_id)
    end

    local interrupt = input.interrupt == true
    local sent, err = maki.task.send(ctx, input.id, input.message, { interrupt = interrupt })
    if not sent then
      return { llm_output = err, is_error = true }
    end

    local was_timed_out = Asks.consume_timed_out(session_id, input.id)
    local reply
    if was_timed_out then
      reply = (interrupt and TIMED_OUT_INTERRUPTED or TIMED_OUT_QUEUED):format(sent.name)
    else
      reply = (interrupt and INTERRUPTED or QUEUED):format(sent.name)
    end
    return reply .. remaining_asks_note(session_id)
  end,
})
