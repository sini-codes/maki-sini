-- What the task tool runs, from input checks to the prompt loop. A background
-- task is the same call moved off its turn, so it shares all of it.
--
-- Structured-output story: the subagent gets a session-local structured_output
-- tool whose handler validates the result and keeps it in `capture`. Invalid
-- input is an inline tool error the model can fix in the same run. This plugin
-- owns structured output, ask_parent coordination, and subagent concurrency.
-- Rust exposes primitives only (`maki.agent.session`,
-- `maki.json.schema_validator`, `maki.async.semaphore`, `maki.async.oneshot`).

local Asks = require("asks")

local ToolView = require("maki.tool_view")

local STRUCTURED_OUTPUT_NAME = "structured_output"
local STRUCTURED_OUTPUT_DESCRIPTION = "Report your final result. Call it exactly once when your task is complete."
local STRUCTURED_OUTPUT_ACK = "Output recorded."
local STRUCTURED_OUTPUT_PROMPT_SUFFIX = "\n\nWhen finished, call the structured_output tool with your final result."
local REPORT_BUDGET_SUFFIX = "\n\n[Report limit: keep your final response under %d bytes.]"
local MIN_REPORT_BYTES = 512
local DEFAULT_MAX_REPORT_BYTES = 8192
local MAX_ASK_PARENT_BYTES = 4096
local ASK_PARENT_NAME = "ask_parent"
local ASK_PARENT_DESCRIPTION =
  "Ask your parent agent a blocking question when you hit a genuine ambiguity or decision you cannot resolve from the codebase or task instructions. Use sparingly; prefer making reasonable progress autonomously."
local ASK_PARENT_FOREGROUND_REPLY =
  "Parent is currently waiting synchronously on this task and cannot reply mid-run. Finish your response with your question so the parent can resume you with the answer."
local ASK_PARENT_TIMEOUT_REPLY =
  "No answer from parent before timeout; proceed using your best judgment and explicitly note your assumption in your final report."
local ASK_PARENT_NO_SESSION_REPLY =
  "Parent notification channel is unavailable in this environment. Proceed using your best judgment or finish with your question in your final response."
local NON_INTERACTIVE_PROMPT = [[

# Execution environment
You are running as a subagent worker outside any user-facing terminal or prompt.
- There is no interactive user at your terminal. Never run interactive commands, TUI apps, editors, pagers, or prompts waiting on stdin (always pass non-interactive flags such as `--yes`/`-y`/`--no-pager`/`--batch`, or pipe stdin).
- Communicate results directly to your parent agent in your final response (and use `ask_parent` only when genuinely blocked on an ambiguous decision you cannot resolve from the codebase).]]

local MAX_NUDGES = 2
local MAX_SCHEMA_ERRORS = 3
local DEFAULT_THINKING = "medium"
local DEFAULT_ASK_TIMEOUT_MS = 5 * 60 * 1000
local SCHEMA_COMPILE_ERROR = "invalid output_schema"
local SCHEMA_ROOT_ERROR = "output_schema must have type object"
local STRUCTURED_MISSING_ERROR = "subagent finished without calling structured_output"
local STRUCTURED_INVALID_ERROR = "subagent result does not match output_schema"
local SUMMARY_MISSING_ERROR = "subagent finished without providing a summary"
local RESUME_OVERRIDE_ERROR = "cannot override %s when resuming an existing task"
local RESUME_RUNNING_ERROR = "task %s is still running; use task_message to communicate with it"
local NUDGE_MISSING =
  "You did not call the structured_output tool. Call it now with your final result matching its input schema."
local NUDGE_SUMMARY =
  "You finished your work but did not provide a summary. Reply with a concise summary of what you did and found."
local ASSIGNED_MODEL_CONTEXT = "model `%s`, assigned to the %s tier: "
-- How `:prompt()` words a stop: "stopped by user" or "stopped by parent agent".
local HOST_STOP = "stopped by "
local INTERRUPTED_FMT = "sub-agent interrupted: %s"
local ERROR_FMT = "sub-agent error: %s"
-- The reason keeps a line of its own, so the failure body can lift it out
-- and show it last, where a batch board looks.
local PARTIAL_LABEL = "\nPartial output:\n"
local INVALID_INPUT_PREFIX =
  "Input does not match the required schema. Fix the errors and call structured_output again:\n"

local TIERS = { strong = true, medium = true, weak = true }
local INVALID_DEFAULT_TIER = 'plugins.task.default_tier: invalid model tier "%s" (expected: strong, medium, weak)'

local Runner = {}

local opts = maki.api.register_options({
  max_concurrent = { default = 8, min = 1, desc = "Max concurrently running subagents." },
  keep_days = {
    default = 7,
    min = -1,
    desc = "Days to keep saved subagent checkpoints and spilled reports so agents can be resumed. -1 keeps them forever.",
  },
  max_report_bytes = {
    default = DEFAULT_MAX_REPORT_BYTES,
    min = MIN_REPORT_BYTES,
    desc = "Max UTF-8 bytes a subagent's final report may put into the parent context. Oversized prose spills to a file; oversized structured output is rejected inline for condensation.",
  },
  live = { default = true, desc = "Show what the subagent is doing on the task row while it runs." },
  live_lines = {
    default = 3,
    min = 1,
    desc = "Rows of the newest steps (tool calls, thoughts and the text the model wrote) the card shows while the subagent runs, in a batch too, plus a stats row once they fill it. Click a row to expand it. At most 12.",
  },
  allow_background = {
    default = true,
    desc = "Expose a `background` input and background control tools (`task_message`, `ask_parent`).",
  },
  allow_model = {
    default = true,
    desc = "Expose a `model` input that overrides the subagent model.",
  },
  allow_model_tier = {
    default = true,
    desc = "Let the model pick the subagent's model tier. Off, the subagent runs on the session model, or the tier `default_tier` names.",
  },
  default_tier = {
    type = "string",
    desc = "Model tier (`strong`, `medium` or `weak`) of a subagent whose task names none, capped at the session model's tier. Unset, it runs on the session model.",
  },
  ask_timeout_ms = {
    default = DEFAULT_ASK_TIMEOUT_MS,
    min = 1000,
    desc = "Milliseconds `ask_parent` waits for a parent reply before instructing the subagent to proceed on its best judgment.",
  },
})

if opts.default_tier and not TIERS[opts.default_tier] then
  error(string.format(INVALID_DEFAULT_TIER, opts.default_tier), 0)
end

local tier_when_omitted = opts.default_tier and string.format('the "%s" tier', opts.default_tier) or "current model"

local schema = {
  type = "object",
  required = { "prompt" },
  additionalProperties = false,
  properties = {
    description = {
      type = "string",
      description = "Short description (3-5 words). Required for new tasks; optional on resume.",
    },
    prompt = {
      type = "string",
      description = "Detailed task prompt for the agent, or new instructions on resume.",
    },
    agent = {
      type = "string",
      description = "Optional reusable name for this subagent in this chat (e.g. 'auth-reviewer'; letters, digits, '_', '-', max 64 chars). Pass it to `resume` later to continue with its full context.",
    },
    resume = {
      type = "string",
      description = "Persistent agent name or task id from this chat. Continues its saved conversation, tool results, model and thinking across turns and restarts.",
    },
    max_report_bytes = {
      type = "integer",
      description = string.format(
        "Optional per-task UTF-8 byte cap on the subagent's final report (e.g. 2048 for parallel fan-outs; clamped to [%d, %d]).",
        MIN_REPORT_BYTES,
        opts.max_report_bytes
      ),
    },
    thinking = {
      description = 'Thinking: off|adaptive|minimal|low|medium|high|xhigh|max|int budget. Defaults to "medium" (uncapped by parent; clamped only to target model).',
    },
    output_schema = {
      type = "object",
      description = "JSON Schema (object) the subagent's final result must match. When set, the result is returned as a validated JSON string.",
    },
  },
}

if opts.allow_model_tier then
  schema.properties.model_tier = {
    type = "string",
    description = "Model tier (optional, omit to use "
      .. tier_when_omitted
      .. ', capped at current tier):\n- "strong" (e.g. Opus): Deep reasoning, complex architecture, subtle bugs, most critical sections. ~5x cost of medium.\n- "medium" (e.g. Sonnet): Balanced. Refactors, features, multi-file changes.\n- "weak" (e.g. Haiku): Fast/cheap. Search, summarize, boilerplate, simple edits.',
  }
end

-- Only advertise `model` when the plugin opts in: it costs tokens in every
-- task schema, and an off-by-default flag keeps the common path lean.
if opts.allow_model then
  local tier_note = opts.allow_model_tier and " Overrides model_tier." or ""
  schema.properties.model = {
    type = "string",
    description = 'Exact model spec, e.g. "ollama/glm-5.2". You tell maki the model; maki will not guess.' .. tier_note,
  }
end

if opts.allow_background then
  schema.properties.background = {
    type = "boolean",
    description = "Run the subagent in the background: returns at once, the result arrives as a message in a later turn. Without it, the call waits for the subagent and returns its result in this turn. Set to true unless your next step needs the result. Launch all in one batch. Never sleep or poll, end your turn when idle.",
    needs_background = true,
  }
end

Runner.allow_background = opts.allow_background
Runner.allow_model_tier = opts.allow_model_tier
Runner.keep_days = opts.keep_days
Runner.max_report_bytes = opts.max_report_bytes
Runner.min_report_bytes = MIN_REPORT_BYTES
Runner.live = opts.live
Runner.live_lines = opts.live_lines
Runner.schema = schema
Runner.PARTIAL_LABEL = PARTIAL_LABEL

function Runner.resolve_report_limit(requested)
  if requested == nil then
    return opts.max_report_bytes
  end
  if type(requested) ~= "number" or math.floor(requested) ~= requested then
    return nil, string.format("max_report_bytes must be an integer >= %d", MIN_REPORT_BYTES)
  end
  if requested < MIN_REPORT_BYTES then
    return nil, string.format("max_report_bytes must be >= %d (got %d)", MIN_REPORT_BYTES, requested)
  end
  if requested > opts.max_report_bytes then
    return opts.max_report_bytes
  end
  return requested
end

function Runner.append_budget_note(msg, max_bytes)
  return msg .. string.format(REPORT_BUDGET_SUFFIX, max_bytes)
end

local slots = maki.async.semaphore(opts.max_concurrent)

-- {on_wait} runs only when every slot is taken, right before the call parks
-- for one. A cancel there raises a bare traceback, so it becomes nil: the prompt
-- that follows fails at once and says who cancelled.
function Runner.acquire_slot(on_wait)
  local permit = slots:try_acquire()
  if permit then
    return permit
  end
  on_wait()
  local ok, queued = pcall(slots.acquire, slots)
  return ok and queued or nil
end

local function bounded_errors(errors)
  local out = {}
  for i = 1, math.min(#errors, MAX_SCHEMA_ERRORS) do
    out[i] = errors[i]
  end
  return table.concat(out, "\n")
end

local function is_running(ctx, id)
  if not maki.task or type(maki.task.list) ~= "function" then
    return false
  end
  local tasks = maki.task.list(ctx)
  if type(tasks) ~= "table" then
    return false
  end
  for _, t in ipairs(tasks) do
    if t.id == id then
      return true
    end
  end
  return false
end

local function one_line(s)
  return (s or ""):gsub("%s+", " "):gsub("^%s+", ""):gsub("%s+$", "")
end

local function make_ask_parent_tool(ctx, task_name, state)
  local parent_session = ctx:session_id()
  return {
    description = ASK_PARENT_DESCRIPTION,
    input_schema = {
      type = "object",
      required = { "question" },
      additionalProperties = false,
      properties = {
        question = {
          type = "string",
          description = "The clear, self-contained question for your parent agent (include concrete options or context if helpful).",
        },
      },
    },
    handler = function(input)
      local question = type(input) == "table" and input.question or nil
      if type(question) ~= "string" or question:match("^%s*$") then
        return nil, "question must be a non-empty string"
      end
      if #question > MAX_ASK_PARENT_BYTES then
        return nil, string.format("question exceeds %d-byte limit; keep it concise", MAX_ASK_PARENT_BYTES)
      end
      if not ctx:backgrounded() then
        return ASK_PARENT_FOREGROUND_REPLY
      end
      if not parent_session then
        return ASK_PARENT_NO_SESSION_REPLY
      end

      local child_id = state.id or ctx:tool_use_id()
      local parent_call_id = ctx:tool_use_id()
      if parent_call_id == child_id then
        parent_call_id = nil
      end

      local ch = maki.async.oneshot()
      local ok, reg_err = Asks.register(parent_session, child_id, {
        id = child_id,
        name = task_name,
        parent = parent_call_id,
        question = question,
        asked_at = os.time(),
        ch = ch,
      })
      if not ok then
        return nil, reg_err
      end

      local notice = string.format(
        'Subagent %s (%s) is paused waiting for your answer:\n\n%s\n\nReply with task_message(id="%s", message="...") or stop it with task_stop(id="%s").',
        child_id,
        task_name,
        question,
        child_id,
        child_id
      )
      local snippet = one_line(question)
      if #snippet > 100 then
        snippet = snippet:sub(1, 100) .. "..."
      end
      local notified, notify_err = maki.session.notify(notice, {
        session = parent_session,
        wake = true,
        display = string.format("Subagent %s asks: %s", task_name, snippet),
      })
      if not notified then
        Asks.clear(parent_session, child_id, false)
        return nil, "could not notify parent: " .. tostring(notify_err)
      end

      local answer, wait_err = ch:wait(opts.ask_timeout_ms)
      if answer ~= nil then
        Asks.clear(parent_session, child_id, false)
        return answer
      end
      if wait_err == "timeout" then
        Asks.clear(parent_session, child_id, true)
        return ASK_PARENT_TIMEOUT_REPLY
      end
      Asks.clear(parent_session, child_id, false)
      return nil, wait_err or "cancelled"
    end,
  }
end

function Runner.prepare(input, ctx, previous, max_report_bytes)
  local effective_limit, limit_err = Runner.resolve_report_limit(
    max_report_bytes ~= nil and max_report_bytes or input.max_report_bytes
  )
  if limit_err then
    return nil, limit_err
  end

  -- Compile early: a bad schema costs zero tokens. Models often leave out
  -- the root type, and tool inputs are always objects, so fill it in
  -- instead of bouncing the call.
  local validator
  local output_schema = input.output_schema
  if output_schema then
    if (output_schema.type or "object") ~= "object" then
      return nil, SCHEMA_ROOT_ERROR
    end
    output_schema.type = "object"
    local compile_err
    validator, compile_err = maki.json.schema_validator(output_schema)
    if compile_err then
      return nil, SCHEMA_COMPILE_ERROR .. ": " .. compile_err
    end
  end

  local resume_id = not previous and input.resume or nil
  local saved_meta = previous
  if resume_id then
    if is_running(ctx, resume_id) then
      return nil, string.format(RESUME_RUNNING_ERROR, resume_id)
    end
    if input.model then
      return nil, string.format(RESUME_OVERRIDE_ERROR, "model")
    end
    if input.model_tier then
      return nil, string.format(RESUME_OVERRIDE_ERROR, "model_tier")
    end
    if input.thinking ~= nil then
      return nil, string.format(RESUME_OVERRIDE_ERROR, "thinking")
    end
    local meta, saved_err = maki.agent.saved(ctx, resume_id)
    if not meta then
      return nil, saved_err
    end
    saved_meta = meta
  end

  local model, model_err
  if saved_meta and saved_meta.model_spec then
    model = { spec = saved_meta.model_spec }
  else
    model, model_err = maki.agent.resolve_model(ctx, {
      tier = opts.allow_model_tier and input.model_tier or opts.default_tier,
      spec = opts.allow_model and input.model or nil,
    })
    if model_err then
      return nil, model_err
    end
  end

  local audience = "general_sub"
  local prompt_id = "general"
  local tool_defs, tools_err = maki.agent.tools(ctx, {
    audience = audience,
    spec = model.spec,
    mcp = true,
  })
  if tools_err then
    return nil, tools_err
  end

  local system, system_err = maki.agent.system_prompt(ctx, {
    prompt_id = prompt_id,
    instructions = true,
    tools = tool_defs,
  })
  if system_err then
    return nil, system_err
  end
  system = system .. NON_INTERACTIVE_PROMPT

  local capture = validator and {} or nil
  local local_tools = {}
  local has_local_tools = false
  if validator then
    has_local_tools = true
    local_tools[STRUCTURED_OUTPUT_NAME] = {
      description = STRUCTURED_OUTPUT_DESCRIPTION,
      input_schema = output_schema,
      handler = function(value)
        local errs = validator:validate(value)
        if errs then
          capture.last_errors = bounded_errors(errs)
          return nil, INVALID_INPUT_PREFIX .. capture.last_errors
        end
        local encoded, encode_err = maki.json.encode(value)
        if encode_err then
          return nil, "failed to encode structured_output: " .. tostring(encode_err)
        end
        if #encoded > effective_limit then
          capture.last_errors = string.format(
            "Structured output is %d bytes (limit %d bytes). Condense fields and call structured_output again.",
            #encoded,
            effective_limit
          )
          return nil, capture.last_errors
        end
        capture.value = value
        capture.encoded = encoded
        return STRUCTURED_OUTPUT_ACK
      end,
    }
  end

  local ask_state = { id = nil }
  if opts.allow_background and maki.async and maki.async.oneshot then
    has_local_tools = true
    local_tools[ASK_PARENT_NAME] = make_ask_parent_tool(ctx, input.description, ask_state)
  end

  local thinking = saved_meta and saved_meta.thinking or input.thinking or DEFAULT_THINKING

  local base_message = input.prompt .. (validator and STRUCTURED_OUTPUT_PROMPT_SUFFIX or "")
  return {
    options = {
      model_spec = model.spec,
      system = system,
      tools = tool_defs,
      local_tools = has_local_tools and local_tools or nil,
      audience = audience,
      mcp = true,
      name = input.description,
      thinking = thinking,
      fast = saved_meta and saved_meta.fast,
      resume_from = resume_id,
    },
    message = Runner.append_budget_note(base_message, effective_limit),
    has_structured_output = validator ~= nil,
    max_report_bytes = effective_limit,
    capture = capture,
    ask_state = ask_state,
    model_spec = model.spec,
    -- The user may have made the assignment long ago and logged out of its
    -- provider since. Naming it turns a bare 401 into something they can fix.
    error_context = model.assigned_tier and string.format(ASSIGNED_MODEL_CONTEXT, model.spec, model.assigned_tier)
      or "",
  }
end

-- Nudges go on the same card, so its calls carry over from the first prompt.
function Runner.run(sess, prepared, card)
  if prepared.ask_state and sess.id then
    prepared.ask_state.id = sess:id()
  end
  local prompt_opts = Runner.live and { view = card, lines = Runner.live_lines } or nil
  local capture = prepared.capture
  local result, err = sess:prompt(prepared.message, prompt_opts)
  local retries = 0
  while not err and retries < MAX_NUDGES do
    if capture and not capture.value then
      retries = retries + 1
      result, err = sess:prompt(NUDGE_MISSING, prompt_opts)
    elseif not capture and result.text == "" then
      retries = retries + 1
      result, err = sess:prompt(NUDGE_SUMMARY, prompt_opts)
    else
      break
    end
  end

  if err then
    -- A stop is someone's choice, not the model's fault, so it names no model.
    local reason
    if err:sub(1, #HOST_STOP) == HOST_STOP then
      reason = ToolView.STOPPED_LEAD .. err:sub(#HOST_STOP + 1)
    else
      reason = (result and INTERRUPTED_FMT or ERROR_FMT):format(prepared.error_context .. err)
    end
    -- A result alongside the error means the run was cut short after
    -- streaming some text, and half a transcript beats a bare error.
    local partial_text = result and result.text or nil
    local reply = partial_text and reason .. PARTIAL_LABEL .. partial_text or reason
    return { llm_output = reply, reason = reason, partial_text = partial_text, is_error = true }
  end
  if capture and not capture.value then
    local msg = capture.last_errors and (STRUCTURED_INVALID_ERROR .. ":\n" .. capture.last_errors)
      or STRUCTURED_MISSING_ERROR
    return { llm_output = msg, reason = msg, is_error = true }
  end
  if not capture and result.text == "" then
    return { llm_output = SUMMARY_MISSING_ERROR, reason = SUMMARY_MISSING_ERROR, is_error = true }
  end
  local encoded = capture and (capture.encoded or maki.json.encode(capture.value)) or nil
  return {
    llm_output = encoded or result.text,
    is_structured = capture ~= nil,
    format = "markdown",
  },
    Runner.live and result.stats or nil
end

return Runner
