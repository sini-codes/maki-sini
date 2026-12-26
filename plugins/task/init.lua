-- This plugin owns the /tasks picker over the subagents spawned here:
-- picker.lua registers the command and the keymap when this file is loaded, so
-- the two cannot be enabled apart and left pointing at each other's absence.

local ToolView = require("maki.tool_view")
local output_limits = require("maki.output_limits")
local Asks = require("asks")
local Store = require("store")
require("jobs")
require("picker")
require("stop")
-- task_inspect lets the orchestrator discover both running background tasks
-- and durable resumable agents (including after compaction or restart).
require("inspect")

local Runner = require("runner")
-- Steering is for parents that chose background delegation; the rest should
-- not pay for task_message's tool definition.
if Runner.allow_background then
  require("message")
end

local DEFAULT_OUTPUT_LINES = 3
local STAT_SEP = " · "
-- A task waiting for a slot has no subagent yet, so this is the one frame the
-- plugin draws on the card itself.
local WAIT_MARK = "○ "
local WAIT_TEXT = "waiting for a free subagent slot"
local WAIT_FRAME = { { { WAIT_MARK, "dim" }, { WAIT_TEXT, "dim" } } }
local MOVED_RECEIPT = "Subagent %s"
-- The runtime tail names task_stop beside the id tag; the plugin's own line
-- anchors task_message there, where the model first learns the id.
local STEER_NOTE = ". Message it with task_message while it runs"
local FOREGROUND_NOTE = ToolView.FOREGROUND_LEAD .. "%s). Ran in the foreground.]"

local CONTINUE = "Continue the original task from where you stopped."
local RESUME_CALL = '{"resume":%q,"description":"resume","prompt":"'
  .. CONTINUE
  .. '"}. `prompt` can carry new instructions instead.'
local NO_CHECKPOINT = "no resumable task with id %s in this chat."
local STILL_RUNNING = "Task %s is still running."
local RESUME_ALLOWED_ERR =
  "A resumed task only accepts resume, prompt, background, description and max_report_bytes."
local ALIAS_EXISTS_ERR =
  'Agent %q already exists in this chat. Pass resume = %q to continue it instead of creating a duplicate.'

local description = [[Launch an autonomous general-purpose subagent with full tool and skill access to perform tasks independently. Best combined with batch.

Notes:
1. Launch multiple tasks concurrently when possible.
2. Specify `model` and `thinking` (default "medium", uncapped by parent) as needed for the task.
3. Persistent agents & multi-turn resume: give a task an optional reusable `agent` name (e.g. `agent = "auth-reviewer"`), or use the `[agent: ...]` handle returned on completion. Pass that `agent` name or id to `resume` later to continue its conversation and tool results across successful turns, failures, compactions, and restarts.
4. Bounded reports: final responses are capped at `max_report_bytes` (default 8192; pass a smaller per-task cap like 2048 for parallel fan-outs). Oversized prose spills to a file; oversized `output_schema` JSON is rejected inline for condensation.
5. Use `task_inspect` to list running tasks and persistent resumable agents or inspect recent messages; for background tasks, use `task_message` to steer or answer an `ask_parent` question, and `task_stop` to cancel.
6. The agent's result is not visible to the user. Summarize it in your response.
7. Tell it to return concise summaries with file:line refs, not full file contents.
]]

local example = {
  description = "Find auth middleware",
  prompt = "Search the codebase for authentication middleware. Return file paths and a summary of how auth is implemented.",
}
-- A model copies the fields of an example, so one must not name a parameter
-- the schema hides.
if Runner.allow_model_tier then
  example.model_tier = "weak"
end
local examples = { example }

local function output_lines(ctx)
  local tol = ctx:tool_output_lines()
  return (tol and tol.task) or DEFAULT_OUTPUT_LINES
end

local function counted(count, word)
  return count .. " " .. word .. (count == 1 and "" or "s")
end

local function stats_line(stats)
  local line = { { counted(stats.turns, "turn") .. STAT_SEP .. counted(stats.tool_calls, "call"), "dim" } }
  if stats.failed_tool_calls > 0 then
    line[2] = { STAT_SEP, "dim" }
    line[3] = { stats.failed_tool_calls .. " failed", "tool_error_dim" }
  end
  return line
end

-- Standalone runs render markdown on the Rust side (format = "markdown").
-- This mirrors it for restore, batch children and a row that drew a card.
local function result_body(output, ctx, stats)
  local display = Store.strip_agent_footer(output)
  return ToolView.restore_markdown(display, false, {
    max_lines = output_lines(ctx),
    keep = "head",
    max_line_bytes = output_limits.DEFAULT_MAX_LINE_BYTES,
    footer = stats and { stats_line(stats) },
  })
end

-- What the user sees of a failed or stopped run: the card's last {frame}, if
-- it drew one, then the reply without the notes that talk to the model. The
-- user already watched the card run where it ran. The reason goes last, where
-- a batch board looks for a child's newest row. The host writes the whole
-- reply once more under a body that lacks the reply's last line, so the view
-- keeps the tail and never cuts a line short.
local function failure_body(output, ctx, frame)
  local reason, lines = ToolView.task_reply(output)
  while #lines > 0 and not lines[#lines]:find("%S") do
    lines[#lines] = nil
  end
  local buf = maki.ui.buf()
  local view = ToolView.new(buf, {
    max_lines = output_lines(ctx),
    keep = "tail",
  })
  if frame and #frame > 0 then
    view:set_header(frame)
  end
  for _, line in ipairs(lines) do
    view:append(line)
  end
  view:append(reason)
  view:finish()
  buf:on("click", function()
    view:toggle()
  end)
  return buf
end

local function run_task(input, ctx, token)
  local sid = ctx:session_id()
  local owner = ctx:task_id()
  local previous
  local alias

  if input.resume then
    for key in pairs(input) do
      if
        key ~= "resume"
        and key ~= "prompt"
        and key ~= "background"
        and key ~= "description"
        and key ~= "max_report_bytes"
      then
        return {
          llm_output = RESUME_ALLOWED_ERR,
          is_error = true,
        }
      end
    end

    -- Check live alias first so a running named agent reports STILL_RUNNING
    -- even before its first turn flushes a transcript file.
    local live = Store.lookup_live_alias(sid, input.resume, owner)
    if live then
      return { llm_output = STILL_RUNNING:format(input.resume), is_error = true }
    end

    -- Resolve alias or id to canonical saved entry BEFORE claiming `in_use`.
    local found = Store.find_saved(sid, input.resume, owner)
    local target_saved = found and found.saved or Store.saved_paths(sid, input.resume)

    -- Synchronous claim (no yield between check and set): prevents concurrent
    -- alias vs canonical-id double-resume races.
    if target_saved and not Store.claim(target_saved, token) then
      return { llm_output = STILL_RUNNING:format(input.resume), is_error = true }
    end

    previous = target_saved and Store.load_saved(target_saved)
    if previous and previous.record.owner ~= owner then
      return { llm_output = NO_CHECKPOINT:format(input.resume), is_error = true }
    end
    if not previous then
      -- Fallback for legacy in-memory `maki.agent.saved` (e.g. without session data dir).
      local has_data_dir = Store.data_dir(sid) ~= nil
      if has_data_dir then
        return { llm_output = NO_CHECKPOINT:format(input.resume), is_error = true }
      end
    end
    alias = previous and previous.record.agent or nil
  else
    if not input.description or not input.prompt then
      return { llm_output = "A new task requires description and prompt.", is_error = true }
    end
    if input.agent ~= nil then
      local valid, alias_err = Store.validate_alias(input.agent)
      if not valid then
        return { llm_output = alias_err, is_error = true }
      end
      -- Reserve synchronously BEFORE yielding to any disk scan so two concurrent
      -- batch calls with the same alias cannot both pass `alias_exists`.
      if not Store.claim_alias(sid, owner, valid, token) then
        return { llm_output = ALIAS_EXISTS_ERR:format(valid, valid), is_error = true }
      end
      if Store.alias_exists(sid, valid, owner, token) then
        return { llm_output = ALIAS_EXISTS_ERR:format(valid, valid), is_error = true }
      end
      alias = valid
    end
  end

  local task_input = previous and previous.record.input or input
  local effective_limit_override = input.max_report_bytes
  if effective_limit_override == nil and previous then
    effective_limit_override = previous.record.input and previous.record.input.max_report_bytes
  end

  local prepared, prepare_err = Runner.prepare(task_input, ctx, previous and previous.record, effective_limit_override)
  if prepare_err then
    return { llm_output = prepare_err, is_error = true }
  end

  -- Scratch, so the host never picks this empty card as the row's body when it
  -- looks for one on its own.
  local card = maki.ui.buf({ scratch = true })

  -- Opened before the slot wait, so a moved task waiting for a slot can
  -- already take messages: they ride with its first prompt.
  local prior_was_error = previous and previous.record.was_error == true
  if previous then
    prepared.options.checkpoint = previous.checkpoint
    local resume_prompt = (input.prompt and input.prompt ~= "") and input.prompt or CONTINUE
    if prepared.has_structured_output and not prior_was_error then
      resume_prompt = resume_prompt .. "\n\nWhen finished, call the structured_output tool with your final result."
    end
    prepared.message = Runner.append_budget_note(resume_prompt, prepared.max_report_bytes)
    if prepared.capture then
      -- Retain pre-failure captured value only when recovering an interrupted/failed run
      -- AND the previously recorded JSON still fits within the new `max_report_bytes`.
      if prior_was_error and previous.record.value ~= nil then
        local prev_encoded = maki.json.encode(previous.record.value)
        if prev_encoded and #prev_encoded <= prepared.max_report_bytes then
          prepared.capture.value = previous.record.value
          prepared.capture.encoded = prev_encoded
        else
          prepared.capture.value = nil
          prepared.capture.encoded = nil
          prepared.message = prepared.message
            .. string.format(
              "\n\nYour previously recorded structured output (%d bytes) exceeds the new %d-byte limit. Call structured_output again with a condensed result.",
              prev_encoded and #prev_encoded or 0,
              prepared.max_report_bytes
            )
        end
      else
        prepared.capture.value = nil
        prepared.capture.encoded = nil
      end
    end
  end

  local sess, sess_err = maki.agent.session(ctx, prepared.options)
  if sess_err then
    return { llm_output = prepared.error_context .. sess_err, is_error = true }
  end

  local runtime_id = sess:id()
  -- Canonical identity stays stable across multi-turn resumes. For a brand-new task,
  -- mint a unique id if the provider repeated a call id that already exists on disk
  -- or is currently claimed, so we never overwrite an existing idle agent.
  local canonical_id
  local saved
  local staged_transcript
  local save_err
  local prev_turns = previous and (tonumber(previous.record.turns) or 1) or 0
  local turn_number = prev_turns + 1
  local run_started_at = os.time()

  if previous then
    canonical_id = previous.record.agent_id or previous.saved.id
    saved = previous.saved
    -- Stage the new turn's transcript in a separate file so the previous
    -- generation stays intact if saving fails mid-run or disk is full.
    -- Remove any leftover staged file from an earlier crashed run before writing.
    staged_transcript = Store.staged_transcript_path(saved, runtime_id .. "_" .. tostring(turn_number))
    Store.remove(staged_transcript)
    local _, err = sess:save_to(staged_transcript)
    save_err = err
    if save_err then
      maki.log.warn("task: could not save " .. staged_transcript .. ": " .. save_err)
    end
  else
    canonical_id, saved = Store.claim_fresh_saved(sid, runtime_id, token)
    if saved then
      local _, err = sess:save_to(saved.transcript)
      save_err = err
      if save_err then
        maki.log.warn("task: could not save " .. saved.transcript .. ": " .. save_err)
      end
    end
  end

  local record = {
    agent_id = canonical_id,
    agent = alias,
    owner = owner,
    description = (previous and previous.record.description) or task_input.description,
    input = task_input,
    model_spec = prepared.options.model_spec,
    thinking = prepared.options.thinking,
    fast = prepared.options.fast,
    turns = turn_number,
    status = "running",
    updated_at = os.time(),
    was_error = prior_was_error,
    value = prepared.capture and prepared.capture.value or nil,
  }

  if saved and not previous then
    -- New task: write initial `.task.json` so crash mid-run is resumable.
    Store.write_record(saved, record)
    Store.drop_expired(saved, Runner.keep_days)
  elseif saved and previous then
    Store.drop_expired(saved, Runner.keep_days)
  end

  if alias then
    Store.register_live_alias(sid, alias, {
      runtime_id = runtime_id,
      canonical_id = canonical_id,
      owner = owner,
      token = token,
    })
  end

  local function receipt()
    local note = Runner.allow_background and STEER_NOTE or ""
    return string.format(MOVED_RECEIPT, prepared.options.name) .. note
  end

  -- pcall so a raised error cannot leak the permit, pending ask, alias, or session:
  -- left to the garbage collector it keeps the subagent's event relay alive
  -- on an idle VM.
  local foreground_note, permit
  local run_in_background = Runner.allow_background and input.background == true
  local ok, out, counts = pcall(function()
    -- A background task moves before it waits for a slot, so a full house
    -- never holds the model's turn. Once moved it still queues for a slot
    -- like any other task. A blocking task only gets its hook once it holds a
    -- slot. Moving fails where background work is off (a zero
    -- --background-timeout), and then the task simply runs blocking.
    if run_in_background then
      ctx:on_background(receipt)
      local moved, move_err = ctx:background()
      if not moved then
        foreground_note = string.format(FOREGROUND_NOTE, tostring(move_err))
      end
    end

    -- Shown only while every slot is taken, moved subagents included.
    permit = Runner.acquire_slot(function()
      card:set_lines(WAIT_FRAME, { head = #WAIT_FRAME })
      ctx:live_buf(card)
    end)
    card:set_lines({})

    if not run_in_background then
      ctx:on_background(receipt)
    end
    if Runner.live then
      ctx:live_buf(card)
    end
    return Runner.run(sess, prepared, card)
  end)

  if prepared.ask_state and prepared.ask_state.id then
    Asks.clear(sid, prepared.ask_state.id, false)
  end
  if alias then
    Store.unregister_live_alias(sid, alias, token)
  end

  -- Apply hard report bounds BEFORE closing/reporting to the parent or task tab,
  -- so foreground returns, background notices, and batch children all stay bounded.
  local is_stopped = ok and out.is_error and ToolView.is_stopped(out.llm_output)
  local resume_handle = alias or canonical_id
  local resume_hint_prefix = nil

  local foreground_lead = foreground_note and (foreground_note .. "\n\n") or ""
  local raw_prose = (ok and not out.is_error and not out.is_structured) and out.llm_output or nil

  -- Close flushes the final transcript to disk (staged_transcript or saved.transcript).
  -- Apply prose report bounds BEFORE `sess:close()` so the task tab sees the bounded text.
  if raw_prose ~= nil then
    local footer = Store.agent_footer(canonical_id, alias)
    out.llm_output = Store.bound_prose(raw_prose, prepared.max_report_bytes, {
      sid = sid,
      canonical_id = canonical_id,
      turn = turn_number,
      prefix = foreground_lead,
      footer = footer,
    })
  elseif ok and out.is_error and out.partial_text ~= nil then
    -- Bound partial output ahead of `sess:close()` so any task tab / background notice
    -- also receives a bounded report; the final failure reply below re-bounds with
    -- the resume hint prefix once checkpoint persistence is confirmed.
    out.llm_output = Store.bound_partial_error(
      foreground_lead .. (out.reason or ""),
      Runner.PARTIAL_LABEL,
      out.partial_text,
      prepared.max_report_bytes,
      {
        sid = sid,
        canonical_id = canonical_id,
        turn = turn_number,
      }
    )
  end

  local close_payload = ok and out or { llm_output = tostring(out), is_error = true }
  local _, close_save_err = sess:close(close_payload)
  if permit then
    permit:release()
  end

  -- Check if an error happened on the first turn before `saved` had any transcript
  -- (or if the user stopped the task).
  local checkpoint_persisted = false
  if saved then
    if not ok then
      -- Raised Lua error: discard staged file if any, keep previous checkpoint intact.
      if staged_transcript then
        Store.remove(staged_transcript)
      else
        Store.forget_saved(saved)
      end
    elseif is_stopped then
      -- Explicit stop leaves NO resumable checkpoint (honor stop semantics).
      if staged_transcript then
        Store.remove(staged_transcript)
      end
      Store.forget_saved(saved)
    else
      -- Persist durable checkpoint for BOTH successful completions AND failed/interrupted runs.
      local transcript_ready = false
      if staged_transcript then
        local staged_meta = not save_err and not close_save_err and maki.fs.metadata(staged_transcript) or nil
        local fresh_staged = staged_meta ~= nil
          and (staged_meta.mtime == nil or staged_meta.mtime + 1 >= run_started_at)
        if fresh_staged then
          local renamed, rename_err = maki.fs.rename(staged_transcript, saved.transcript)
          if renamed then
            transcript_ready = true
          else
            maki.log.warn("task: could not swap staged checkpoint " .. staged_transcript .. ": " .. tostring(rename_err))
            Store.remove(staged_transcript)
          end
        else
          if close_save_err then
            maki.log.warn(
              "task: keeping prior checkpoint because final flush failed for "
                .. staged_transcript
                .. ": "
                .. tostring(close_save_err)
            )
          elseif not save_err and staged_meta ~= nil then
            maki.log.warn("task: discarding stale staged checkpoint " .. staged_transcript)
          end
          Store.remove(staged_transcript)
        end
      else
        transcript_ready = not close_save_err and maki.fs.metadata(saved.transcript) ~= nil
      end

      if transcript_ready then
        record.updated_at = os.time()
        record.was_error = out.is_error == true
        if out.is_error then
          record.status = ctx:cancelled() and "interrupted" or "error"
          record.value = prepared.capture and prepared.capture.value
        else
          record.status = "done"
          record.value = nil
        end
        checkpoint_persisted = Store.write_record(saved, record)
      elseif not previous then
        -- First turn produced no transcript (e.g. failed before any round): remove orphan record.
        Store.forget_saved(saved)
      elseif maki.fs.metadata(saved.transcript) ~= nil then
        -- Resumed turn failed to save its new staged transcript, but the prior checkpoint
        -- remains safely on disk and is still resumable.
        checkpoint_persisted = true
      end
    end
  end

  if not ok then
    error(out, 0)
  end

  -- Bound error/partial outputs and attach failure resume hint (preserving failure reason & resume hint).
  if out.is_error then
    if checkpoint_persisted and not is_stopped then
      local lead = ctx:cancelled() and ToolView.CUT_RESUME_LEAD or ToolView.RESUME_LEAD
      resume_hint_prefix = lead .. RESUME_CALL:format(resume_handle) .. "\n"
    end
    local lead_prefix = foreground_lead .. (resume_hint_prefix or "") .. (out.reason or out.llm_output)
    if out.partial_text ~= nil then
      out.llm_output = Store.bound_partial_error(
        lead_prefix,
        Runner.PARTIAL_LABEL,
        out.partial_text,
        prepared.max_report_bytes,
        {
          sid = sid,
          canonical_id = canonical_id,
          turn = turn_number,
        }
      )
    else
      local body = (resume_hint_prefix or "") .. out.llm_output
      out.llm_output = Store.bound_prose(body, prepared.max_report_bytes, {
        sid = sid,
        canonical_id = canonical_id,
        turn = turn_number,
        prefix = foreground_lead,
      })
    end
  end

  -- The card stays on the row until the reply's body replaces it: a good run
  -- shows its result, a failed one the card's last frame above why it failed.
  -- Keep `llm_output` pure JSON when `output_schema` succeeded (never prepend `foreground_note`).
  if out.is_error then
    local body_text = foreground_lead ~= "" and out.llm_output:sub(1, #foreground_lead) == foreground_lead
      and out.llm_output:sub(#foreground_lead + 1)
      or out.llm_output
    out.body = failure_body(body_text, ctx, card:get_lines())
  elseif out.is_structured then
    local display = foreground_note and (foreground_lead .. out.llm_output) or out.llm_output
    out.body = result_body(display, ctx, counts)
  else
    local body_text = foreground_lead ~= "" and out.llm_output:sub(1, #foreground_lead) == foreground_lead
      and out.llm_output:sub(#foreground_lead + 1)
      or out.llm_output
    out.body = result_body(body_text, ctx, counts)
  end
  return out
end

local function handler(input, ctx)
  local token = {}
  local ok, out = pcall(run_task, input, ctx, token)
  Store.release_token(token)
  if not ok then
    error(out, 0)
  end
  return out
end

local function header(input)
  return input.description or input.agent or input.resume
end

local function restore(_input, output, is_error, ctx)
  if is_error then
    -- Older builds put the hint last. The failure body leaves it out, so the
    -- host would print the whole reply again below it. With no body, the
    -- host prints it just once. A split, because an unanchored match for the
    -- last line is quadratic in its length and can stall the shared VM.
    local lines = maki.split(output, "\n")
    for i = #lines, 1, -1 do
      if lines[i]:find("%S") then
        if ToolView.is_resume_hint(lines[i]) then
          return nil
        end
        break
      end
    end
    return failure_body(output, ctx)
  end
  return result_body(output, ctx)
end

maki.api.register_tool({
  name = "task",
  description = description,
  kind = "execute",
  audiences = { "main", "workflow" },
  examples = examples,
  schema = Runner.schema,
  handler = handler,
  header = header,
  restore = restore,
})
