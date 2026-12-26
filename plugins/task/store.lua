-- Disk-backed durable checkpoints, alias resolution, single-writer claims,
-- and UTF-8-safe bounded report spilling shared across `init.lua`, `runner.lua`,
-- and `inspect.lua`.

local M = {}

local SAVED_TRANSCRIPT = "%s.json"
local SAVED_TASK = "%s.task.json"
local SAVED_STAGED_TRANSCRIPT = "%s.staged.%s.json"
local SAVED_REPORT = "%s.%d.report.md"
local UNSAFE_ID_CHARS = "[^%w_%-]"
local ALIAS_PATTERN = "^[%w_%-]+$"
local MAX_ALIAS_LEN = 64
local EVERY_SAVED_JSON = "*/task/*.json"
local EVERY_SAVED_REPORT = "*/task/*.report.md"
local SECONDS_PER_DAY = 24 * 60 * 60
local UTF8_CONTINUATION = "^[\128-\191]"

-- Running agents keyed by canonical_task_path -> token (weak values so a
-- handler dropped mid-await releases its claim automatically).
local in_use = setmetatable({}, { __mode = "v" })

-- Synchronously reserved aliases keyed by session_id -> owner_key -> alias -> token
-- (weak values so a handler dropped mid-await releases its reservation automatically).
local claimed_aliases = {}

-- Live running aliases keyed by session_id -> alias -> { id = runtime_id, canonical_id = ..., owner = ... }.
-- Weak-free table cleared on task end (inside pcall cleanup) and SessionEnd.
local live_aliases = {}

local function sess_key(sid)
  return sid or "__headless__"
end

local function owner_key(owner)
  return owner or "__main__"
end

function M.validate_alias(alias)
  if type(alias) ~= "string" then
    return nil, "agent must be a string"
  end
  if #alias == 0 or #alias > MAX_ALIAS_LEN then
    return nil, string.format("agent name must be 1..%d characters", MAX_ALIAS_LEN)
  end
  if not alias:match(ALIAS_PATTERN) then
    return nil, "agent name may only contain letters, digits, '_' and '-'"
  end
  return alias
end

function M.data_dir(sid)
  return sid and maki.session.data_dir({ session = sid }) or nil
end

function M.saved_paths(sid, id: string)
  local dir = M.data_dir(sid)
  if not dir then
    return nil
  end
  local name = id:gsub(UNSAFE_ID_CHARS, "_")
  return {
    dir = dir,
    id = id,
    transcript = maki.fs.joinpath(dir, SAVED_TRANSCRIPT:format(name)),
    task = maki.fs.joinpath(dir, SAVED_TASK:format(name)),
  }
end

function M.staged_transcript_path(saved, nonce: string)
  local safe_id = saved.id:gsub(UNSAFE_ID_CHARS, "_")
  local safe_nonce = nonce:gsub(UNSAFE_ID_CHARS, "_")
  return maki.fs.joinpath(saved.dir, SAVED_STAGED_TRANSCRIPT:format(safe_id, safe_nonce))
end

function M.report_path(sid, canonical_id: string, turn: number)
  local dir = M.data_dir(sid)
  if not dir then
    return nil
  end
  local safe_id = canonical_id:gsub(UNSAFE_ID_CHARS, "_")
  return maki.fs.joinpath(dir, SAVED_REPORT:format(safe_id, turn))
end

-- Must not yield between check and set, or two callers could both win.
function M.claim(saved, token)
  if not saved then
    return false
  end
  if in_use[saved.task] then
    return false
  end
  in_use[saved.task] = token
  return true
end

function M.is_claimed(saved)
  return saved ~= nil and in_use[saved.task] ~= nil
end

function M.release_token(token)
  for path, holder in pairs(in_use) do
    if holder == token then
      in_use[path] = nil
    end
  end
  for sk, owners in pairs(claimed_aliases) do
    for ok_key, aliases in pairs(owners) do
      for alias, holder in pairs(aliases) do
        if holder == token then
          aliases[alias] = nil
        end
      end
      if next(aliases) == nil then
        owners[ok_key] = nil
      end
    end
    if next(owners) == nil then
      claimed_aliases[sk] = nil
    end
  end
end

-- Must not yield between check and set, or two concurrent batch callers could both win.
function M.claim_alias(sid, owner, alias, token)
  if not alias then
    return true
  end
  local sk = sess_key(sid)
  local ok_key = owner_key(owner)
  local owners = claimed_aliases[sk]
  if not owners then
    owners = {}
    claimed_aliases[sk] = owners
  end
  local aliases = owners[ok_key]
  if not aliases then
    aliases = setmetatable({}, { __mode = "v" })
    owners[ok_key] = aliases
  end
  local existing = aliases[alias]
  if existing and existing ~= token then
    return false
  end
  aliases[alias] = token
  return true
end

function M.is_alias_claimed(sid, owner, alias)
  local owners = claimed_aliases[sess_key(sid)]
  local aliases = owners and owners[owner_key(owner)]
  return aliases ~= nil and aliases[alias] ~= nil
end

-- Mint a unique canonical agent id and claim its saved paths without overwriting
-- any existing saved agent files on disk.
function M.claim_fresh_saved(sid, base_id: string, token)
  local dir = M.data_dir(sid)
  if not dir then
    return base_id, nil
  end
  local candidate = base_id
  local seq = 1
  while true do
    local saved = M.saved_paths(sid, candidate)
    if saved and M.claim(saved, token) then
      local task_exists = maki.fs.metadata(saved.task) ~= nil
      local transcript_exists = maki.fs.metadata(saved.transcript) ~= nil
      if not task_exists and not transcript_exists then
        return candidate, saved
      end
      in_use[saved.task] = nil
    end
    seq = seq + 1
    candidate = string.format("%s-%d", base_id, seq)
  end
end

function M.register_live_alias(sid, alias, entry)
  if not alias then
    return
  end
  local k = sess_key(sid)
  local map = live_aliases[k]
  if not map then
    map = {}
    live_aliases[k] = map
  end
  map[alias] = entry
end

function M.unregister_live_alias(sid, alias, token)
  if not alias then
    return
  end
  local k = sess_key(sid)
  local map = live_aliases[k]
  if map and map[alias] and map[alias].token == token then
    map[alias] = nil
    if next(map) == nil then
      live_aliases[k] = nil
    end
  end
end

function M.lookup_live_alias(sid, alias, owner)
  local map = live_aliases[sess_key(sid)]
  local entry = map and map[alias] or nil
  if entry and (owner == nil or entry.owner == owner) then
    return entry
  end
  return nil
end

function M.live_alias_for_runtime_id(sid, runtime_id)
  local map = live_aliases[sess_key(sid)]
  if not map then
    return nil
  end
  for alias, entry in pairs(map) do
    if entry.runtime_id == runtime_id then
      return alias, entry
    end
  end
  return nil
end

-- No mkdir: it would bring back the dir of a chat deleted while its task runs.
function M.write_record(saved, record)
  local text, err = maki.json.encode(record)
  if text then
    _, err = maki.fs.atomic_write(saved.task, text)
  end
  if err then
    maki.log.warn("task: could not save " .. saved.task .. ": " .. err)
  end
  return not err
end

function M.remove(path)
  if not path then
    return
  end
  local _, err = maki.fs.rm(path, { force = true })
  if err then
    maki.log.warn("task: could not remove " .. path .. ": " .. err)
  end
end

function M.forget_saved(saved)
  M.remove(saved.task)
  M.remove(saved.transcript)
end

-- Read a `.task.json` record without loading its transcript.
function M.read_record(task_path)
  local text = maki.fs.read(task_path)
  if not text then
    return nil
  end
  local record = maki.json.decode(text)
  if type(record) ~= "table" then
    return nil
  end
  return record
end

-- List saved agent records in this chat belonging to `owner` (if non-nil).
-- Returns an array of `{ record = ..., saved = { dir, id, transcript, task } }`,
-- sorted by `updated_at` descending.
function M.list_saved(sid, owner)
  local dir = M.data_dir(sid)
  if not dir then
    return {}
  end
  local paths = maki.fs.glob("*.task.json", { path = dir, gitignore = false })
  if type(paths) ~= "table" then
    return {}
  end
  local out = {}
  for _, task_path in ipairs(paths) do
    local record = M.read_record(task_path)
    if record and (owner == nil or record.owner == owner) then
      local base = maki.fs.basename(task_path) or ""
      local stem = base:gsub("%.task%.json$", "")
      local canonical_id = (type(record.agent_id) == "string" and record.agent_id ~= "") and record.agent_id or stem
      local transcript_path = maki.fs.joinpath(dir, stem .. ".json")
      if maki.fs.metadata(transcript_path) then
        out[#out + 1] = {
          record = record,
          saved = {
            dir = dir,
            id = canonical_id,
            transcript = transcript_path,
            task = task_path,
          },
        }
      end
    end
  end
  table.sort(out, function(a, b)
    local ta = tonumber(a.record.updated_at) or 0
    local tb = tonumber(b.record.updated_at) or 0
    if ta ~= tb then
      return ta > tb
    end
    return a.saved.id < b.saved.id
  end)
  return out
end

-- Resolve an alias or canonical id to a saved `{ record, saved }` entry owned by `owner`.
-- Note: direct id lookup checks `saved_paths(sid, ref)` first (rejecting path traversal
-- via `UNSAFE_ID_CHARS` normalization); if not found or owner mismatches, scans `*.task.json`
-- for a matching `record.agent == ref` (only when `ref` is a valid alias).
function M.find_saved(sid, ref: string, owner)
  local direct = M.saved_paths(sid, ref)
  if direct then
    local record = M.read_record(direct.task)
    if record then
      -- Only accept direct file match when the caller did not pass path separators
      -- that collapsed to an existing id (e.g. "../task/toolu_1" -> "___task_toolu_1"
      -- won't match anyway, and check record.agent_id if present).
      local matched_id = (record.agent_id == nil) or (record.agent_id == ref)
      if matched_id and (owner == nil or record.owner == owner) then
        return {
          record = record,
          saved = direct,
        }
      end
    end
  end
  if not ref:match(ALIAS_PATTERN) then
    return nil
  end
  local all = M.list_saved(sid, owner)
  for _, entry in ipairs(all) do
    if entry.record.agent == ref then
      return entry
    end
  end
  return nil
end

function M.load_saved(saved)
  local record = M.read_record(saved.task)
  local checkpoint = record and maki.agent.load_checkpoint(saved.transcript)
  if not checkpoint then
    return nil
  end
  return { record = record, checkpoint = checkpoint, saved = saved }
end

-- Read raw transcript messages array from a saved checkpoint JSON file on disk
-- (used by `task_inspect` when inspecting a finished saved agent).
function M.read_saved_messages(transcript_path, last)
  local text, err = maki.fs.read(transcript_path)
  if not text then
    return nil, err
  end
  local doc, dec_err = maki.json.decode(text)
  if type(doc) ~= "table" or type(doc.messages) ~= "table" then
    return nil, dec_err or "invalid checkpoint transcript"
  end
  local msgs = doc.messages
  if not last or last >= #msgs then
    return msgs
  end
  local out = {}
  local start_idx = #msgs - last + 1
  for i = start_idx, #msgs do
    out[#out + 1] = msgs[i]
  end
  return out
end

-- Check whether an alias is already in use (either reserved, live, or saved on disk) for this chat & owner.
-- Pass `token` when checking on behalf of a caller that already reserved the alias via `claim_alias`.
function M.alias_exists(sid, alias, owner, token)
  local owners = claimed_aliases[sess_key(sid)]
  local aliases = owners and owners[owner_key(owner)]
  local holder = aliases and aliases[alias]
  if holder and holder ~= token then
    return true, "running"
  end
  if M.lookup_live_alias(sid, alias, owner) then
    return true, "running"
  end
  local all = M.list_saved(sid, owner)
  for _, entry in ipairs(all) do
    if entry.record.agent == alias then
      return true, "saved"
    end
  end
  return false
end

local expiry_started = false
function M.drop_expired(saved, keep_days)
  if expiry_started or not keep_days or keep_days <= 0 or not saved then
    return
  end
  expiry_started = true
  maki.async.spawn(function()
    local all_chats = maki.fs.dirname(maki.fs.dirname(maki.fs.dirname(saved.task)))
    local cutoff = os.time() - keep_days * SECONDS_PER_DAY
    for _, pattern in ipairs({ EVERY_SAVED_JSON, EVERY_SAVED_REPORT }) do
      local paths, err = maki.fs.glob(pattern, { path = all_chats, gitignore = false })
      if err then
        maki.log.warn("task: could not look for old checkpoints: " .. err)
      elseif type(paths) == "table" then
        for _, path in ipairs(paths) do
          local meta = maki.fs.metadata(path)
          if meta and meta.mtime and meta.mtime < cutoff then
            M.remove(path)
          end
        end
      end
    end
  end)
end

-- Truncate `s` to at most `max_bytes` UTF-8 bytes without splitting a multi-byte
-- codepoint. Never panics, even for `max_bytes <= 0`.
function M.utf8_prefix(s: string, max_bytes: number): string
  if max_bytes <= 0 then
    return ""
  end
  if #s <= max_bytes then
    return s
  end
  local cut = max_bytes
  while cut > 0 and s:find(UTF8_CONTINUATION, cut + 1) do
    cut = cut - 1
  end
  return s:sub(1, cut)
end

-- Format the agent identity footer appended to prose completions.
function M.agent_footer(canonical_id: string, alias: string?): string
  if alias and alias ~= "" then
    return string.format("\n\n[agent: %s (%s)]", alias, canonical_id)
  end
  return string.format("\n\n[agent: %s]", canonical_id)
end

-- Strip a trailing `[agent: ...]` footer for clean UI rendering (without altering llm_output).
function M.strip_agent_footer(text: string): string
  if type(text) ~= "string" then
    return text
  end
  return (text:gsub("\n\n%[agent: [^%]\n]+%]$", ""))
end

-- Spill `full_text` to `<session_data_dir>/task/<canonical_id>.<turn>.report.md`
-- if possible. Returns `(path, nil)` on success or `(nil, err)` on failure.
local function spill_report(sid, canonical_id, turn, full_text)
  local path = M.report_path(sid, canonical_id, turn)
  if not path then
    return nil, "no session data dir"
  end
  local dir = maki.fs.dirname(path)
  if dir and not maki.fs.metadata(dir) then
    local _, mkdir_err = maki.fs.mkdir(dir, { parents = true })
    if mkdir_err then
      return nil, mkdir_err
    end
  end
  local ok, write_err = maki.fs.atomic_write(path, full_text)
  if not ok then
    return nil, write_err or "write failed"
  end
  return path, nil
end

-- Bound a prose report (plus optional leading `prefix` and optional trailing `footer`
-- such as `[agent: ...]`) strictly within `max_bytes`. Oversized prose is spilled
-- atomically to a `.report.md` file and truncated on a UTF-8 codepoint boundary
-- with a truncation notice.
function M.bound_prose(text: string, max_bytes: number, opts)
  opts = opts or {}
  local lead = opts.prefix or ""
  local footer = opts.footer or ""
  local total = lead .. text .. footer
  if #total <= max_bytes then
    return total, false, nil
  end

  local spill_path, spill_err = spill_report(opts.sid, opts.canonical_id or "task", opts.turn or 1, text)

  local function build_notice(kept_bytes)
    if spill_path then
      return string.format(
        "\n\n[Report truncated (%d -> %d bytes). Full report saved: %s]",
        #text,
        kept_bytes,
        spill_path
      )
    end
    return string.format(
      "\n\n[Report truncated (%d -> %d bytes); could not save full report: %s]",
      #text,
      kept_bytes,
      tostring(spill_err or "unknown error")
    )
  end

  -- Fixed-point iteration (at most 4 steps) so the reported `kept_bytes` digit width
  -- matches the exact prefix length and `#lead + #prefix + #notice + #footer <= max_bytes`.
  local kept_budget = max_bytes - #lead - #footer - #build_notice(#text)
  local prefix = ""
  local notice = ""
  for _ = 1, 4 do
    if kept_budget < 0 then
      kept_budget = 0
    end
    prefix = M.utf8_prefix(text, kept_budget)
    notice = build_notice(#prefix)
    local over = (#lead + #prefix + #notice + #footer) - max_bytes
    if over <= 0 then
      break
    end
    kept_budget = #prefix - over
  end

  local out = lead .. prefix .. notice .. footer
  if #out > max_bytes then
    -- Extreme edge case: even lead + notice + footer exceeds `max_bytes`.
    -- Never panic; keep lead + notice + footer if possible or clamp cleanly.
    if #(lead .. notice .. footer) <= max_bytes then
      out = lead .. notice .. footer
    elseif #(notice .. footer) <= max_bytes then
      out = notice .. footer
    else
      out = M.utf8_prefix(out, max_bytes)
    end
  end
  return out, true, spill_path
end

-- Bound an error/partial output string strictly within `max_bytes`, preserving
-- the leading lines (resume hint + reason) while spilling and truncating oversized
-- partial output cleanly.
function M.bound_partial_error(lead_prefix: string, partial_label: string, partial_text: string, max_bytes: number, opts)
  opts = opts or {}
  local full = lead_prefix .. partial_label .. partial_text
  if #full <= max_bytes then
    return full, false, nil
  end

  local spill_path, spill_err =
    spill_report(opts.sid, opts.canonical_id or "task", opts.turn or 1, partial_text)

  local function build_notice(kept_bytes)
    if spill_path then
      return string.format(
        "\n\n[Report truncated (%d -> %d bytes). Full report saved: %s]",
        #partial_text,
        kept_bytes,
        spill_path
      )
    end
    return string.format(
      "\n\n[Report truncated (%d -> %d bytes); could not save full report: %s]",
      #partial_text,
      kept_bytes,
      tostring(spill_err or "unknown error")
    )
  end

  local overhead = #lead_prefix + #partial_label
  local kept_budget = max_bytes - overhead - #build_notice(#partial_text)
  local prefix = ""
  local notice = ""
  for _ = 1, 4 do
    if kept_budget < 0 then
      kept_budget = 0
    end
    prefix = M.utf8_prefix(partial_text, kept_budget)
    notice = build_notice(#prefix)
    local over = (overhead + #prefix + #notice) - max_bytes
    if over <= 0 then
      break
    end
    kept_budget = #prefix - over
  end

  local out = lead_prefix .. partial_label .. prefix .. notice
  if #out > max_bytes then
    -- If lead + notice alone exceed max_bytes, preserve lead_prefix + notice if possible, else clamp.
    if #(lead_prefix .. notice) <= max_bytes then
      out = lead_prefix .. notice
    else
      out = M.utf8_prefix(out, max_bytes)
    end
  end
  return out, true, spill_path
end

maki.api.create_autocmd("SessionEnd", {
  callback = function(ev)
    if ev.data and ev.data.session_id then
      local sk = sess_key(ev.data.session_id)
      live_aliases[sk] = nil
      claimed_aliases[sk] = nil
    end
  end,
})

return M
