-- Background session status notifications and `/rename`.
-- The `/sessions` modal and `Ctrl+P` shortcut now live in the native UI.

local RENAME_USAGE = "Usage: /rename <title>"

-- A background agent flipping state deserves a heads-up even when focused on
-- another tab, so the flash names the session and where to find it.
local last_status = {}
maki.api.create_autocmd("SessionStatusChanged", {
  callback = function(ev)
    local d = ev.data or {}
    local prev = last_status[d.session_id]
    last_status[d.session_id] = d.status
    if not d.focused then
      if d.status == "needs_input" then
        maki.ui.flash("◆ " .. d.title .. " needs input · /sessions")
      elseif d.status == "idle" and prev == "working" then
        maki.ui.flash("✓ " .. d.title .. " finished · /sessions")
      end
    end
  end,
})

maki.api.register_command({
  name = "/rename",
  description = "Rename the current session",
  nargs = "+",
  handler = function(opts)
    local title = opts.args:match("^%s*(.-)%s*$")
    if title == "" then
      maki.ui.flash(RENAME_USAGE)
      return
    end
    local id, err = maki.session.current()
    if err then
      maki.ui.flash(err)
      return
    end
    local _, set_err = maki.session.set_title({ id = id, title = title })
    maki.ui.flash(set_err or ('Renamed to "' .. title .. '"'))
  end,
})
