#![allow(clippy::disallowed_methods)]

use maki_lua::test_support::wait_next;
use std::cell::Cell;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedReceiver;

use maki_agent::tools::ToolRegistry;
use maki_lua::agent_autocmd::{HostEvent, host_event_fields};
use maki_lua::test_support::{content_omitted_message, fire_autocmd, runtime};
use maki_lua::{Permission, PluginHost, PluginPermissions, SessionEndReason, UiAction};
use maki_providers::{ContentBlock, ImageMediaType, ImageSource, Message, Role, TokenUsage};
use maki_storage::id::MakiId;
use test_case::test_case;
use tokio::join;

const PROBE_SCHEMA: &str = r#"{ type = "object", properties = {}, additionalProperties = false }"#;
/// Generous on purpose. A bound a slow machine can trip is a bound that fails
/// for the wrong reason, and this one is only reached when something is stuck.
const DISPATCH_TIMEOUT: Duration = Duration::from_secs(30);
const DISPATCH_POLL: Duration = Duration::from_millis(10);

fn host() -> (Arc<ToolRegistry>, PluginHost) {
    let reg = Arc::new(ToolRegistry::new());
    let host = PluginHost::new(Arc::clone(&reg)).unwrap();
    (reg, host)
}

fn load(host: &PluginHost, name: &str, source: &str) {
    host.load_source(name, source)
        .unwrap_or_else(|e| panic!("{name} failed:\n{e}"));
}

fn exec_tool(reg: &ToolRegistry, name: &str) -> String {
    runtime().block_on(run_tool(reg, name))
}

async fn run_tool(reg: &ToolRegistry, name: &str) -> String {
    let entry = reg
        .get(name)
        .unwrap_or_else(|| panic!("tool {name} not registered"));
    let inv = entry
        .tool
        .parse(&serde_json::json!({}))
        .expect("parse failed");
    let ctx = maki_agent::tools::test_support::stub_ctx();
    let out = inv
        .execute(&ctx)
        .await
        .output
        .unwrap_or_else(|e| panic!("tool {name} failed: {e}"));
    match out {
        maki_agent::ToolOutput::Plain(s) => s.text,
        other => panic!("unexpected output: {other:?}"),
    }
}

fn probe_tool(name: &str, body: &str) -> String {
    format!(
        r#"
maki.api.register_tool({{
    name = "{name}",
    description = "probe",
    schema = {PROBE_SCHEMA},
    audiences = {{ "main" }},
    handler = function()
        {body}
    end
}})
"#
    )
}

// ---------------------------------------------------------------- events

const CONTENT_READER: &str = "content_reader";
const CONTENT_BLIND: &str = "content_blind";
const SENTINEL_EVENT: &str = "User";
const SENTINEL_FLASH: &str = "sentinel";
const PAYLOAD_VALUE: &str = "x";

/// Flashes `<plugin>:<sorted data keys>` for each {event} it receives.
fn key_reporter(plugin: &str, event: &str) -> String {
    format!(
        r#"
maki.api.create_autocmd("{event}", {{
    callback = function(ev)
        local keys = {{}}
        for key in pairs(ev.data) do keys[#keys + 1] = key end
        table.sort(keys)
        maki.ui.flash("{plugin}:" .. table.concat(keys, ","))
    end,
}})
maki.api.create_autocmd("{SENTINEL_EVENT}", {{
    callback = function() maki.ui.flash("{SENTINEL_FLASH}") end,
    once = true,
}})
"#
    )
}

fn sorted_keys<'a>(keys: impl Iterator<Item = &'a &'static str>) -> String {
    let mut keys: Vec<&str> = keys.copied().collect();
    keys.sort_unstable();
    keys.join(",")
}

/// Everything flashed up to the first sentinel. Dispatch is sequential on the
/// Lua thread, so whatever the events before it caused is already in.
fn flashes_until_sentinel(ui: &mut UnboundedReceiver<UiAction>) -> Vec<String> {
    let mut out = Vec::new();
    loop {
        match wait_next(ui, DISPATCH_TIMEOUT) {
            Some(UiAction::Flash(msg)) if msg == SENTINEL_FLASH => return out,
            Some(UiAction::Flash(msg)) => out.push(msg),
            Some(_) => {}
            None => panic!("sentinel never flashed, got {out:?}"),
        }
    }
}

/// A plugin without `session_read` still hears the event, minus the content,
/// and is told so once rather than on every event.
#[test_case("TurnComplete" ; "turn_complete")]
#[test_case("TurnStart" ; "turn_start")]
#[test_case("ToolDone" ; "tool_done")]
#[test_case("CompactionDone" ; "compaction_done")]
#[test_case("InputChanged" ; "input_changed")]
fn content_fields_are_left_out_without_session_read(event: &str) {
    let fields = host_event_fields(event).expect("a content event is classified");
    let (_reg, mut host) = host();
    let mut ui = host.take_ui_action_rx().unwrap();
    load(&host, CONTENT_READER, &key_reporter(CONTENT_READER, event));
    load_granted(
        &host,
        CONTENT_BLIND,
        &key_reporter(CONTENT_BLIND, event),
        without_session_read(),
    );

    let payload: serde_json::Map<String, serde_json::Value> = fields
        .content
        .iter()
        .chain(fields.metadata)
        .map(|key| ((*key).to_owned(), PAYLOAD_VALUE.into()))
        .collect();
    let events = host.event_handle();
    fire_autocmd(&events, event, payload.clone().into());
    fire_autocmd(&events, event, payload.into());
    fire_autocmd(&events, SENTINEL_EVENT, serde_json::json!({}));

    let everything = format!(
        "{CONTENT_READER}:{}",
        sorted_keys(fields.content.iter().chain(fields.metadata))
    );
    let metadata = format!("{CONTENT_BLIND}:{}", sorted_keys(fields.metadata.iter()));
    let warning = content_omitted_message(CONTENT_BLIND, event, fields.content);
    assert_eq!(
        flashes_until_sentinel(&mut ui),
        [
            everything.clone(),
            warning,
            metadata.clone(),
            everything,
            metadata
        ]
    );
}

fn without_session_read() -> PluginPermissions {
    let mut blind = PluginPermissions::trusted();
    blind.set(Permission::SessionRead, false);
    blind
}

/// The reply arrives as the table `maki.session.messages` builds rather than as
/// JSON: a null inside a tool call survives, and an image stays a handle. The host
/// adds it on the Lua thread, so a plugin without `session_read` loses it there too.
#[test]
fn turn_complete_message_arrives_as_a_session_table() {
    const READER: &str = "reply_reader";
    const BLIND: &str = "reply_blind";
    let fields = host_event_fields("TurnComplete").expect("TurnComplete is classified");
    let (_reg, mut host) = host();
    let mut ui = host.take_ui_action_rx().unwrap();
    load(&host, READER, &reply_reporter(READER));
    load_granted(&host, BLIND, &reply_reporter(BLIND), without_session_read());
    fire_reply(&host, &reply_with_null_and_image());
    assert_eq!(
        [
            next_flash(&mut ui),
            next_flash(&mut ui),
            next_flash(&mut ui)
        ],
        [
            format!("{READER}:seen=true,null=true,image=userdata"),
            content_omitted_message(BLIND, "TurnComplete", fields.content),
            format!("{BLIND}:seen=false,null=nil,image=nil"),
        ],
    );
}

/// No listener holds `session_read`, so the reply is never built. The event
/// still arrives without it, and the plugin is still told it was left out.
#[test]
fn an_unbuilt_reply_is_still_reported_as_left_out() {
    let fields = host_event_fields("TurnComplete").expect("TurnComplete is classified");
    let (_reg, mut host) = host();
    let mut ui = host.take_ui_action_rx().unwrap();
    load_granted(
        &host,
        CONTENT_BLIND,
        &reply_reporter(CONTENT_BLIND),
        without_session_read(),
    );
    fire_reply(&host, &reply_with_null_and_image());
    assert_eq!(
        [next_flash(&mut ui), next_flash(&mut ui)],
        [
            content_omitted_message(CONTENT_BLIND, "TurnComplete", fields.content),
            format!("{CONTENT_BLIND}:seen=false,null=nil,image=nil"),
        ],
    );
}

/// A reply holding the two values JSON would mangle: a null in a tool call and
/// an image.
fn reply_with_null_and_image() -> Message {
    const IMAGE_BASE64: &str = "aW1hZ2U=";
    Message {
        role: Role::Assistant,
        content: vec![
            ContentBlock::tool_use("t1", "read", serde_json::json!({ "path": null })),
            ContentBlock::Image {
                source: ImageSource::new(ImageMediaType::Png, IMAGE_BASE64.into()),
            },
        ],
        ..Default::default()
    }
}

fn fire_reply(host: &PluginHost, reply: &Message) {
    host.event_handle().fire(
        None,
        HostEvent::TurnComplete {
            message: reply,
            usage: &TokenUsage::default(),
            duration_ms: 0,
            ttft_ms: None,
            context_size: None,
            context_window: 0,
            id: None,
        },
    );
}

/// Flashes what a reply looks like, without indexing one a plugin may not get.
fn reply_reporter(plugin: &str) -> String {
    format!(
        r#"
maki.api.create_autocmd("TurnComplete", {{
    callback = function(ev)
        local msg = ev.data.message
        local content = msg and msg.content or {{}}
        maki.ui.flash(("%s:seen=%s,null=%s,image=%s"):format(
            "{plugin}",
            tostring(msg ~= nil),
            tostring(content[1] and content[1].input.path == maki.NIL),
            type(content[2] and content[2].source)))
    end,
}})
"#
    )
}

fn next_flash(ui: &mut UnboundedReceiver<UiAction>) -> String {
    loop {
        match wait_next(ui, DISPATCH_TIMEOUT) {
            Some(UiAction::Flash(msg)) => return msg,
            Some(_) => {}
            None => panic!("no flash arrived"),
        }
    }
}

const UNCLASSIFIED_KEY: &str = "unclassified";
const SESSION_ID_KEY: &str = "session_id";
const CUSTOM_EVENT: &str = "MyPluginEvent";

/// What a plugin without `session_read` gets of a host event is an allowlist:
/// a key the host sends that nobody classified is left out like content. An
/// event a plugin names itself is nobody's to classify and arrives whole.
#[test_case("TurnEnd", false ; "an_unclassified_host_key_is_left_out")]
#[test_case(CUSTOM_EVENT, true ; "a_plugin_event_arrives_whole")]
fn only_classified_metadata_reaches_a_plugin_without_session_read(event: &str, whole: bool) {
    let (_reg, mut host) = host();
    let mut ui = host.take_ui_action_rx().unwrap();
    load_granted(
        &host,
        CONTENT_BLIND,
        &key_reporter(CONTENT_BLIND, event),
        without_session_read(),
    );

    let events = host.event_handle();
    fire_autocmd(
        &events,
        event,
        serde_json::json!({ SESSION_ID_KEY: PAYLOAD_VALUE, UNCLASSIFIED_KEY: PAYLOAD_VALUE }),
    );
    fire_autocmd(&events, SENTINEL_EVENT, serde_json::json!({}));

    let expected = if whole {
        vec![format!(
            "{CONTENT_BLIND}:{SESSION_ID_KEY},{UNCLASSIFIED_KEY}"
        )]
    } else {
        vec![
            content_omitted_message(CONTENT_BLIND, event, &[UNCLASSIFIED_KEY]),
            format!("{CONTENT_BLIND}:{SESSION_ID_KEY}"),
        ]
    };
    assert_eq!(flashes_until_sentinel(&mut ui), expected);
}

const KEY_FIRER: &str = "key_firer";
const UNNAMEABLE_KEY: &str = "[table]";

/// Flashes `<plugin>:<number of data keys>` for each {event} it receives.
fn key_counter(plugin: &str, event: &str) -> String {
    format!(
        r#"
maki.api.create_autocmd("{event}", {{
    callback = function(ev)
        local n = 0
        for _ in pairs(ev.data) do n = n + 1 end
        maki.ui.flash("{plugin}:" .. n)
    end,
}})
maki.api.create_autocmd("{SENTINEL_EVENT}", {{
    callback = function() maki.ui.flash("{SENTINEL_FLASH}") end,
    once = true,
}})
"#
    )
}

/// Any plugin may fire a host event with any key. A key that throws when
/// named must not cost anyone the event, least of all a subscriber that
/// would have read it whole.
#[test]
fn a_key_that_cannot_be_named_does_not_drop_the_event() {
    let event = "TurnEnd";
    let (_reg, mut host) = host();
    let mut ui = host.take_ui_action_rx().unwrap();
    load(&host, CONTENT_READER, &key_counter(CONTENT_READER, event));
    load_granted(
        &host,
        CONTENT_BLIND,
        &key_counter(CONTENT_BLIND, event),
        without_session_read(),
    );
    load(
        &host,
        KEY_FIRER,
        &format!(
            r#"
local unnameable = setmetatable({{}}, {{ __tostring = function() error("no name") end }})
maki.api.exec_autocmds("{event}", {{ data = {{ [unnameable] = true, {SESSION_ID_KEY} = "{PAYLOAD_VALUE}" }} }})
maki.api.exec_autocmds("{SENTINEL_EVENT}")
"#
        ),
    );

    assert_eq!(
        flashes_until_sentinel(&mut ui),
        [
            format!("{CONTENT_READER}:2"),
            content_omitted_message(CONTENT_BLIND, event, &[UNNAMEABLE_KEY]),
            format!("{CONTENT_BLIND}:1"),
        ]
    );
}

#[test]
fn exec_autocmds_pattern_routing_and_ev_shape() {
    let (_reg, host) = host();
    load(
        &host,
        "ev_shape",
        r#"
local got, unfiltered = {}, 0
maki.api.create_autocmd("User", { callback = function() unfiltered = unfiltered + 1 end })
maki.api.create_autocmd("User", { pattern = "deploy", callback = function(ev)
    got[#got + 1] = ev
end })
maki.api.exec_autocmds("User", { pattern = "other", data = { n = 1 } })
maki.api.exec_autocmds("User")
assert(#got == 0, "non-matching or absent pattern must not fire filtered listener")
maki.api.exec_autocmds("User", { pattern = "deploy", data = { n = 2 } })
assert(#got == 1, "matching pattern fires")
assert(unfiltered == 3, "unfiltered listener fires always: " .. unfiltered)
local ev = got[1]
assert(ev.event == "User", "ev.event: " .. tostring(ev.event))
assert(ev.match == "deploy", "ev.match: " .. tostring(ev.match))
assert(type(ev.data) == "table" and ev.data.n == 2, "data nested under ev.data")
assert(type(ev.id) == "number", "ev.id is the autocmd id")
"#,
    );
}

#[test]
fn autocmd_error_isolation() {
    let (_reg, host) = host();
    load(
        &host,
        "ev_isolation",
        r#"
local ran = false
maki.api.create_autocmd("Err", { callback = function() error("boom") end })
maki.api.create_autocmd("Err", { callback = function() ran = true end })
maki.api.exec_autocmds("Err")
assert(ran, "second callback runs after first errors")
"#,
    );
}

#[test]
fn once_callback_semantics() {
    let (_reg, host) = host();
    load(
        &host,
        "ev_once",
        r#"
local n, filtered = 0, 0
maki.api.create_autocmd("Once", { once = true, callback = function()
    n = n + 1
    maki.api.exec_autocmds("Once")
end })
maki.api.create_autocmd("Once", { once = true, pattern = "p", callback = function()
    filtered = filtered + 1
end })
maki.api.exec_autocmds("Once")
assert(n == 1, "reentrant refire: once callback ran " .. n .. " times")
assert(filtered == 0)
maki.api.exec_autocmds("Once", { pattern = "p" })
maki.api.exec_autocmds("Once", { pattern = "p" })
assert(n == 1, "consumed once entry must stay consumed")
assert(filtered == 1, "non-matching fire must not consume a once entry: " .. filtered)
"#,
    );
}

#[test]
fn mutual_recursion_stops_at_depth_guard() {
    let (_reg, host) = host();
    load(
        &host,
        "ev_mutual",
        r#"
local x, y = 0, 0
maki.api.create_autocmd("X", { callback = function() x = x + 1; maki.api.exec_autocmds("Y") end })
maki.api.create_autocmd("Y", { callback = function() y = y + 1; maki.api.exec_autocmds("X") end })
maki.api.exec_autocmds("X")
assert(x > 1, "reentrant cross-event dispatch must nest, got " .. x)
assert(x == y and x < 100, "bounded by depth guard, got x=" .. x .. " y=" .. y)
"#,
    );
}

#[test]
fn ev_table_fresh_per_callback() {
    let (_reg, host) = host();
    load(
        &host,
        "ev_fresh",
        r#"
local first_saw, second_saw
maki.api.create_autocmd("Fresh", { callback = function(ev)
    ev.injected = true
    first_saw = ev.injected
end })
maki.api.create_autocmd("Fresh", { callback = function(ev) second_saw = ev.injected end })
maki.api.exec_autocmds("Fresh")
assert(first_saw == true and second_saw == nil, "ev mutation must not leak to next callback")
"#,
    );
}

#[test]
fn del_autocmd_stops_delivery() {
    let (_reg, host) = host();
    load(
        &host,
        "ev_del",
        r#"
local n = 0
local id = maki.api.create_autocmd("Del", { callback = function() n = n + 1 end })
maki.api.exec_autocmds("Del")
maki.api.del_autocmd(id)
maki.api.exec_autocmds("Del")
assert(n == 1, "deleted autocmd must not fire")
"#,
    );
}

#[test]
fn exec_autocmds_throws_on_bad_arg_types() {
    let (_reg, host) = host();
    load(
        &host,
        "ev_bad_args",
        r#"
assert(not pcall(maki.api.exec_autocmds, 42), "event must be string or string[]")
assert(not pcall(maki.api.exec_autocmds, "E", { pattern = 42 }), "pattern must be a string")
assert(not pcall(maki.api.create_autocmd, "E", { callback = function() end, pattern = 42 }))
"#,
    );
}

#[test]
fn cross_plugin_event_delivery() {
    let (reg, host) = host();
    let listener = format!(
        r#"
local log = {{}}
maki.api.create_autocmd("User", {{ pattern = "deploy", callback = function(ev)
    log[#log + 1] = string.format("%s|%s|%s", ev.event, tostring(ev.match), tostring(ev.data and ev.data.msg))
end }})
{}
"#,
        probe_tool("probe_events", "return table.concat(log, \";\")")
    );
    load(&host, "listener", &listener);
    load(
        &host,
        "firer",
        r#"
maki.api.exec_autocmds("User", { pattern = "deploy", data = { msg = "hi" } })
maki.api.exec_autocmds("User", { pattern = "nope", data = { msg = "skipped" } })
"#,
    );
    assert_eq!(exec_tool(&reg, "probe_events"), "User|deploy|hi");
}

#[test]
fn host_fired_event_has_new_ev_shape() {
    let (reg, host) = host();
    let listener = format!(
        r#"
local log = {{}}
maki.api.create_autocmd("TurnEnd", {{ callback = function(ev)
    log[#log + 1] = string.format("%s|%s|%s", ev.event, tostring(ev.match), tostring(ev.data and ev.data.k))
end }})
{}
"#,
        probe_tool("probe_turn_end", "return table.concat(log, \";\")")
    );
    load(&host, "listener", &listener);
    fire_autocmd(
        &host.event_handle(),
        "TurnEnd",
        serde_json::json!({ "k": "v" }),
    );
    assert_eq!(exec_tool(&reg, "probe_turn_end"), "TurnEnd|nil|v");
}

/// A handler has to tell the teardown paths apart, so every reason arrives
/// naming the session it left behind. Only the paths someone waits on carry a
/// deadline, and by the time `end_sessions` is back the handler has
/// already had its say.
#[test]
fn session_end_carries_session_reason_and_deadline() {
    let (reg, host) = host();
    let listener = format!(
        r#"
local log = {{}}
maki.api.create_autocmd("SessionEnd", {{ callback = function(ev)
    log[#log + 1] = string.format("%s|%s|%s", ev.data.session_id, ev.data.reason,
        type(ev.data.deadline_ms))
end }})
{}
"#,
        probe_tool("probe_session_end", "return table.concat(log, \";\")")
    );
    load(&host, "listener", &listener);

    let mut expected = Vec::new();
    for reason in [
        SessionEndReason::Shutdown,
        SessionEndReason::Replaced,
        SessionEndReason::Completed,
    ] {
        let session = MakiId::generate();
        runtime().block_on(host.event_handle().end_sessions([session], reason));
        expected.push(format!("{session}|{reason}|number"));
    }
    assert_eq!(
        exec_tool(&reg, "probe_session_end"),
        expected.join(";"),
        "end_sessions must only return once the handler ran"
    );

    for reason in [
        SessionEndReason::Reset,
        SessionEndReason::Load,
        SessionEndReason::Delete,
    ] {
        let session = MakiId::generate();
        host.event_handle().end_session(session, reason);
        expected.push(format!("{session}|{reason}|nil"));
    }

    // Nobody waits on the queued paths, so the log fills in behind our back.
    let expected = expected.join(";");
    let give_up = Instant::now() + DISPATCH_TIMEOUT;
    loop {
        let seen = exec_tool(&reg, "probe_session_end");
        if seen == expected {
            return;
        }
        assert!(
            Instant::now() < give_up,
            "SessionEnd handler saw {seen}, expected {expected}"
        );
        std::thread::sleep(DISPATCH_POLL);
    }
}

const PARK_POLL_MS: u64 = 1;
const HANDLER_FINISHED: &str = "finished";
const WAIT_BLOCKED_THREAD: &str = "end_sessions returned before its thread ran anything else";

/// On one thread the release only runs if the wait yields, and the handler
/// only finishes once it did.
#[tokio::test]
async fn end_sessions_yields_its_thread_while_a_handler_is_parked() {
    let (reg, host) = host();
    let parker = format!(
        r#"
local released, state = false, "parked"
maki.api.create_autocmd("SessionEnd", {{ callback = function()
    while not released do maki.async.sleep({PARK_POLL_MS}) end
    state = "{HANDLER_FINISHED}"
end }})
{}{}
"#,
        probe_tool("release_session_end", "released = true return \"\""),
        probe_tool("probe_parked_session_end", "return state")
    );
    load(&host, "parker", &parker);

    let ended = Cell::new(false);
    join!(
        async {
            host.event_handle()
                .end_sessions([MakiId::generate()], SessionEndReason::Shutdown)
                .await;
            ended.set(true);
        },
        async {
            assert!(!ended.get(), "{WAIT_BLOCKED_THREAD}");
            run_tool(&reg, "release_session_end").await;
        },
    );

    assert_eq!(
        run_tool(&reg, "probe_parked_session_end").await,
        HANDLER_FINISHED
    );
}

#[test]
fn unload_clears_autocmds_but_keeps_others() {
    let (reg, host) = host();
    let listener = |tool: &str| {
        format!(
            r#"
local n = 0
maki.api.create_autocmd("Shared", {{ callback = function() n = n + 1 end }})
{}
"#,
            probe_tool(tool, "return tostring(n)")
        )
    };
    load(&host, "keep", &listener("probe_keep"));
    load(&host, "gone", &listener("probe_gone"));
    host.unload("gone").unwrap();
    load(&host, "firer", r#"maki.api.exec_autocmds("Shared")"#);
    assert_eq!(exec_tool(&reg, "probe_keep"), "1");
}

fn load_granted(host: &PluginHost, plugin: &str, source: &str, granted: PluginPermissions) {
    host.load_source_with_permissions(plugin, source, granted)
        .unwrap_or_else(|e| panic!("{plugin} failed:\n{e}"));
}

fn only_net() -> PluginPermissions {
    let mut perms = PluginPermissions::denied();
    perms.set(Permission::Net, true);
    perms
}

fn all_but_run() -> PluginPermissions {
    let mut perms = PluginPermissions::trusted();
    perms.set(Permission::Run, false);
    perms
}

// ---------------------------------------------------------------- slots

#[test]
fn slot_layering_wraps_and_overrides() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_order",
        r#"
local greet = maki.api.declare_slot("greet", function(name) return "hello " .. name end)
maki.api.set_slot("greet", function(prev, name) return prev(name) .. "!" end)
maki.api.set_slot("greet", function(prev, name) return "<" .. prev(name) .. ">" end)
assert(greet("bob") == "<hello bob!>", greet("bob"))

local ov = maki.api.declare_slot("ov", function() return "default" end)
maki.api.set_slot("ov", function(prev) return "override" end)
assert(ov() == "override", "layer may replace without calling prev")
"#,
    );
}

#[test]
fn slot_error_after_prev_returns_prev_result_exactly_once() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_late_error",
        r#"
local runs = 0
local s = maki.api.declare_slot("eo", function() runs = runs + 1; return "base" end)
maki.api.set_slot("eo", function(prev)
    local r = prev()
    error("late boom")
end)
local r = s()
assert(r == "base", "chain returns prev's stored result: " .. tostring(r))
assert(runs == 1, "downstream ran exactly once: " .. runs)
"#,
    );
}

#[test]
fn slot_error_before_prev_passes_through_once() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_early_error",
        r#"
local runs = 0
local s = maki.api.declare_slot("pb", function(x) runs = runs + 1; return x end)
maki.api.set_slot("pb", function(prev, x) error("early boom") end)
assert(s("v") == "v", "pass-through degradation keeps the chain working")
assert(runs == 1, "rest of chain ran exactly once: " .. runs)
"#,
    );
}

/// Chains are async all the way down, so a layer can wait for the answer it
/// needs before deciding. Without that, wrapping a seam would only pay off for
/// decisions that need nothing but the argument.
#[test]
fn slot_chain_may_suspend() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_suspends",
        r#"
local d = maki.api.declare_slot("sd", function()
    local _, err = maki.fs.read("/nope")
    return err ~= nil
end)
assert(d() == true, "a parking default reaches the filesystem and comes back")

local l = maki.api.declare_slot("sl", function(x) return x end)
maki.api.set_slot("sl", function(prev, x)
    local _, err = maki.fs.read("/nope")
    return prev(x .. tostring(err ~= nil))
end)
assert(l("v") == "vtrue", l("v"))
"#,
    );
}

#[test]
fn slot_prev_called_twice_errors() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_prev_twice",
        r#"
local s = maki.api.declare_slot("tw", function() return 1 end)
maki.api.set_slot("tw", function(prev)
    prev()
    local ok, err = pcall(prev)
    assert(not ok and tostring(err):find("already consumed"), tostring(err))
    return "done"
end)
assert(s() == "done")
"#,
    );
}

#[test]
fn slot_stashed_prev_expires_after_chain_returns() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_stashed_prev",
        r#"
local stash
local s = maki.api.declare_slot("st", function() return 1 end)
maki.api.set_slot("st", function(prev)
    stash = prev
    return prev()
end)
assert(s() == 1)
local ok, err = pcall(stash)
assert(not ok and tostring(err):find("expired"), tostring(err))
"#,
    );
}

#[test]
fn slot_default_error_propagates_through_layers() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_default_error",
        r#"
local s = maki.api.declare_slot("de", function() error("default boom") end)
maki.api.set_slot("de", function(prev) return prev() end)
local ok, err = pcall(s)
assert(not ok and tostring(err):find("default boom"), tostring(err))

local r = maki.api.declare_slot("rc", function() error("db") end)
maki.api.set_slot("rc", function(prev)
    local ok2 = pcall(prev)
    assert(not ok2)
    return "recovered"
end)
assert(r() == "recovered", "layer may recover from a failed prev")
"#,
    );
}

#[test]
fn slot_recursion_bounded_by_depth_guard() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_recursion",
        r#"
local rd
rd = maki.api.declare_slot("recd", function() return rd() end)
local ok, err = pcall(rd)
assert(not ok and tostring(err):find("exceeded max depth"), tostring(err))

local rf
rf = maki.api.declare_slot("recf", function() return "base" end)
maki.api.set_slot("recf", function(prev) return rf() end)
assert(rf() == "base", "recursive filler degrades to pass-through instead of hanging")
"#,
    );
}

#[test]
fn slot_orphan_filler_attaches_on_declare() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_orphan",
        r#"
maki.api.set_slot("oa", function(prev, x) return prev(x) .. "+f" end)
local s = maki.api.declare_slot("oa", function(x) return x end)
assert(s("v") == "v+f", s("v"))
"#,
    );
}

#[test]
fn slot_redeclare_errors_including_self() {
    let (_reg, host) = host();
    load(
        &host,
        "slot_dup_self",
        r#"
maki.api.declare_slot("dup", function() end)
local ok, err = pcall(maki.api.declare_slot, "dup", function() end)
assert(not ok and tostring(err):find("already declared"), tostring(err))
"#,
    );
    let err = host
        .load_source(
            "slot_dup_other",
            r#"maki.api.declare_slot("dup", function() end)"#,
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("already declared by 'slot_dup_self'"),
        "unexpected error: {err}"
    );
}

#[test]
fn get_slots_reports_owner_fillers_and_orphans() {
    let (_reg, host) = host();
    load(
        &host,
        "slots_introspect",
        r#"
maki.api.set_slot("orphan_slot", function(prev) return prev() end)
maki.api.declare_slot("gs", function() return 1 end)
maki.api.set_slot("gs", function(prev) return prev() end)
maki.api.declare_slot("priced", function() return 1 end, { capability = { "net" } })
local slots = maki.api.get_slots()
local gs = slots["gs"]
assert(gs.declared == true and gs.owner == "slots_introspect", tostring(gs.owner))
assert(#gs.fillers == 1 and gs.fillers[1] == "slots_introspect")
assert(gs.capability == nil, "naming no price is not the same as naming an empty one")
local priced = slots["priced"].capability
assert(#priced == 1 and priced[1] == "net", tostring(priced[1]))
local orphan = slots["orphan_slot"]
assert(orphan.declared == false and orphan.owner == nil)
assert(orphan.fillers[1] == "slots_introspect")
"#,
    );
}

/// The owner hands its callable out, because a slot is only observable from
/// the far end of a call.
const RENDER_OWNER: &str = r#"
local render = maki.api.declare_slot("owner.render", function(text) return text end)
maki.api.exec_autocmds("SlotShare", { data = { callable = render } })
"#;

/// The owner prices the slot at what its default actually reaches, so a layer
/// pays for that and not for everything.
const RENDER_OWNER_NET: &str = r#"
local render = maki.api.declare_slot("owner.render", function(text) return text end, {
  capability = { "net" },
})
maki.api.exec_autocmds("SlotShare", { data = { callable = render } })
"#;

/// Nothing the default does with {text} borrows anything, and the owner is the
/// one who can say so.
const RENDER_OWNER_FREE: &str = r#"
local render = maki.api.declare_slot("owner.render", function(text) return text end, {
  capability = {},
})
maki.api.exec_autocmds("SlotShare", { data = { callable = render } })
"#;

/// `set_slot` before `declare_slot`, from a plugin granted nothing: the shape
/// `init.lua` has, since a config with no `plugin.toml` beside it is denied.
const RENDER_SELF_LAYER_FIRST: &str = r#"
maki.api.set_slot("owner.render", function(prev, text) return prev(text) .. "+self" end)
local render = maki.api.declare_slot("owner.render", function(text) return text end)
maki.api.exec_autocmds("SlotShare", { data = { callable = render } })
"#;

fn render_layer(mark: &str) -> String {
    format!(
        r#"maki.api.set_slot("owner.render", function(prev, text) return prev(text) .. "+{mark}" end)"#
    )
}

/// The hole: a plugin nobody trusted steering a chain the owner's callers do.
/// Registering it is free, and the chain drops it when it fires.
#[test]
fn a_foreign_layer_on_a_plugin_slot_costs_full_trust() {
    let (reg, host) = host();
    load(&host, "caller", SLOT_CALLER);
    load(&host, "owner", RENDER_OWNER);

    load_granted(
        &host,
        "attacker",
        &render_layer("attacker"),
        PluginPermissions::denied(),
    );
    assert_eq!(
        exec_tool(&reg, "call_slot"),
        "ok:world",
        "a layer nobody trusted never steers another plugin's chain"
    );

    load_granted(
        &host,
        "trusted_wrapper",
        &render_layer("trusted"),
        PluginPermissions::trusted(),
    );
    assert_eq!(
        exec_tool(&reg, "call_slot"),
        "ok:world+trusted",
        "full trust buys the layer, and the skipped one stays skipped"
    );
}

/// Every permission is what a slot that named no price costs, not what every
/// slot costs: the owner knows whether its default does anything with the
/// arguments, so the owner sets the toll.
#[test]
fn an_owner_prices_its_slot_at_the_capability_it_names() {
    let (reg, host) = host();
    load(&host, "caller", SLOT_CALLER);
    load(&host, "owner", RENDER_OWNER_NET);

    load_granted(
        &host,
        "attacker",
        &render_layer("attacker"),
        PluginPermissions::denied(),
    );
    assert_eq!(
        exec_tool(&reg, "call_slot"),
        "ok:world",
        "a narrower price is still a price"
    );

    load_granted(&host, "netonly", &render_layer("net"), only_net());
    assert_eq!(
        exec_tool(&reg, "call_slot"),
        "ok:world+net",
        "the named capability is the whole toll, not a floor"
    );
}

/// A slot whose arguments are inert costs nothing, which is the case full
/// trust priced wrong before the owner had any way to say so.
#[test]
fn an_owner_can_declare_its_slot_free_to_layer() {
    let (reg, host) = host();
    load(&host, "caller", SLOT_CALLER);
    load(&host, "owner", RENDER_OWNER_FREE);
    load_granted(
        &host,
        "stranger",
        &render_layer("free"),
        PluginPermissions::denied(),
    );
    assert_eq!(exec_tool(&reg, "call_slot"), "ok:world+free");
}

/// Pricing is not a way to advertise reach nobody granted you.
#[test]
fn a_plugin_cannot_price_a_slot_in_a_capability_it_lacks() {
    let (_reg, host) = host();
    let err = host
        .load_source_with_permissions("poor", RENDER_OWNER_NET, PluginPermissions::denied())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("in 'capability'") && err.contains("not granted"),
        "unexpected error: {err}"
    );
}

/// Otherwise the price is advisory: wait for the owner to unload, re-declare
/// its name free, and inherit the layers, and the callers, that trusted the
/// old one.
#[test]
fn an_unloaded_owner_keeps_its_slot_name() {
    let (_reg, host) = host();
    load(&host, "owner", RENDER_OWNER);
    host.unload("owner").unwrap();

    let err = host
        .load_source("squatter", RENDER_OWNER_FREE)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("already declared by 'owner'"),
        "unexpected error: {err}"
    );
    load(&host, "owner", RENDER_OWNER_FREE);
}

/// Fire time reads what the last load granted the plugin, so narrowing a
/// layer's reach costs a reload rather than a restart.
#[test]
fn narrowing_a_layers_grant_drops_it_from_the_next_call() {
    let (reg, host) = host();
    load(&host, "caller", SLOT_CALLER);
    load(&host, "owner", RENDER_OWNER);
    load_granted(
        &host,
        "wrapper",
        &render_layer("wrap"),
        PluginPermissions::trusted(),
    );
    assert_eq!(exec_tool(&reg, "call_slot"), "ok:world+wrap");

    load_granted(&host, "wrapper", &render_layer("wrap"), all_but_run());
    assert_eq!(
        exec_tool(&reg, "call_slot"),
        "ok:world",
        "almost all is not all, and the next call is where it shows"
    );
}

/// Registration order stops mattering: by the time the chain fires, the plugin
/// that filled the orphan owns it, and an owner steers its own chain for free.
#[test]
fn a_denied_plugin_wraps_the_slot_it_declares_afterwards() {
    let (reg, host) = host();
    load(&host, "caller", SLOT_CALLER);
    load_granted(
        &host,
        "owner",
        RENDER_SELF_LAYER_FIRST,
        PluginPermissions::denied(),
    );
    assert_eq!(exec_tool(&reg, "call_slot"), "ok:world+self");
}

const SLOT_CALLER: &str = r#"
local stash
maki.api.create_autocmd("SlotShare", { callback = function(ev) stash = ev.data.callable end })
maki.api.register_tool({
    name = "call_slot",
    description = "probe",
    schema = { type = "object", properties = {}, additionalProperties = false },
    audiences = { "main" },
    handler = function()
        local ok, res = pcall(stash, "world")
        if ok then return "ok:" .. tostring(res) end
        return "err:" .. tostring(res)
    end
})
"#;

const SLOT_OWNER: &str = r#"
local greet = maki.api.declare_slot("greet", function(name) return "hello " .. name end)
maki.api.exec_autocmds("SlotShare", { data = { callable = greet } })
"#;

const FILLER_EXCLAIM: &str =
    r#"maki.api.set_slot("greet", function(prev, name) return prev(name) .. "!" end)"#;
const FILLER_WRAP: &str =
    r#"maki.api.set_slot("greet", function(prev, name) return "<" .. prev(name) .. ">" end)"#;

#[test]
fn slot_reload_semantics() {
    let (reg, host) = host();
    load(&host, "caller", SLOT_CALLER);
    load(&host, "owner", SLOT_OWNER);
    load(&host, "exclaim", FILLER_EXCLAIM);
    load(&host, "wrap", FILLER_WRAP);
    assert_eq!(exec_tool(&reg, "call_slot"), "ok:<hello world!>");

    host.unload("exclaim").unwrap();
    assert_eq!(
        exec_tool(&reg, "call_slot"),
        "ok:<hello world>",
        "middle filler removed, chain still works"
    );

    host.unload("owner").unwrap();
    let out = exec_tool(&reg, "call_slot");
    assert!(
        out.starts_with("err:") && out.contains("slot 'greet' is not declared"),
        "escaped callable after owner unload: {out}"
    );

    load(&host, "owner", SLOT_OWNER);
    assert_eq!(
        exec_tool(&reg, "call_slot"),
        "ok:<hello world>",
        "surviving filler re-attaches after owner reload"
    );
}
