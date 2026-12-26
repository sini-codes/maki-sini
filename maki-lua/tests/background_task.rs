//! Calls that move themselves with `ctx:background()`: the real task plugin
//! asked to run in the background, and the `agent` gate on the move.
//! Model selection inherits the test provider; the session APIs stay real.

mod common;

use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::thread;

use common::{
    Chat, Parked, WAIT, call_ctx, done_text, exec, next_task_event, poll_until, request_move,
};
use maki_agent::tools::ToolRegistry;
use maki_agent::{
    AgentEvent, CancelToken, Cutter, EndReason, Envelope, SessionMailbox, ToolDoneEvent,
};
use maki_lua::test_support::{BundledLoad, load_source_as_bundled, wait_next};
use maki_lua::{Interaction, MoveOutcome, Permission, PluginHost, PluginPermissions, UiAction};
use maki_providers::provider::{BoxFuture, Provider};
use maki_providers::{
    AgentError, ContentBlock, Message, Model, ModelInfo, ProviderEvent, RequestOptions, Role,
    StopReason, StreamResponse, TokenUsage,
};
use maki_storage::id::{MakiId, SessionRef};
use serde_json::{Value, json};
use test_case::test_case;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

const TASK_PLUGIN: &str = "task";
const MOVER_PLUGIN: &str = "self_mover_test";
const TASK_TOOL: &str = "task";
const MOVER_TOOL: &str = "self_mover";
const DEADLINE_MOVER_TOOL: &str = "deadline_mover";
const CALL_ID: &str = "toolu_background_task";
const SECOND_CALL_ID: &str = "toolu_background_task_second";
const NAME: &str = "find the answer";
const PROMPT: &str = "Find the answer";
const RESULT: &str = "background answer";
const DEFAULT_BUDGET_SUFFIX: &str =
    "\n\n[Report limit: keep your final response under 8192 bytes.]";

fn with_agent(body: &str, id: &str) -> String {
    format!("{body}\n\n[agent: {id}]")
}

fn with_budget(prompt: &str) -> String {
    format!("{prompt}{DEFAULT_BUDGET_SUFFIX}")
}
const MOVED_RECEIPT: &str = "Subagent find the answer";
const MOVER_RECEIPT: &str = "mover moved";
const MOVER_FINAL: &str = "true: nil";
const DEFAULT_SLOTS: u64 = 8;
const MESSAGE_TOOL: &str = "task_message";
const INSPECT_TOOL: &str = "task_inspect";
const STOP_TOOL: &str = "task_stop";
const MESSAGE_CALL_ID: &str = "toolu_message";
const MESSAGE: &str = "the user added an IOC, check it too";
const QUEUED: &str = "Message queued for find the answer.";
const INTERRUPTED: &str = "Interrupted find the answer with the message.";
const NOT_RUNNING: &str = "no running background subagent with id";
const INTERRUPT_OPEN: &str = "<parent-interrupt>";
const INIT: &str = include_str!("../../plugins/task/init.lua");
const BATCH: &str = include_str!("../../plugins/batch/init.lua");
const BATCH_PLUGIN: &str = "batch";
const BATCH_TOOL: &str = "batch";
const SECOND_NAME: &str = "check the logs";
const LISTED_TASK: &str = "- task (task ";
const NAMED_SECTION: &str = "## task (task ";
const NESTED_STOPPED: &str = "Stopped. What it did so far arrives later as the result of task ";

// Mirrors of the runtime's wording.
const MOVED_AS_ASKED: &str = "Started in the background as asked";
const AGENT_DENIED: &str = "permission denied: 'agent' not granted";
const TIMED_OUT: &str = "timed out after";
const SUBAGENT_SELF_MOVE: &str =
    "background: a subagent's tool call only moves when the user moves it";
const SUBAGENT_TASK_ID: &str = "toolu_subagent";
const NESTED_CALL: &str = "background is ignored for a call inside batch or another tool; \
     call the tool directly to run it in the background";
const NO_LIVE_CHAT: &str = "no live chat";
const BACKGROUND_OFF: &str = "background tasks are turned off here (--background-timeout 0)";

const MOVER_SRC: &str = r#"
local parked
maki.api.register_tool({
  name = "self_mover",
  description = "moves itself to the background",
  schema = { type = "object", properties = {} },
  audiences = { "main" },
  handler = function(_, ctx)
    ctx:on_background(function()
      return "mover moved"
    end)
    local ok, err = ctx:background()
    return tostring(ok) .. ": " .. tostring(err)
  end,
})
maki.api.register_tool({
  name = "deadline_mover",
  description = "moves itself when its deadline passes",
  schema = { type = "object", properties = {} },
  audiences = { "main" },
  handler = function(_, ctx)
    ctx:on_background(function()
      return "mover moved"
    end)
    ctx:set_deadline(0, { expire = "background" })
    maki.async.await(1, function(resume) parked = resume end)
  end,
})
"#;

struct Host {
    reg: Arc<ToolRegistry>,
    host: PluginHost,
    ui: UnboundedReceiver<UiAction>,
}

impl Host {
    fn attached(reg: Arc<ToolRegistry>, mut host: PluginHost) -> Self {
        let ui = host.take_ui_action_rx().unwrap();
        Self { reg, host, ui }
    }

    /// The real task plugin with `background` exposed.
    fn task(reg: Arc<ToolRegistry>) -> Self {
        Self::task_with_slots(reg, DEFAULT_SLOTS)
    }

    fn task_with_slots(reg: Arc<ToolRegistry>, slots: u64) -> Self {
        Self::task_with_opts(reg, true, slots)
    }

    fn task_with_opts(reg: Arc<ToolRegistry>, allow_background: bool, slots: u64) -> Self {
        Self::task_on(reg, Interaction::Tty, allow_background, slots)
    }

    /// The task plugin under a headless driver (ACP, `-p`): no tabs.
    fn headless_task(reg: Arc<ToolRegistry>) -> Self {
        Self::task_on(reg, Interaction::None, true, DEFAULT_SLOTS)
    }

    fn task_on(
        reg: Arc<ToolRegistry>,
        interaction: Interaction,
        allow_background: bool,
        slots: u64,
    ) -> Self {
        let host = PluginHost::start(Arc::clone(&reg), interaction, true).unwrap();
        load_source_as_bundled(
            &host,
            TASK_PLUGIN,
            &task_source(),
            BundledLoad {
                opts: serde_json::Map::from_iter([
                    ("allow_background".into(), json!(allow_background)),
                    ("max_concurrent".into(), json!(slots)),
                ]),
                ..BundledLoad::default()
            },
        )
        .unwrap();
        Self::attached(reg, host)
    }

    fn mover(agent: bool) -> Self {
        let reg = Arc::new(ToolRegistry::new());
        let host = PluginHost::new(Arc::clone(&reg)).unwrap();
        let mut permissions = PluginPermissions::trusted();
        permissions.set(Permission::Agent, agent);
        host.load_source_with_permissions(MOVER_PLUGIN, MOVER_SRC, permissions)
            .unwrap();
        Self::attached(reg, host)
    }

    /// The final reply of the moved call, as its task tab gets it.
    fn task_done(&mut self) -> ToolDoneEvent {
        self.task_dones(&[CALL_ID]).remove(0)
    }

    /// The final replies of {ids}, in that order, whichever ends first.
    fn task_dones(&mut self, ids: &[&str]) -> Vec<ToolDoneEvent> {
        let mut found: Vec<Option<ToolDoneEvent>> = ids.iter().map(|_| None).collect();
        while found.iter().any(Option::is_none) {
            let envelope = next_task_event(&mut self.ui);
            if let (AgentEvent::ToolDone(done), None) = (envelope.event, envelope.subagent)
                && let Some(slot) = ids.iter().position(|id| *id == done.id)
            {
                found[slot] = Some(*done);
            }
        }
        found.into_iter().flatten().collect()
    }
}

fn task_source() -> String {
    format!(
        r#"
maki.agent.resolve_model = function() return {{}} end
{INIT}
"#
    )
}

fn task_input() -> Value {
    json!({ "description": NAME, "prompt": PROMPT, "background": true })
}

/// Sends {MESSAGE} to task {id} as a model call of chat {chat}.
fn message(host: &Host, chat: MakiId, id: &str, interrupt: bool) -> (String, bool) {
    let (_run, run_token) = CancelToken::new();
    let (ctx, _events) = call_ctx(&host.reg, chat, &run_token, MESSAGE_CALL_ID);
    done_text(&exec(
        &host.reg,
        MESSAGE_TOOL,
        json!({ "id": id, "message": MESSAGE, "interrupt": interrupt }),
        &ctx,
    ))
}

fn assert_refused(host: &Host, chat: MakiId, id: &str) {
    let (output, failed) = message(host, chat, id, false);
    assert!(failed && output.starts_with(NOT_RUNNING), "{output}");
}

/// The provider stays parked until released, so the receipt coming back at
/// all means the call did not wait for its subagent.
#[test]
fn a_background_task_returns_a_receipt_and_its_reply_arrives_as_the_notice() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    let result = exec(&host.reg, TASK_TOOL, task_input(), &ctx);

    assert!(result.backgrounded);
    let (receipt, failed) = done_text(&result);
    assert!(!failed, "{receipt}");
    assert!(receipt.starts_with(MOVED_RECEIPT), "{receipt}");
    assert!(receipt.contains(MOVED_AS_ASKED), "{receipt}");

    parked.wait_started();
    parked.release.send(()).unwrap();
    assert_eq!(done_text(&host.task_done()), (with_agent(RESULT, CALL_ID), false));
    let notices = chat.mailbox.drain();
    assert_eq!(notices.len(), 1);
    let notice = notices[0].first_text_content().unwrap();
    assert!(notice.contains(RESULT), "{notice}");
}

/// The move comes before the wait for a slot, so a full house does not hold
/// the model's turn. The second task keeps waiting in the background.
#[test]
fn a_background_task_waiting_for_a_slot_returns_its_receipt_at_once() {
    let mut host = Host::task_with_slots(Arc::new(ToolRegistry::new()), 1);
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut first, _first_events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    first.provider = Arc::clone(&parked.provider);
    let (mut second, _second_events) = call_ctx(&host.reg, chat.id, &run_token, SECOND_CALL_ID);
    second.provider = Arc::clone(&parked.provider);

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &first).backgrounded);
    parked.wait_started();

    let reg = Arc::clone(&host.reg);
    let (receipt_tx, receipt_rx) = sync_channel(1);
    let waiter = thread::spawn(move || {
        receipt_tx
            .send(exec(&reg, TASK_TOOL, task_input(), &second))
            .ok();
    });
    let result = receipt_rx
        .recv_timeout(WAIT)
        .expect("the receipt must not wait for a free slot");
    waiter.join().expect("waiter thread");

    assert!(result.backgrounded);
    let (receipt, failed) = done_text(&result);
    assert!(!failed, "{receipt}");
    assert!(receipt.starts_with(MOVED_RECEIPT), "{receipt}");
    assert!(parked.started.try_recv().is_err(), "the slot is still held");

    parked.release.send(()).unwrap();
    parked.release.send(()).unwrap();
    for (done, id) in host.task_dones(&[CALL_ID, SECOND_CALL_ID]).iter().zip([CALL_ID, SECOND_CALL_ID]) {
        assert_eq!(done_text(done), (with_agent(RESULT, id), false));
    }
}

/// Moving itself makes the result wake the chat, the price of
/// `notify{ wake = true }`, so it takes the same `agent` grant.
#[test_case(true ; "with_agent_it_moves")]
#[test_case(false ; "without_agent_it_stays")]
fn ctx_background_needs_the_agent_permission(agent: bool) {
    let mut host = Host::mover(agent);
    let chat = Chat::live();
    let (_run, run_token) = CancelToken::new();
    let (ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);

    let result = exec(&host.reg, MOVER_TOOL, json!({}), &ctx);

    assert_eq!(result.backgrounded, agent);
    let (reply, failed) = done_text(&result);
    assert!(!failed, "{reply}");
    if agent {
        assert!(reply.starts_with(MOVER_RECEIPT), "{reply}");
        assert_eq!(
            done_text(&host.task_done()),
            (MOVER_FINAL.to_owned(), false)
        );
    } else {
        assert!(reply.contains(AGENT_DENIED), "{reply}");
        assert!(chat.mailbox.drain().is_empty());
    }
}

/// A deadline that expires to the background is a self-move all the same.
#[test_case(true ; "with_agent_it_moves")]
#[test_case(false ; "without_agent_it_times_out")]
fn a_background_deadline_needs_the_agent_permission(agent: bool) {
    let host = Host::mover(agent);
    let chat = Chat::live();
    let (_run, run_token) = CancelToken::new();
    let (ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);

    let result = exec(&host.reg, DEADLINE_MOVER_TOOL, json!({}), &ctx);

    assert_eq!(result.backgrounded, agent);
    let (reply, failed) = done_text(&result);
    if agent {
        assert!(reply.starts_with(MOVER_RECEIPT), "{reply}");
    } else {
        assert!(failed && reply.contains(TIMED_OUT), "{reply}");
        assert!(chat.mailbox.unsettled().is_empty());
    }
}

/// A subagent waits for its moved calls, so only the user moves one.
#[test]
fn ctx_background_refuses_a_subagents_call() {
    let host = Host::mover(true);
    let chat = Chat::live();
    let subagent = SessionMailbox::register(MakiId::generate());
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.task_id = Some(Arc::from(SUBAGENT_TASK_ID));
    ctx.mailbox = Some(subagent.clone());

    let result = exec(&host.reg, MOVER_TOOL, json!({}), &ctx);

    assert!(!result.backgrounded);
    assert_eq!(
        done_text(&result),
        (format!("nil: {SUBAGENT_SELF_MOVE}"), false)
    );
    assert!(subagent.unsettled().is_empty());
}

/// A call nested in batch shares the batch's scope but has no id of its own,
/// and the model has to learn to make it a direct call instead.
#[test]
fn ctx_background_refuses_a_call_nested_in_another_tool() {
    let host = Host::mover(true);
    let chat = Chat::live();
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.tool_use_id = None;

    let result = exec(&host.reg, MOVER_TOOL, json!({}), &ctx);

    assert!(!result.backgrounded);
    assert_eq!(done_text(&result), (format!("nil: {NESTED_CALL}"), false));
}

/// A session that is up without a seed runs with background work off, which
/// the model must not read as a missing chat.
#[test_case(false, NO_LIVE_CHAT ; "no_live_chat")]
#[test_case(true, BACKGROUND_OFF ; "background_off")]
fn ctx_background_without_a_seed_names_the_cause(session_up: bool, reason: &str) {
    let host = Host::mover(true);
    let chat = MakiId::generate();
    let _mailbox = session_up.then(|| SessionMailbox::register(chat));
    let (_run, run_token) = CancelToken::new();
    let (ctx, _events) = call_ctx(&host.reg, chat, &run_token, CALL_ID);

    let result = exec(&host.reg, MOVER_TOOL, json!({}), &ctx);

    assert!(!result.backgrounded);
    assert_eq!(done_text(&result), (format!("nil: {reason}"), false));
}

/// The receipt names the id `task_message` takes, and the subagent reads the
/// message as an interrupt from its parent once its current turn ends.
#[test]
fn a_message_reaches_a_running_background_task_at_its_next_turn() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    let (receipt, _) = done_text(&exec(&host.reg, TASK_TOOL, task_input(), &ctx));
    assert!(receipt.contains(CALL_ID), "{receipt}");
    parked.wait_started();
    assert_eq!(parked.user_turns.recv().unwrap(), [with_budget(PROMPT)]);

    assert_eq!(
        message(&host, chat.id, CALL_ID, false),
        (QUEUED.to_owned(), false)
    );
    parked.release.send(()).unwrap();
    parked.wait_started();
    let [interrupt] = &parked.user_turns.recv().unwrap()[..] else {
        panic!("the message should land alone");
    };
    assert!(
        interrupt.starts_with(INTERRUPT_OPEN) && interrupt.contains(MESSAGE),
        "{interrupt}"
    );
    parked.release.send(()).unwrap();
    assert_eq!(done_text(&host.task_done()), (with_agent(RESULT, CALL_ID), false));
    assert_refused(&host, chat.id, CALL_ID);
}

/// A task still waiting for a slot has opened its session but not prompted
/// it, so the message waits and the first request carries it just before the
/// prompt.
#[test]
fn a_message_to_a_task_waiting_for_a_slot_rides_with_its_first_prompt() {
    let mut host = Host::task_with_slots(Arc::new(ToolRegistry::new()), 1);
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut first, _first_events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    first.provider = Arc::clone(&parked.provider);
    let (mut second, _second_events) = call_ctx(&host.reg, chat.id, &run_token, SECOND_CALL_ID);
    second.provider = Arc::clone(&parked.provider);

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &first).backgrounded);
    parked.wait_started();
    assert!(exec(&host.reg, TASK_TOOL, task_input(), &second).backgrounded);

    assert_eq!(
        message(&host, chat.id, SECOND_CALL_ID, false),
        (QUEUED.to_owned(), false)
    );
    parked.release.send(()).unwrap();
    parked.wait_started();
    parked.release.send(()).unwrap();
    let turns: Vec<_> = parked.user_turns.try_iter().collect();
    assert_eq!(
        turns,
        [vec![with_budget(PROMPT)], vec![MESSAGE.to_owned(), with_budget(PROMPT)]]
    );
    host.task_dones(&[CALL_ID, SECOND_CALL_ID]);
}

/// An interrupt does not wait for the turn to end: the parked reply is cut,
/// and the same prompt goes on with the message.
#[test]
fn an_interrupt_cuts_a_background_tasks_turn_and_it_goes_on() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx).backgrounded);
    parked.wait_started();
    assert_eq!(parked.user_turns.recv().unwrap(), [with_budget(PROMPT)]);

    assert_eq!(
        message(&host, chat.id, CALL_ID, true),
        (INTERRUPTED.to_owned(), false)
    );
    parked.wait_started();
    let turn = parked.user_turns.recv().unwrap();
    let interrupt = turn.last().expect("the request closes on the interrupt");
    assert!(
        interrupt.starts_with(INTERRUPT_OPEN) && interrupt.contains(MESSAGE),
        "{interrupt}"
    );
    parked.release.send(()).unwrap();
    assert_eq!(done_text(&host.task_done()), (with_agent(RESULT, CALL_ID), false));
}

/// A user stop does not wait for the task to end, and the message must not
/// queue for a prompt that is already unwinding.
#[test]
fn a_message_is_refused_by_a_task_the_user_just_stopped() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx).backgrounded);
    parked.wait_started();

    host.host.event_handle().cancel_plugin_session(CALL_ID);
    assert_refused(&host, chat.id, CALL_ID);
    host.task_done();
}

/// Only the chat that started a task reaches it.
#[test]
fn a_message_is_refused_by_tasks_the_caller_cannot_reach() {
    let host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let other = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx).backgrounded);
    parked.wait_started();

    assert_refused(&host, other.id, CALL_ID);
    assert_refused(&host, chat.id, SECOND_CALL_ID);
    let mut agent = chat.seed.tool_context(CancelToken::none());
    agent.mailbox = Some(chat.mailbox.clone());
    exec(&host.reg, STOP_TOOL, json!({ "id": CALL_ID }), &agent);
    assert_refused(&host, chat.id, CALL_ID);
}

/// Ctrl+B still moves a blocking task with `allow_background` off, where
/// `task_message` is not offered.
#[test]
fn a_task_moved_without_allow_background_has_no_message_tool_and_still_reports() {
    let mut host = Host::task_with_opts(Arc::new(ToolRegistry::new()), false, DEFAULT_SLOTS);
    assert!(host.reg.get(MESSAGE_TOOL).is_none());
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    let reg = Arc::clone(&host.reg);
    let call = thread::spawn(move || {
        exec(
            &reg,
            TASK_TOOL,
            json!({ "description": NAME, "prompt": PROMPT }),
            &ctx,
        )
    });
    parked.wait_started();
    assert_eq!(
        request_move(&host.host.event_handle(), CALL_ID),
        MoveOutcome::Moved
    );
    let result = call.join().expect("task call");
    assert!(result.backgrounded);
    assert!(done_text(&result).0.starts_with(MOVED_RECEIPT));

    parked.release.send(()).unwrap();
    assert_eq!(done_text(&host.task_done()), (with_agent(RESULT, CALL_ID), false));
}

/// The model sent its background tasks out in one batch, and the batch moved
/// as one call. The receipt lists each subagent's id. The batch's id reaches
/// all of them, a subagent's own id reaches just that one, and stopping one
/// leaves the rest and the batch running. Each result, early or in the final
/// reply, names the id the receipt gave it.
#[test]
fn the_tasks_of_a_moved_batch_are_reached_by_the_batchs_id_or_their_own() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    load_source_as_bundled(&host.host, BATCH_PLUGIN, BATCH, BundledLoad::default()).unwrap();
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);
    let tasks = [NAME, SECOND_NAME].map(|name| {
        json!({
            "tool": TASK_TOOL,
            "parameters": { "description": name, "prompt": PROMPT, "background": true },
        })
    });

    let result = exec(&host.reg, BATCH_TOOL, json!({ "tool_calls": tasks }), &ctx);

    assert!(result.backgrounded);
    let (receipt, _) = done_text(&result);
    let ids: Vec<&str> = receipt
        .lines()
        .filter_map(|line| line.strip_prefix(LISTED_TASK)?.split_once(')'))
        .map(|(id, _)| id)
        .collect();
    let [first, second] = ids[..] else {
        panic!("the receipt lists both tasks:\n{receipt}");
    };
    for _ in &tasks {
        parked.wait_started();
    }

    let (sent, failed) = message(&host, chat.id, CALL_ID, false);
    assert!(
        !failed && sent.contains(NAME) && sent.contains(SECOND_NAME),
        "{sent}"
    );
    let mut agent = chat.seed.tool_context(CancelToken::none());
    agent.mailbox = Some(chat.mailbox.clone());
    assert_eq!(
        done_text(&exec(&host.reg, STOP_TOOL, json!({ "id": second }), &agent)),
        (format!("{NESTED_STOPPED}{second}."), false)
    );
    assert_refused(&host, chat.id, second);
    let notices = poll_until("the stopped subagent never reported", || {
        Some(chat.mailbox.claim_wake()).filter(|notices| !notices.is_empty())
    });
    let [notice] = &notices[..] else {
        panic!("one part notice: {notices:?}");
    };
    let notice = notice.first_text_content().unwrap();
    assert!(
        notice.contains(second) && !notice.contains(CALL_ID),
        "the part is named by the id the receipt gave it: {notice}"
    );
    assert_eq!(
        message(&host, chat.id, first, false),
        (QUEUED.to_owned(), false)
    );

    // Dropping the release sender lets every turn finish, however many the
    // queued messages add.
    drop(parked);
    let (last, _) = done_text(&host.task_done());
    assert!(
        last.contains(&format!("{NAMED_SECTION}{first})")),
        "the last subagent's section names its id: {last}"
    );
}

fn inspect(host: &Host, chat: MakiId, input: Value) -> (String, bool) {
    let (_run, run_token) = CancelToken::new();
    let (ctx, _events) = call_ctx(&host.reg, chat, &run_token, "toolu_inspect");
    done_text(&exec(&host.reg, INSPECT_TOOL, input, &ctx))
}

/// Scripted multi-turn provider that records every received request's messages
/// and system prompt, and pops responses from a queue.
struct ScriptedProvider {
    turns: Mutex<Vec<Vec<ContentBlock>>>,
    seen_messages: Mutex<Vec<Vec<Message>>>,
    seen_systems: Mutex<Vec<String>>,
}

impl ScriptedProvider {
    fn new(turns: Vec<Vec<ContentBlock>>) -> Arc<Self> {
        Arc::new(Self {
            turns: Mutex::new(turns),
            seen_messages: Mutex::new(Vec::new()),
            seen_systems: Mutex::new(Vec::new()),
        })
    }

    fn text(s: &str) -> Vec<ContentBlock> {
        vec![ContentBlock::Text { text: s.to_owned() }]
    }

    fn tool_call(id: &str, name: &str, input: Value) -> Vec<ContentBlock> {
        vec![ContentBlock::tool_use(id, name, input)]
    }
}

impl Provider for ScriptedProvider {
    fn stream_message<'a>(
        &'a self,
        _: &'a Model,
        messages: &'a [Message],
        system: &'a str,
        _: &'a Value,
        _: &'a UnboundedSender<ProviderEvent>,
        _: RequestOptions,
        _: Option<&'a SessionRef>,
    ) -> BoxFuture<'a, Result<StreamResponse, AgentError>> {
        self.seen_messages.lock().unwrap().push(messages.to_vec());
        self.seen_systems.lock().unwrap().push(system.to_owned());
        let content = self.turns.lock().unwrap().remove(0);
        let stop = if content
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolUse { .. }))
        {
            StopReason::ToolUse
        } else {
            StopReason::EndTurn
        };
        Box::pin(async move {
            Ok(StreamResponse {
                message: Message {
                    role: Role::Assistant,
                    content,
                    ..Default::default()
                },
                usage: TokenUsage::default(),
                stop_reason: Some(stop),
                input_transformations: Vec::new(),
            })
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>, AgentError>> {
        Box::pin(async { Ok(Vec::new()) })
    }
}

#[test]
fn task_inspect_lists_running_tasks_and_peeks_transcript() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    let (empty, failed) = inspect(&host, chat.id, json!({}));
    assert!(
        !failed && empty.contains("No running background tasks"),
        "{empty}"
    );

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx).backgrounded);
    parked.wait_started();

    let (list_out, list_err) = inspect(&host, chat.id, json!({}));
    assert!(!list_err, "{list_out}");
    assert!(list_out.contains(CALL_ID), "{list_out}");
    assert!(list_out.contains(NAME), "{list_out}");

    let (peek_out, peek_err) = inspect(&host, chat.id, json!({ "id": CALL_ID, "last": 4 }));
    assert!(!peek_err, "{peek_out}");
    assert!(peek_out.contains(PROMPT), "{peek_out}");

    parked.release.send(()).unwrap();
    assert_eq!(done_text(&host.task_done()), (with_agent(RESULT, CALL_ID), false));
}

#[test]
fn task_resume_continues_finished_subagent_history_and_rejects_overrides() {
    let host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let provider = ScriptedProvider::new(vec![
        ScriptedProvider::text("first turn answer"),
        ScriptedProvider::text("resumed turn answer"),
    ]);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx1, _ev1) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx1.provider = Arc::clone(&provider) as Arc<dyn Provider>;

    let first = exec(
        &host.reg,
        TASK_TOOL,
        json!({ "description": NAME, "prompt": "step 1" }),
        &ctx1,
    );
    assert_eq!(
        done_text(&first),
        (with_agent("first turn answer", CALL_ID), false)
    );

    // Verify non-interactive execution environment notice was injected in system prompt.
    {
        let systems = provider.seen_systems.lock().unwrap();
        assert!(
            systems[0].contains("outside any user-facing terminal or prompt"),
            "expected non-interactive prompt notice, got:\n{}",
            systems[0]
        );
    }

    // Rejects overriding model or thinking on resume.
    let (mut ctx_bad, _ev_bad) = call_ctx(&host.reg, chat.id, &run_token, "toolu_bad_resume");
    ctx_bad.provider = Arc::clone(&provider) as Arc<dyn Provider>;
    let bad = exec(
        &host.reg,
        TASK_TOOL,
        json!({ "description": "continue", "prompt": "step 2", "resume": CALL_ID, "thinking": "high" }),
        &ctx_bad,
    );
    let (bad_text, bad_err) = done_text(&bad);
    assert!(
        bad_err && bad_text.contains("A resumed task only accepts"),
        "{bad_text}"
    );

    // Resuming replays the prior conversation history into the second turn.
    let (mut ctx2, _ev2) = call_ctx(&host.reg, chat.id, &run_token, SECOND_CALL_ID);
    ctx2.provider = Arc::clone(&provider) as Arc<dyn Provider>;
    let second = exec(
        &host.reg,
        TASK_TOOL,
        json!({ "prompt": "step 2", "resume": CALL_ID }),
        &ctx2,
    );
    assert_eq!(
        done_text(&second),
        (with_agent("resumed turn answer", CALL_ID), false)
    );

    let requests = provider.seen_messages.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1].len() >= 3,
        "resumed turn must carry prior user + assistant + new user messages, got {}",
        requests[1].len()
    );
    assert_eq!(
        requests[1][0].first_text_content(),
        Some(with_budget("step 1").as_str())
    );
    assert_eq!(
        requests[1][1].first_text_content(),
        Some("first turn answer")
    );
    assert_eq!(
        requests[1][2].first_text_content(),
        Some(with_budget("step 2").as_str())
    );
}

#[test]
fn ask_parent_in_foreground_returns_immediately_without_blocking() {
    let host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let provider = ScriptedProvider::new(vec![
        ScriptedProvider::tool_call(
            "toolu_ask_fg",
            "ask_parent",
            json!({ "question": "A or B?" }),
        ),
        ScriptedProvider::text("finished with question"),
    ]);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _ev) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&provider) as Arc<dyn Provider>;

    let result = exec(
        &host.reg,
        TASK_TOOL,
        json!({ "description": NAME, "prompt": PROMPT }),
        &ctx,
    );
    assert_eq!(
        done_text(&result),
        (with_agent("finished with question", CALL_ID), false)
    );

    let requests = provider.seen_messages.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let tool_reply = requests[1]
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|b| match b {
            ContentBlock::ToolResult { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .expect("ask_parent tool result missing");
    assert!(
        tool_reply.contains("waiting synchronously") && tool_reply.contains("resume"),
        "{tool_reply}"
    );
}

#[test]
fn ask_parent_wakes_parent_shows_in_inspect_and_resumes_on_task_message() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let provider = ScriptedProvider::new(vec![
        ScriptedProvider::tool_call(
            "toolu_ask_bg",
            "ask_parent",
            json!({ "question": "Use postgres or sqlite?" }),
        ),
        ScriptedProvider::text("configured postgres"),
    ]);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _ev) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&provider) as Arc<dyn Provider>;

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx).backgrounded);

    // Wait for the wake notification from ask_parent to hit the parent mailbox.
    let notices = poll_until("ask_parent never woke the parent mailbox", || {
        Some(chat.mailbox.claim_wake()).filter(|n| !n.is_empty())
    });
    let ask_notice = notices[0].first_text_content().unwrap();
    assert!(
        ask_notice.contains(CALL_ID)
            && ask_notice.contains("Use postgres or sqlite?")
            && ask_notice.contains("task_message"),
        "{ask_notice}"
    );

    // task_inspect should report status waiting_for_parent + the pending question.
    let (list_out, list_err) = inspect(&host, chat.id, json!({}));
    assert!(!list_err, "{list_out}");
    assert!(
        list_out.contains("waiting_for_parent") && list_out.contains("Use postgres or sqlite?"),
        "{list_out}"
    );

    // Answering via task_message resolves ask_parent and unblocks the subagent.
    let (_run2, run_token2) = CancelToken::new();
    let (reply_ctx, _ev2) = call_ctx(&host.reg, chat.id, &run_token2, MESSAGE_CALL_ID);
    let (reply_out, reply_err) = done_text(&exec(
        &host.reg,
        MESSAGE_TOOL,
        json!({ "id": CALL_ID, "message": "Use postgres." }),
        &reply_ctx,
    ));
    assert!(!reply_err && reply_out.contains("Answered"), "{reply_out}");

    assert_eq!(
        done_text(&host.task_done()),
        (with_agent("configured postgres", CALL_ID), false)
    );

    let requests = provider.seen_messages.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let delivered = requests[1]
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|b| match b {
            ContentBlock::ToolResult { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .expect("ask_parent answer missing");
    assert_eq!(delivered, "Use postgres.");
}

#[test]
fn ask_parent_stopped_by_parent_unblocks_and_clears_pending_question() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let provider = ScriptedProvider::new(vec![
        ScriptedProvider::tool_call(
            "toolu_ask_stop",
            "ask_parent",
            json!({ "question": "Should I proceed?" }),
        ),
        ScriptedProvider::text("unreachable"),
    ]);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _ev) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&provider) as Arc<dyn Provider>;

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx).backgrounded);

    let _notices = poll_until("ask_parent never woke parent", || {
        Some(chat.mailbox.claim_wake()).filter(|n| !n.is_empty())
    });

    // Stopping the waiting task should unblock ask_parent cleanly.
    let mut agent = chat.seed.tool_context(CancelToken::none());
    agent.mailbox = Some(chat.mailbox.clone());
    let (stop_out, stop_err) = done_text(&exec(
        &host.reg,
        STOP_TOOL,
        json!({ "id": CALL_ID }),
        &agent,
    ));
    assert!(!stop_err, "{stop_out}");

    // Ensure task_done arrives and no ghost pending question remains in task_inspect.
    let _done = host.task_done();
    let (list_out, list_err) = inspect(&host, chat.id, json!({}));
    assert!(
        !list_err && list_out.contains("No running background tasks"),
        "{list_out}"
    );
}

#[test]
fn ask_parent_timeout_proceeds_and_late_task_message_reports_timed_out_steering() {
    let reg = Arc::new(ToolRegistry::new());
    let plugin_host = PluginHost::new(Arc::clone(&reg)).unwrap();
    load_source_as_bundled(
        &plugin_host,
        TASK_PLUGIN,
        &task_source(),
        BundledLoad {
            opts: serde_json::Map::from_iter([
                ("allow_background".into(), json!(true)),
                ("ask_timeout_ms".into(), json!(1000)),
            ]),
            ..BundledLoad::default()
        },
    )
    .unwrap();
    let mut host = Host::attached(reg, plugin_host);
    let chat = Chat::live();
    let parked = Parked::new("done after timeout");

    // First turn calls ask_parent; second turn parks so we can send a late task_message.
    struct AskThenPark {
        first_done: Mutex<bool>,
        parked: Arc<dyn Provider>,
    }
    impl Provider for AskThenPark {
        fn stream_message<'a>(
            &'a self,
            model: &'a Model,
            messages: &'a [Message],
            system: &'a str,
            tools: &'a Value,
            events: &'a UnboundedSender<ProviderEvent>,
            opts: RequestOptions,
            session_id: Option<&'a SessionRef>,
        ) -> BoxFuture<'a, Result<StreamResponse, AgentError>> {
            let mut first = self.first_done.lock().unwrap();
            if !*first {
                *first = true;
                return Box::pin(async move {
                    Ok(StreamResponse {
                        message: Message {
                            role: Role::Assistant,
                            content: ScriptedProvider::tool_call(
                                "toolu_ask_to",
                                "ask_parent",
                                json!({ "question": "Quick question?" }),
                            ),
                            ..Default::default()
                        },
                        usage: TokenUsage::default(),
                        stop_reason: Some(StopReason::ToolUse),
                        input_transformations: Vec::new(),
                    })
                });
            }
            drop(first);
            self.parked
                .stream_message(model, messages, system, tools, events, opts, session_id)
        }
        fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>, AgentError>> {
            Box::pin(async { Ok(Vec::new()) })
        }
    }

    let provider = Arc::new(AskThenPark {
        first_done: Mutex::new(false),
        parked: Arc::clone(&parked.provider),
    });
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _ev) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = provider;

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx).backgrounded);

    // Wait for ask_parent to time out (~1s) and the second turn to start.
    parked.wait_started();

    // Late task_message should note that the question timed out and deliver as steering.
    let (_run2, run_token2) = CancelToken::new();
    let (reply_ctx, _ev2) = call_ctx(&host.reg, chat.id, &run_token2, MESSAGE_CALL_ID);
    let (reply_out, reply_err) = done_text(&exec(
        &host.reg,
        MESSAGE_TOOL,
        json!({ "id": CALL_ID, "message": "Late answer" }),
        &reply_ctx,
    ));
    assert!(
        !reply_err && reply_out.contains("Question had already timed out"),
        "{reply_out}"
    );

    drop(parked);
    let _ = host.task_done();
}

#[test]
fn concurrent_ask_parent_reports_remaining_waiting_tasks() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let p1 = ScriptedProvider::new(vec![
        ScriptedProvider::tool_call("toolu_a1", "ask_parent", json!({ "question": "Q1?" })),
        ScriptedProvider::text("A1 done"),
    ]);
    let p2 = ScriptedProvider::new(vec![
        ScriptedProvider::tool_call("toolu_a2", "ask_parent", json!({ "question": "Q2?" })),
        ScriptedProvider::text("A2 done"),
    ]);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx1, _e1) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx1.provider = p1;
    let (mut ctx2, _e2) = call_ctx(&host.reg, chat.id, &run_token, SECOND_CALL_ID);
    ctx2.provider = p2;

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx1).backgrounded);
    assert!(
        exec(
            &host.reg,
            TASK_TOOL,
            json!({ "description": SECOND_NAME, "prompt": PROMPT, "background": true }),
            &ctx2,
        )
        .backgrounded
    );

    // Wait until both tasks show waiting_for_parent in task_inspect.
    poll_until("both tasks never entered waiting_for_parent", || {
        let (out, err) = inspect(&host, chat.id, json!({}));
        (!err && out.contains("Q1?") && out.contains("Q2?")).then_some(())
    });

    // Answering the first should remind the parent that the second is still waiting.
    let (_r, rt) = CancelToken::new();
    let (mctx1, _) = call_ctx(&host.reg, chat.id, &rt, "toolu_m1");
    let (out1, err1) = done_text(&exec(
        &host.reg,
        MESSAGE_TOOL,
        json!({ "id": CALL_ID, "message": "ans1" }),
        &mctx1,
    ));
    assert!(
        !err1
            && out1.contains("Answered")
            && out1.contains("Still waiting for reply")
            && out1.contains(SECOND_CALL_ID),
        "{out1}"
    );

    let (mctx2, _) = call_ctx(&host.reg, chat.id, &rt, "toolu_m2");
    let (out2, err2) = done_text(&exec(
        &host.reg,
        MESSAGE_TOOL,
        json!({ "id": SECOND_CALL_ID, "message": "ans2" }),
        &mctx2,
    ));
    assert!(
        !err2 && out2.contains("Answered") && !out2.contains("Still waiting"),
        "{out2}"
    );

    let dones = host.task_dones(&[CALL_ID, SECOND_CALL_ID]);
    assert_eq!(done_text(&dones[0]), (with_agent("A1 done", CALL_ID), false));
    assert_eq!(
        done_text(&dones[1]),
        (with_agent("A2 done", SECOND_CALL_ID), false)
    );
}

/// Every envelope of the chat's stream up to the moved task's transcript,
/// which is the last thing it says there.
fn until_history(events: &mut UnboundedReceiver<Envelope>) -> Vec<Envelope> {
    let mut seen = Vec::new();
    loop {
        let envelope = wait_next(events, WAIT).expect("the task reports to the chat's stream");
        let last = matches!(
            &envelope.event,
            AgentEvent::SubagentHistory { tool_use_id, .. } if tool_use_id == CALL_ID
        );
        seen.push(envelope);
        if last {
            return seen;
        }
    }
}

/// What a headless driver gets of a moved task: its events stamped with
/// the call's id, as a foreground task's are, and never a `Done`, an `Error`
/// or a `StreamClosed`, which would read as the chat's own.
fn assert_reported_as_a_task(seen: &[Envelope]) {
    let stamped: Vec<_> = seen
        .iter()
        .filter_map(|envelope| envelope.subagent.as_ref())
        .collect();
    assert!(!stamped.is_empty(), "no subagent event reached the chat");
    assert!(
        stamped
            .iter()
            .all(|info| info.parent_tool_use_id == CALL_ID),
        "every event carries the task id"
    );
    assert!(
        !seen.iter().any(|envelope| matches!(
            envelope.event,
            AgentEvent::Done { .. } | AgentEvent::Error { .. } | AgentEvent::StreamClosed
        ) && envelope.subagent.is_some()),
        "a run end of the task reached the chat"
    );
}

#[test_case(true ; "started_in_the_background")]
#[test_case(false ; "moved_mid_run")]
fn a_headless_background_task_reports_to_its_chats_stream(background: bool) {
    let host = Host::headless_task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let parked = Parked::new(RESULT);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, mut events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    let reg = Arc::clone(&host.reg);
    let input = json!({ "description": NAME, "prompt": PROMPT, "background": background });
    let call = thread::spawn(move || exec(&reg, TASK_TOOL, input, &ctx));
    parked.wait_started();
    if !background {
        assert_eq!(
            request_move(&host.host.event_handle(), CALL_ID),
            MoveOutcome::Moved
        );
    }
    assert!(call.join().expect("task call").backgrounded);
    parked.release.send(()).unwrap();

    let seen = until_history(&mut events);
    assert_reported_as_a_task(&seen);
    let AgentEvent::SubagentHistory { messages, .. } = &seen.last().unwrap().event else {
        unreachable!()
    };
    assert!(
        messages
            .iter()
            .any(|message| message.first_text_content() == Some(RESULT)),
        "the transcript holds the answer"
    );
}

/// The control a headless driver took from the task's events stops it. Its
/// first turn calls a tool, so it has spoken before it parks on the second.
#[test]
fn a_headless_background_task_stops_through_its_reported_control() {
    let host = Host::headless_task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let parked = Parked::with_first_turn(
        RESULT,
        Some(ContentBlock::tool_use(
            MESSAGE_CALL_ID,
            "missing_tool",
            json!({ "target": "x" }),
        )),
    );
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, mut events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&parked.provider);

    assert!(exec(&host.reg, TASK_TOOL, task_input(), &ctx).backgrounded);
    parked.wait_started();
    parked.release.send(()).unwrap();
    parked.wait_started();
    let control = loop {
        let envelope = wait_next(&mut events, WAIT).expect("the task reports to the chat's stream");
        if let Some(info) = envelope.subagent {
            break info.control;
        }
    };
    control.end(EndReason::Stopped(Cutter::User));

    assert_reported_as_a_task(&until_history(&mut events));
    assert!(control.ended().is_some());
}

#[test]
fn background_task_oversized_prose_spills_and_bounds_notice() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let huge = "b".repeat(2000);
    let provider = ScriptedProvider::new(vec![ScriptedProvider::text(&huge)]);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _events) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&provider) as Arc<dyn Provider>;

    let receipt = exec(
        &host.reg,
        TASK_TOOL,
        json!({
            "description": NAME,
            "prompt": PROMPT,
            "background": true,
            "agent": "bg-bounded",
            "max_report_bytes": 600,
        }),
        &ctx,
    );
    assert!(receipt.backgrounded);

    let (done_out, failed) = done_text(&host.task_done());
    assert!(!failed, "{done_out}");
    assert!(
        done_out.len() <= 600,
        "background done output exceeded 600 bytes ({}): {done_out}",
        done_out.len()
    );
    assert!(done_out.contains("[Report truncated (2000 -> "), "{done_out}");
    assert!(
        done_out.contains(&format!("[agent: bg-bounded ({CALL_ID})]")),
        "{done_out}"
    );

    let notices = chat.mailbox.drain();
    assert_eq!(notices.len(), 1);
    let notice = notices[0].first_text_content().unwrap();
    assert!(notice.contains("[Report truncated (2000 -> "), "{notice}");
    assert!(!notice.contains(&huge), "full oversized prose must not enter parent mailbox");
}

#[test]
fn ask_parent_rejects_oversized_question_over_4096_bytes() {
    let host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let oversized_q = "q".repeat(5000);
    let provider = ScriptedProvider::new(vec![
        ScriptedProvider::tool_call("toolu_big_q", "ask_parent", json!({ "question": oversized_q })),
        ScriptedProvider::text("handled oversized question error"),
    ]);
    let (_run, run_token) = CancelToken::new();
    let (mut ctx, _ev) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx.provider = Arc::clone(&provider) as Arc<dyn Provider>;

    let result = exec(
        &host.reg,
        TASK_TOOL,
        json!({ "description": NAME, "prompt": PROMPT }),
        &ctx,
    );
    assert_eq!(
        done_text(&result),
        (with_agent("handled oversized question error", CALL_ID), false)
    );

    let requests = provider.seen_messages.lock().unwrap();
    let tool_err = requests[1]
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|b| match b {
            ContentBlock::ToolResult {
                content,
                is_error: true,
                ..
            } => Some(content.as_str()),
            _ => None,
        })
        .expect("expected inline error for oversized ask_parent question");
    assert!(
        tool_err.contains("4096-byte limit"),
        "unexpected error: {tool_err}"
    );
}

#[test]
fn task_inspect_lists_running_and_resumable_agents_owner_filtered_and_peeks_saved_by_alias() {
    let mut host = Host::task(Arc::new(ToolRegistry::new()));
    let chat = Chat::live();
    let (_run, run_token) = CancelToken::new();

    // 1. Run a foreground named agent that completes and persists on disk.
    let provider_done = ScriptedProvider::new(vec![ScriptedProvider::text("saved agent summary")]);
    let (mut ctx_done, _) = call_ctx(&host.reg, chat.id, &run_token, CALL_ID);
    ctx_done.provider = Arc::clone(&provider_done) as Arc<dyn Provider>;
    let done = exec(
        &host.reg,
        TASK_TOOL,
        json!({
            "description": "audit db queries",
            "prompt": "inspect sql",
            "agent": "db-auditor",
        }),
        &ctx_done,
    );
    assert!(!done.is_error, "{}", done.output.as_text());

    // 2. Also create an agent owned by a different task_id (subagent owner) to verify owner filtering.
    let provider_other = ScriptedProvider::new(vec![ScriptedProvider::text("other owner result")]);
    let (mut ctx_other, _) = call_ctx(&host.reg, chat.id, &run_token, "toolu_other_owner");
    ctx_other.task_id = Some(Arc::from("subagent_owner_99"));
    ctx_other.provider = Arc::clone(&provider_other) as Arc<dyn Provider>;
    let other_done = exec(
        &host.reg,
        TASK_TOOL,
        json!({
            "description": "secret subagent work",
            "prompt": "do private work",
            "agent": "private-agent",
        }),
        &ctx_other,
    );
    assert!(!other_done.is_error, "{}", other_done.output.as_text());

    // 3. Start a running background agent alongside the saved one.
    let parked = Parked::new("live done");
    let (mut ctx_bg, _) = call_ctx(&host.reg, chat.id, &run_token, SECOND_CALL_ID);
    ctx_bg.provider = Arc::clone(&parked.provider);
    assert!(
        exec(
            &host.reg,
            TASK_TOOL,
            json!({
                "description": SECOND_NAME,
                "prompt": PROMPT,
                "background": true,
                "agent": "live-watcher",
            }),
            &ctx_bg,
        )
        .backgrounded
    );
    parked.wait_started();

    // 4. task_inspect() with no args lists BOTH running tasks AND owner-filtered resumable agents.
    let (list_out, list_err) = inspect(&host, chat.id, json!({}));
    assert!(!list_err, "{list_out}");
    assert!(
        list_out.contains(SECOND_CALL_ID) && list_out.contains("live-watcher"),
        "expected running agent in inspect list: {list_out}"
    );
    assert!(
        list_out.contains("Resumable agents:")
            && list_out.contains("db-auditor")
            && list_out.contains(CALL_ID)
            && list_out.contains("audit db queries"),
        "expected saved resumable agent in inspect list: {list_out}"
    );
    assert!(
        !list_out.contains("private-agent"),
        "other owner's agent must be filtered out: {list_out}"
    );

    // 5. task_inspect(id = "live-watcher") resolves running alias to live transcript.
    let (live_peek, live_err) = inspect(&host, chat.id, json!({ "id": "live-watcher" }));
    assert!(!live_err && live_peek.contains(PROMPT), "{live_peek}");

    // 6. task_inspect(id = "db-auditor") inspects finished saved agent from disk!
    let (saved_peek, saved_err) = inspect(&host, chat.id, json!({ "id": "db-auditor", "last": 4 }));
    assert!(!saved_err, "{saved_peek}");
    assert!(
        saved_peek.contains("Saved agent: db-auditor")
            && saved_peek.contains("inspect sql")
            && saved_peek.contains("saved agent summary"),
        "unexpected saved peek: {saved_peek}"
    );

    // 7. Also works when allow_background is false (task_inspect unconditionally loaded).
    let host_no_bg = Host::task_with_opts(Arc::new(ToolRegistry::new()), false, DEFAULT_SLOTS);
    assert!(
        host_no_bg.reg.get(INSPECT_TOOL).is_some(),
        "task_inspect must stay registered even with allow_background = false"
    );
    let (no_bg_peek, no_bg_err) = inspect(&host_no_bg, chat.id, json!({ "id": "db-auditor" }));
    assert!(
        !no_bg_err && no_bg_peek.contains("saved agent summary"),
        "{no_bg_peek}"
    );

    parked.release.send(()).unwrap();
    let _ = host.task_dones(&[SECOND_CALL_ID]);
}
