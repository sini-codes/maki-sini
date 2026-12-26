use std::env;
use std::sync::Arc;
use std::time::{Duration, Instant};

use maki_config::AgentConfig;
use maki_providers::provider::Provider;
use maki_providers::retry::RetryPolicy;
use maki_providers::{
    CompactionMark, ContentBlock, ContextGauge, IMAGE_PLACEHOLDER, Message, Model, RequestOptions,
    Role, StopReason, estimate_prompt_tokens,
};
use maki_storage::id::SessionRef;
use serde_json::Value;
use tracing::{info, warn};

use super::frame::{NewFrame, RunContextBuilder, new_frame};
use super::history::{
    History, SentPrefix, UNAVAILABLE_RESULT, close_dangling_tool_calls,
    remove_orphaned_tool_results, stamp_new, strip_thinking,
};
use super::streaming::{
    Answered, OutputBudget, StreamError, StreamRequest, min_output, stream_with_retry,
};
use crate::cancel::CancelToken;
use crate::mcp::McpSession;
use crate::prompt::{COMPACTION_SYSTEM, COMPACTION_USER};
use crate::{
    AgentError, AgentEvent, CompactRequest, DoneReason, EventSender, RunLedger, SessionMailbox,
    TurnCompleteEvent,
};

pub(super) const CONTINUE_AFTER_COMPACT: &str = "Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed. If the summary contains a todo list, restore it with todo_write and keep it updated. If you learned important project context during this session, consider saving it to memory before it's lost.";
const SUMMARY_QUESTION: &str = "What did we do so far?";
const FORK_TEXT_ONLY: &str = "Reply with text only and call no tools. They are listed only so this request shares the session's prompt cache.";
const TOOL_RESULT_PLACEHOLDER: &str = "[tool result]";
/// How much of the newest tool output survives a compaction verbatim. This
/// used to be a count, which kept three huge results and threw away thirty
/// cheap ones, so one giant MCP dump could sit in the protected tail and blow
/// the window on every retry.
const RECENT_TOOL_RESULT_BUDGET: usize = 64 * 1024;
/// A summary runs to a few thousand tokens. Giving compaction the full turn
/// budget would reserve tens of thousands it cannot use, on the one request
/// already sent under the most context pressure a session ever sees.
const SUMMARY_OUTPUT_BUDGET: u32 = 16_384;
/// Ceiling on everything [`reserved`] holds back, as a share of the window.
///
/// The floor under a reservation is a fixed token count and the buffer can be
/// written as one, so on a small window either can reach the whole context. A
/// reservation that large leaves no usable window at all: every turn reads as
/// an overflow, and compaction cannot get under a threshold of zero, so a
/// llama.cpp server started with `n_ctx 4096` summarized itself before every
/// single turn.
const MAX_RESERVED_PERCENT: u32 = 50;
/// Overflow pruning and the empty and cut summary retries share this budget.
const MAX_SUMMARY_ATTEMPTS: u32 = 3;
const SHORTER_SUMMARY: &str = "\n\nYour last summary ran past its output limit. Write a shorter one and keep where the work stands now.";
/// What a summary request offers the model: nothing, so it can only write.
static NO_TOOLS: Value = Value::Array(Vec::new());

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CompactReason {
    Auto,
    Overflow,
    Manual,
    Requested,
}

impl CompactReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Overflow => "overflow",
            Self::Manual => "manual",
            Self::Requested => "requested",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum CompactTrigger {
    /// The gauge crossed the threshold.
    Auto,
    /// The provider refused the prompt as too long.
    Overflow,
    /// A host `/compact`, with the user's words.
    Manual(Option<String>),
    /// A plugin asked through `maki.session.request_compact`.
    Requested(CompactRequest),
}

impl CompactTrigger {
    pub fn reason(&self) -> CompactReason {
        match self {
            Self::Auto => CompactReason::Auto,
            Self::Overflow => CompactReason::Overflow,
            Self::Manual(_) => CompactReason::Manual,
            Self::Requested(_) => CompactReason::Requested,
        }
    }

    /// The asker's own words, merged after the configured ones.
    pub(super) fn instructions(&self) -> Option<&str> {
        match self {
            Self::Manual(instructions) => instructions.as_deref(),
            Self::Requested(request) => request.instructions.as_deref(),
            Self::Auto | Self::Overflow => None,
        }
    }

    /// Auto and overflow, the ones nobody asked for, are announced with
    /// `AutoCompacting`.
    pub(super) fn announces(&self) -> bool {
        matches!(self, Self::Auto | Self::Overflow)
    }
}

fn percent_of(tokens: u32, percent: u32) -> u32 {
    (u64::from(tokens) * u64::from(percent) / 100) as u32
}

fn normalize(text: Option<&str>) -> Option<&str> {
    text.map(str::trim).filter(|t| !t.is_empty())
}

fn saturate(tokens: u64) -> u32 {
    tokens.min(u64::from(u32::MAX)) as u32
}

/// Config instructions steer every compaction, `request` only the one the user
/// asked for with `/compact <guidance>`, so both are kept and neither wins.
fn summary_prompt(config: &AgentConfig, request: Option<&str>) -> String {
    let extras = [
        normalize(config.compaction_instructions.as_deref()),
        normalize(request),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join("\n");
    if extras.is_empty() {
        return COMPACTION_USER.to_string();
    }
    format!("{COMPACTION_USER}\n\nAdditional instructions:\n{extras}")
}

struct Summary {
    messages: Vec<Message>,
    summary: String,
    input_tokens: u32,
}

pub(super) struct Compacted {
    result: Summary,
    summarized: usize,
    duration: Duration,
}

pub(super) enum After {
    Run,
    Idle,
}

pub(super) struct Landed {
    pub lead: usize,
    pub done: AgentEvent,
}

pub(super) async fn compact_history(
    summarizer: &Summarizer<'_>,
    history: &History,
    trigger: &CompactTrigger,
    carry_len: usize,
    config: &AgentConfig,
) -> Result<Compacted, AgentError> {
    let started = Instant::now();
    summarizer.event_tx.send(AgentEvent::CompactionStarted)?;
    let summarized = history.len().saturating_sub(carry_len);
    let prompt = summary_prompt(config, trigger.instructions());
    let result = summarizer
        .summarize(history, summarized, trigger.reason(), &prompt)
        .await?;
    let duration = started.elapsed();
    info!(
        duration_ms = duration.as_millis() as u64,
        summarized,
        input_tokens = result.input_tokens,
        "compaction produced"
    );
    Ok(Compacted {
        result,
        summarized,
        duration,
    })
}

/// Install the new transcript and frame together before announcing the result.
#[allow(clippy::too_many_arguments)]
pub(super) fn land(
    history: &mut History,
    gauge: &mut ContextGauge,
    frame: NewFrame,
    compacted: Compacted,
    after: After,
    mailbox: Option<&SessionMailbox>,
    config: &AgentConfig,
    model: &Model,
) -> Landed {
    let Compacted {
        result,
        summarized,
        duration,
    } = compacted;
    let (mut messages, lead) = rebuild_history(
        result.messages,
        history.as_slice(),
        summarized,
        config.post_compaction_instructions.as_deref(),
    );
    // An unanswered prompt says what to do next better than the generic nudge.
    if matches!(after, After::Run) && messages.len() == lead {
        messages.push(stamp_new(Message::synthetic(CONTINUE_AFTER_COMPACT.into())));
    }
    let context_size_before = gauge.size().max(result.input_tokens);
    history.restart(messages, frame);
    // The measurement the gauge holds describes the transcript that was just
    // summarized away, so what is left is all it may count.
    if let Some((system, tools)) = history.request_prefix() {
        gauge.reset(history.as_slice(), system, tools);
    }
    if let Some(mailbox) = mailbox {
        mailbox.settle_compact();
    }
    Landed {
        lead,
        done: AgentEvent::CompactionDone {
            context_size_before,
            context_size_after: gauge.size(),
            context_window: model.context_window,
            summary: result.summary,
            duration_ms: duration.as_millis() as u64,
            plugin: None,
        },
    }
}

/// What the host's own summary needs, borrowed for the length of one
/// compaction. Built with named fields, because swapping the two providers
/// would still compile.
pub(super) struct Summarizer<'a> {
    /// Writes a summary, with `model`.
    pub provider: &'a dyn Provider,
    pub model: &'a Model,
    /// Serves the session's own model, for a fork.
    pub session_provider: &'a dyn Provider,
    pub event_tx: &'a EventSender,
    pub session_model: &'a Model,
    pub session_id: Option<&'a SessionRef>,
    pub cancel: &'a CancelToken,
    pub context_size: u32,
    pub retry: RetryPolicy,
    /// Bills every request, whether its summary lands or not.
    pub ledger: &'a RunLedger,
}

enum Route<'a> {
    /// The summary model, under the compaction system prompt.
    Summary {
        /// A summary still cut after the shorter retry lands, unless it came
        /// from `/compact`, where the user sees the failure. Failing would keep
        /// the history over the threshold, so every next prompt would pay for
        /// the same cut summary again.
        lands_cut: bool,
    },
    /// The session's next turn on its live prefix, which a warm prompt cache
    /// holds.
    Fork(SentPrefix<'a>),
}

/// Why a summary attempt cannot be used.
#[derive(Debug)]
enum SummaryFault {
    Empty,
    /// Cut at the full output budget, so it may end before the state the
    /// session goes on from.
    Truncated,
    /// A fork sees the session's tools and may still call one. Its text then
    /// only leads into the call, and asking again would most likely call
    /// again.
    CalledTools,
    /// The prompt left the answer too little room: the server refused it as
    /// too long, or the summary was cut at an output budget the window
    /// squeezed. A smaller prompt is the cure.
    NoRoom(AgentError),
}

impl From<SummaryFault> for AgentError {
    fn from(fault: SummaryFault) -> Self {
        match fault {
            SummaryFault::Empty | SummaryFault::CalledTools => Self::EmptySummary,
            SummaryFault::Truncated => Self::TruncatedSummary,
            SummaryFault::NoRoom(error) => error,
        }
    }
}

impl Summarizer<'_> {
    async fn summarize(
        &self,
        history: &History,
        summarized: usize,
        reason: CompactReason,
        prompt: &str,
    ) -> Result<Summary, AgentError> {
        let mut messages = history.as_slice()[..summarized].to_vec();
        pair_tool_calls(&mut messages);
        if reason != CompactReason::Overflow {
            messages.push(Message::user(format!("{FORK_TEXT_ONLY}\n\n{prompt}")));
            if let Some(live) = self.fork_prefix(history, summarized, &messages) {
                match self.request(&Route::Fork(live), &mut messages).await {
                    result @ (Ok(_) | Err(AgentError::Cancelled)) => return result,
                    Err(error) => {
                        warn!(model = %self.session_model.id, %error, "fork failed, summarizing instead");
                    }
                }
            }
            messages.pop();
        }
        strip_images(&mut messages);
        strip_thinking(&mut messages);
        collapse_tool_results(&mut messages, RECENT_TOOL_RESULT_BUDGET);
        messages.push(Message::user(prompt.to_owned()));
        let route = Route::Summary {
            lands_cut: reason != CompactReason::Manual,
        };
        self.request(&route, &mut messages).await
    }

    /// Replay only a warm, discounted prefix that still fits the session window.
    fn fork_prefix<'h>(
        &self,
        history: &'h History,
        summarized: usize,
        messages: &[Message],
    ) -> Option<SentPrefix<'h>> {
        let model = self.session_model;
        let live = history.sent_prefix(model)?;
        if summarized < live.messages_len
            || live.at.elapsed() >= self.session_provider.prompt_cache_ttl()?
            || !model.pricing.discounts_cached_input()
        {
            return None;
        }
        let replay = u64::from(estimate_prompt_tokens(messages, live.system, live.tools))
            + u64::from(live.output_budget);
        (replay <= u64::from(model.context_window)).then_some(live)
    }

    /// A summary retries once on an empty or cut answer and prunes a prompt
    /// that left the answer no room. A fork does neither, never waits on a retry
    /// and never shrinks its replayed budget: it has a summary to fall back
    /// on.
    async fn request(
        &self,
        route: &Route<'_>,
        messages: &mut Vec<Message>,
    ) -> Result<Summary, AgentError> {
        let summary_route = matches!(route, Route::Summary { .. });
        let lands_cut = matches!(
            route,
            Route::Summary {
                lands_cut: true,
                ..
            }
        );
        let mut retried_empty = false;
        let mut retried_cut = false;
        let mut attempt = 0;

        loop {
            let can_retry = attempt + 1 < MAX_SUMMARY_ATTEMPTS;
            let retries_cut = summary_route && can_retry && !retried_cut;
            let request = self.stream_request(route, messages);
            let (model, opts) = (request.model, request.opts);
            // Neither a rewrite of the transcript nor a fork is the session's
            // next prompt. Sizing this request as the session would trim the
            // summariser's budget by the weight of the messages it is
            // deleting, and its measurement describes a prompt the session
            // never had.
            let fault = match stream_with_retry(request, None, self.event_tx, self.cancel).await {
                Ok(answered) => {
                    let usage = answered.response.usage;
                    // Banked before the text is checked, because an unusable
                    // summary was still paid for.
                    self.ledger.add(
                        usage,
                        model.billed_cost(&usage, opts.fast),
                        model.list_cost(&usage, opts.fast),
                    );
                    match finish_compact(
                        answered,
                        model,
                        opts,
                        lands_cut && !retries_cut,
                        can_retry,
                        self,
                    ) {
                        Ok(result) => {
                            info!(attempt, model = %model.id, fork = !summary_route, "compaction summary written");
                            return Ok(result);
                        }
                        Err(fault) => fault,
                    }
                }
                Err(StreamError::Other(e)) if e.is_context_overflow() => SummaryFault::NoRoom(e),
                Err(e) => return Err(e.into()),
            };
            match fault {
                // Truncation eats from the front, so it can never shrink an
                // oversized result sitting in the protected tail. Collapse
                // that first, and once there is nothing left to collapse,
                // drop the oldest round rather than resend the same request.
                SummaryFault::NoRoom(_) if summary_route && can_retry => {
                    warn!(attempt, model = %model.id, ?fault, "compaction prompt left no room, pruning");
                    if !collapse_tool_results(messages, 0) {
                        truncate_oldest_round(messages);
                    }
                }
                // Just once. This is the biggest request a session sends, and
                // a model that comes back empty twice, say because its
                // thinking eats the whole budget, will keep doing it.
                SummaryFault::Empty if summary_route && can_retry && !retried_empty => {
                    retried_empty = true;
                    warn!(attempt, model = %model.id, "compaction returned no summary text, retrying");
                }
                SummaryFault::Truncated if retries_cut => {
                    retried_cut = true;
                    warn!(attempt, model = %model.id, "compaction summary cut at its output limit, asking for a shorter one");
                    if let Some(ContentBlock::Text { text }) = messages
                        .last_mut()
                        .and_then(|prompt| prompt.content.last_mut())
                    {
                        text.push_str(SHORTER_SUMMARY);
                    }
                }
                fault => {
                    warn!(attempt, model = %model.id, ?fault, "compaction summary unusable");
                    return Err(fault.into());
                }
            }
            attempt += 1;
        }
    }

    /// A summary is never fast, so it costs the standard rate. A fork sends
    /// what the session's last request did, as any other setting misses the
    /// cache and the output budget sets the thinking budget, and fits by
    /// [`Self::fork_prefix`].
    fn stream_request<'r>(
        &'r self,
        route: &'r Route<'r>,
        messages: &'r [Message],
    ) -> StreamRequest<'r> {
        let session_id = self.session_id;
        match route {
            Route::Summary { .. } => StreamRequest {
                provider: self.provider,
                model: self.model,
                messages,
                system: COMPACTION_SYSTEM,
                tools: &NO_TOOLS,
                opts: RequestOptions::default(),
                output_budget: OutputBudget::Planned(SUMMARY_OUTPUT_BUDGET),
                session_id,
                retry: self.retry,
            },
            Route::Fork(live) => StreamRequest {
                provider: self.session_provider,
                model: self.session_model,
                messages,
                system: live.system,
                tools: live.tools,
                opts: live.opts,
                output_budget: OutputBudget::Replayed(live.output_budget),
                session_id,
                retry: self.retry.without_waits(),
            },
        }
    }
}
/// A cut through the transcript may leave a result without its call, or a
/// call answered after the cut. A provider takes neither, so the one goes
/// and the other is closed.
fn pair_tool_calls(messages: &mut Vec<Message>) {
    remove_orphaned_tool_results(messages);
    close_dangling_tool_calls(messages, UNAVAILABLE_RESULT);
}

/// Rebuild the transcript after a compaction: the result, its last message
/// marked as the head it wrote, then the tail that was not summarized, which
/// carries no mark. Returns the new list and the length of its head, so the
/// caller can report how many messages carried over. Context updates are
/// dropped here, as [`History::restart`] would, so the counts hold. A cut
/// may split a tool call from its result. No provider takes that, so
/// the head is paired before it lands.
///
/// The head carries the first kept message's stamp, not "now". It is followed
/// by the carried tail, whose stamps predate the summary call that just
/// returned. Stamping the head now would run the transcript's clock backwards
/// at the join, and a timing reader would see a negative gap. The compaction
/// call's own wall time then falls to the first carried message instead.
fn rebuild_history(
    mut result: Vec<Message>,
    history: &[Message],
    summarized: usize,
    post_compaction_instructions: Option<&str>,
) -> (Vec<Message>, usize) {
    let carried_at = history.get(summarized).and_then(|m| m.created_at);
    let stamp = |msg: Message| {
        stamp_new(Message {
            created_at: carried_at,
            compaction: None,
            ..msg
        })
    };
    result.retain(|m| !m.is_context_update());
    pair_tool_calls(&mut result);
    let mut new_history: Vec<Message> = result.into_iter().map(stamp).collect();
    let len = new_history.len();
    if let Some(last) = new_history.last_mut() {
        last.compaction = Some(CompactionMark { len, plugin: None });
    }
    // Part of the head and not the carried input, so the next compaction
    // summarizes this copy away instead of carrying a duplicate.
    new_history.extend(
        normalize(post_compaction_instructions)
            .map(|text| stamp(Message::synthetic(text.to_owned()))),
    );
    let lead = new_history.len();
    new_history.extend(
        history[summarized..]
            .iter()
            .filter(|m| !m.is_context_update())
            .map(|msg| Message {
                compaction: None,
                ..msg.clone()
            }),
    );
    (new_history, lead)
}

/// Reports the summary turn and pairs the question with its answer, text
/// only: thinking and calls are signed for the request that made them, so
/// they cannot travel into a new one.
///
/// A summary cut at its output limit fails unless `lands_cut`. One cut at a
/// squeezed budget is pruned and retried while {can_retry} holds, as pruning
/// makes it room.
fn finish_compact(
    answered: Answered,
    model: &Model,
    opts: RequestOptions,
    lands_cut: bool,
    can_retry: bool,
    summarizer: &Summarizer<'_>,
) -> Result<Summary, SummaryFault> {
    let Answered {
        mut response,
        squeezed,
        ..
    } = answered;
    let called_tools = response.message.has_tool_calls();
    response
        .message
        .content
        .retain(|block| matches!(block, ContentBlock::Text { .. }));
    let summary = (!called_tools)
        .then(|| response.message.first_text_content().map(str::to_owned))
        .flatten();
    let cut = matches!(response.stop_reason, Some(StopReason::MaxTokens));
    let verdict = match summary {
        Some(_) if cut && squeezed && can_retry => {
            Err(SummaryFault::NoRoom(AgentError::TruncatedSummary))
        }
        Some(_) if cut && !lands_cut => Err(SummaryFault::Truncated),
        Some(summary) if cut => {
            warn!(
                model = %model.id,
                output_tokens = response.usage.output,
                summary_len = summary.len(),
                "compaction summary cut at its output limit, landing it anyway"
            );
            Ok(summary)
        }
        Some(summary) => Ok(summary),
        None if called_tools => Err(SummaryFault::CalledTools),
        None => Err(SummaryFault::Empty),
    };
    // An unusable summary leaves the session as it was, so it keeps its size.
    let context_size = if verdict.is_ok() {
        saturate(response.usage.output)
    } else {
        summarizer.context_size
    };
    let _ = summarizer
        .event_tx
        .send(AgentEvent::TurnComplete(Box::new(TurnCompleteEvent {
            message: response.message.clone(),
            usage: response.usage,
            model: model.id.clone(),
            provider: Arc::clone(&model.provider),
            cost: model.billed_cost(&response.usage, opts.fast),
            subsidised_list_cost: model.subsidised_list_cost(&response.usage, opts.fast),
            context_size: Some(context_size),
            context_window: summarizer.session_model.context_window,
        })));
    // Swapping the history for a summary the model never finished would
    // throw the session away for nothing.
    Ok(Summary {
        messages: vec![Message::user(SUMMARY_QUESTION.into()), response.message],
        summary: verdict?,
        input_tokens: saturate(response.usage.total_input()),
    })
}

/// Build a fresh frame for the session model, even when another model writes
/// the summary. A successful compaction settles any queued request.
///
/// Every ending but an `Err` sends its `Done`, a cancel's too, like
/// [`Agent::run`](super::Agent::run). A retry in here can honour a server
/// `Retry-After` that parks the request for an hour, so esc has to reach it.
/// The cancel comes back as `Ok(DoneReason::Cancelled)`, to leave the error
/// path for real failures. One that fired before the call counts too, so a
/// driver that waited on something under the same token need not check.
///
/// An empty history ends at once: summarizing nothing would pay for a summary
/// the model made up.
#[allow(clippy::too_many_arguments)]
pub async fn compact(
    provider: &dyn Provider,
    model: &Model,
    session_model: &Model,
    session_provider: &dyn Provider,
    history: &mut History,
    gauge: &mut ContextGauge,
    context: &RunContextBuilder,
    workflow: bool,
    mcp: Option<&McpSession>,
    event_tx: &EventSender,
    cancel: &CancelToken,
    session_id: Option<&SessionRef>,
    config: &AgentConfig,
    trigger: CompactTrigger,
    mailbox: Option<&SessionMailbox>,
    retry: RetryPolicy,
    ledger: &RunLedger,
) -> Result<DoneReason, AgentError> {
    let size_before = gauge.size();
    // Only a summary that landed is a turn, so an ending that changed nothing
    // reports none.
    let end =
        |ending: DoneReason, landed: bool, context_size: u32| -> Result<DoneReason, AgentError> {
            let totals = ledger.totals();
            event_tx.send(AgentEvent::Done {
                usage: totals.usage,
                cost: totals.cost,
                list_cost: totals.list_cost,
                context_size,
                context_window: session_model.context_window,
                num_turns: u32::from(landed),
                reason: ending,
            })?;
            Ok(ending)
        };
    if cancel.is_cancelled() {
        return end(DoneReason::Cancelled, false, size_before);
    }
    // `Compact` and not `EndTurn`, so a goal loop reading this sees
    // housekeeping and does not treat it as a turn boundary.
    if history.is_empty() {
        return end(DoneReason::Compact, false, size_before);
    };
    // Asked for before the transcript goes, while a cancel can still end
    // this with nothing changed.
    let Ok(next) = cancel.race(context(session_model, workflow)).await else {
        return end(DoneReason::Cancelled, false, size_before);
    };
    let frame = new_frame(next, mcp, session_model);
    let summarizer = Summarizer {
        provider,
        model,
        session_provider,
        event_tx,
        session_model,
        cancel,
        session_id,
        context_size: size_before,
        retry,
        ledger,
    };
    let compacted = match compact_history(&summarizer, history, &trigger, 0, config).await {
        Ok(compacted) => compacted,
        // Nothing is written before the landing, so a cancel leaves the
        // transcript and the gauge untouched and the session carries on.
        Err(AgentError::Cancelled) => return end(DoneReason::Cancelled, false, size_before),
        Err(e) => return Err(e),
    };
    let landed = land(
        history,
        gauge,
        frame,
        compacted,
        After::Idle,
        mailbox,
        config,
        session_model,
    );
    event_tx.send(landed.done)?;
    end(DoneReason::Compact, true, gauge.size())
}

/// Context held back from the transcript.
///
/// Never below [`min_output`], the floor a request may ask for, so under this
/// threshold the window still houses the prompt and an answer and a server
/// checking `prompt + max_tokens <= context_window` has nothing to object to.
/// That floor tracks the model's own cap, or a small-window model would compact
/// itself over output tokens it could never emit.
///
/// Reserving a whole [`AgentConfig::max_turn_output`] would guarantee more and
/// cost more: on a small window that is half the context, and compacting that
/// early hurts worse than the odd turn whose output budget gets trimmed.
///
/// Whatever the floor and the buffer work out to, [`MAX_RESERVED_PERCENT`] has
/// the last word, because a reservation that eats the window leaves compaction
/// nothing to compact into.
pub(super) fn reserved(model: &Model, config: &AgentConfig) -> u32 {
    config
        .compaction_buffer
        .resolve(model.context_window)
        .max(min_output(model))
        .min(percent_of(model.context_window, MAX_RESERVED_PERCENT))
}

/// What [`reserved`] leaves the transcript. Always a real number of tokens, so
/// `>=` against it is a threshold a session can sit below.
pub(super) fn usable(model: &Model, config: &AgentConfig) -> u32 {
    model.context_window - reserved(model, config)
}

pub(super) fn is_overflow(context_tokens: u64, model: &Model, config: &AgentConfig) -> bool {
    context_tokens >= u64::from(usable(model, config))
}

fn strip_images(messages: &mut [Message]) {
    for msg in messages {
        for block in &mut msg.content {
            if matches!(block, ContentBlock::Image { .. }) {
                *block = ContentBlock::Text {
                    text: IMAGE_PLACEHOLDER.into(),
                };
            }
        }
    }
}

/// Keep the newest tool results that fit, skipping oversized ones.
fn collapse_tool_results(messages: &mut [Message], mut budget: usize) -> bool {
    let mut collapsed = false;
    for message in messages.iter_mut().rev() {
        for block in message.content.iter_mut().rev() {
            if let ContentBlock::ToolResult { content, .. } = block {
                if let Some(rest) = budget.checked_sub(content.len()) {
                    budget = rest;
                } else if content != TOOL_RESULT_PLACEHOLDER {
                    *content = TOOL_RESULT_PLACEHOLDER.into();
                    collapsed = true;
                }
            }
        }
    }
    collapsed
}

fn truncate_oldest_round(messages: &mut Vec<Message>) {
    if messages.len() <= 1 {
        return;
    }

    let removed_user = matches!(messages.remove(0).role, Role::User);
    if removed_user
        && messages.len() > 1
        && matches!(
            messages.first().map(|message| &message.role),
            Some(Role::Assistant)
        )
    {
        messages.remove(0);
    }
    remove_orphaned_tool_results(messages);

    while messages.len() > 1
        && matches!(
            messages.first().map(|message| &message.role),
            Some(Role::Assistant)
        )
    {
        messages.remove(0);
        remove_orphaned_tool_results(messages);
    }
}

pub(super) fn auto_compact_enabled() -> bool {
    env::var("MAKI_DISABLE_AUTOCOMPACT")
        .map(|v| v != "1" && v != "true")
        .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use std::future::{pending, ready};
    use std::iter;
    use std::sync::{Arc, Mutex};

    use maki_providers::model::FastSupport;
    use maki_providers::provider::{BoxFuture, Provider};
    use maki_providers::{
        ContentBlock, FastPricing, Message, Model, ModelInfo, ModelPricing, ProviderEvent,
        RequestOptions, Role, StopReason, StreamResponse, ThinkingConfig, TokenUsage,
    };
    use maki_storage::id::SessionRef;
    use serde_json::{Value, json};
    use test_case::test_case;
    use tokio::sync::mpsc::UnboundedSender;
    use tokio::sync::mpsc::unbounded_channel;

    use super::*;
    use crate::AgentConfig;
    use crate::agent::frame::{RunContext, fit_frame};
    use crate::agent::testing::{default_model, text_response};
    use crate::cancel::CancelToken;
    use crate::tools::RequestTools;
    use maki_config::CompactionBuffer;

    #[test]
    fn rebuild_history_keeps_timestamps_monotonic_at_the_join() {
        let history = vec![
            Message {
                role: Role::User,
                content: vec![ContentBlock::Text {
                    text: "summarized".into(),
                }],
                created_at: Some(100),
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::Text {
                    text: "first kept".into(),
                }],
                created_at: Some(1_000),
                ..Default::default()
            },
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: "kept".into(),
                }],
                created_at: Some(2_000),
                ..Default::default()
            },
        ];
        let summary = Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Text {
                text: "the summary".into(),
            }],
            ..Default::default()
        };

        let result = vec![Message::user(SUMMARY_QUESTION.into()), summary];
        let (rebuilt, lead) = rebuild_history(result, &history, 1, None);
        assert_eq!(lead, 2, "a prompt and its summary head the transcript");
        assert_eq!(rebuilt.len(), 2 + 2, "pair + the carried tail");
        assert_eq!(
            rebuilt[1].compaction,
            Some(CompactionMark {
                len: lead,
                plugin: None
            })
        );
        // The pair takes the first kept message's stamp (1_000), never "now": the
        // summary call started after the tail was written, so "now" would postdate
        // it and run the transcript clock backwards at the join.
        assert_eq!(rebuilt[0].created_at, Some(1_000));
        assert_eq!(rebuilt[1].created_at, Some(1_000));
        let mut prev = 0;
        for msg in &rebuilt {
            let at = msg.created_at.expect("every rebuilt message is stamped");
            assert!(at >= prev, "timestamps must not go backwards: {rebuilt:?}");
            prev = at;
        }
    }

    const CUT_ID: &str = "cut";

    /// The mark is set after pairing, so it counts the head that landed.
    #[test_case(vec![Message::user(KEPT_TEXT.into()), tool_use(CUT_ID)] ; "trailing_call_is_closed")]
    #[test_case(vec![Message { role: Role::User, content: vec![tool_result(CUT_ID)], ..Default::default() }, Message::user(KEPT_TEXT.into())] ; "orphan_result_is_dropped")]
    fn rebuild_history_pairs_a_cut_head(result: Vec<Message>) {
        let carried = [Message::user(CARRIED.into())];
        let (rebuilt, lead) = rebuild_history(result, &carried, 0, None);

        let head_end = &rebuilt[lead - 1];
        assert_eq!(head_end.compaction.as_ref().map(|m| m.len), Some(lead));
        assert!(!head_end.has_tool_calls(), "{rebuilt:?}");
        assert_tool_results_have_calls(&rebuilt);
    }

    const CONFIG_EXTRA: &str = "Record anything that belongs in plan.md";
    const REQUEST_EXTRA: &str = "Keep the failing test names";
    const POST: &str = "Re-read plan.md and agent.md";
    const OVERFLOW_MESSAGE: &str = "prompt is too long";
    const OVERFLOW_STATUS: u16 = 413;
    /// Differs from the session window, so a report that mixes them up shows.
    const SUMMARY_CONTEXT_WINDOW: u32 = 128_000;
    /// Shorter than [`NEW_RESULT`], so the budget-burn case below is the only
    /// reason it collapses.
    const OLD_RESULT: &str = "old";
    const NEW_RESULT: &str = "new result";
    const KEPT_TEXT: &str = "keep me";
    /// These tests assert on the transcript and on gauge sizes relative to each
    /// other, so the baseline would only add noise.
    const NO_SYSTEM: &str = "";

    fn bare_context() -> RunContextBuilder {
        Arc::new(|model, _| {
            let tools =
                RequestTools::assembled(Value::Array(Vec::new()), &AgentConfig::default(), model);
            Box::pin(ready(RunContext::fixed(NO_SYSTEM.into(), tools)))
        })
    }

    struct MockProvider {
        responses: Mutex<Vec<Result<StreamResponse, AgentError>>>,
        requests: Mutex<Vec<Vec<Message>>>,
        systems: Mutex<Vec<String>>,
        sessions: Mutex<Vec<Option<String>>>,
        tools: Mutex<Vec<Value>>,
        opts: Mutex<Vec<RequestOptions>>,
        turn_outputs: Mutex<Vec<Option<u32>>>,
        cache_ttl: Option<Duration>,
    }

    impl MockProvider {
        fn new(responses: Vec<Result<StreamResponse, AgentError>>) -> Self {
            Self {
                responses: Mutex::new(responses),
                requests: Mutex::new(Vec::new()),
                systems: Mutex::new(Vec::new()),
                sessions: Mutex::new(Vec::new()),
                tools: Mutex::new(Vec::new()),
                opts: Mutex::new(Vec::new()),
                turn_outputs: Mutex::new(Vec::new()),
                cache_ttl: None,
            }
        }

        /// Serves the session model from a prompt cache that is still warm.
        fn warm(self) -> Self {
            Self {
                cache_ttl: Some(CACHE_TTL),
                ..self
            }
        }
    }

    impl Provider for MockProvider {
        fn stream_message<'a>(
            &'a self,
            model: &'a Model,
            messages: &'a [Message],
            system: &'a str,
            tools: &'a Value,
            _: &'a UnboundedSender<ProviderEvent>,
            opts: RequestOptions,
            session_id: Option<&'a SessionRef>,
        ) -> BoxFuture<'a, Result<StreamResponse, AgentError>> {
            Box::pin(async move {
                self.requests.lock().unwrap().push(messages.to_vec());
                self.systems.lock().unwrap().push(system.to_owned());
                self.tools.lock().unwrap().push(tools.clone());
                self.opts.lock().unwrap().push(opts);
                self.turn_outputs
                    .lock()
                    .unwrap()
                    .push(model.turn_output_tokens);
                self.sessions
                    .lock()
                    .unwrap()
                    .push(session_id.map(|s| s.as_str().to_string()));
                let mut responses = self.responses.lock().unwrap();
                assert!(!responses.is_empty(), "MockProvider: no more responses");
                responses.remove(0)
            })
        }

        fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>, AgentError>> {
            Box::pin(async { unimplemented!() })
        }

        fn prompt_cache_ttl(&self) -> Option<Duration> {
            self.cache_ttl
        }
    }

    fn small_context_model(context_window: u32) -> Model {
        let mut model = default_model();
        model.context_window = context_window;
        model
    }

    fn overflow_error() -> AgentError {
        AgentError::api(OVERFLOW_STATUS, OVERFLOW_MESSAGE)
    }

    fn trigger(reason: CompactReason, instructions: Option<&str>) -> CompactTrigger {
        let instructions = instructions.map(str::to_owned);
        match reason {
            CompactReason::Auto => CompactTrigger::Auto,
            CompactReason::Overflow => CompactTrigger::Overflow,
            CompactReason::Manual => CompactTrigger::Manual(instructions),
            CompactReason::Requested => CompactTrigger::Requested(CompactRequest {
                instructions,
                deferred: false,
            }),
        }
    }

    async fn summarize(
        provider: &MockProvider,
        history: &mut History,
        gauge: &mut ContextGauge,
        config: &AgentConfig,
        instructions: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<DoneReason, AgentError> {
        let (raw_tx, _rx) = unbounded_channel();
        let model = default_model();
        compact(
            provider,
            &model,
            &model,
            provider,
            history,
            gauge,
            &bare_context(),
            false,
            None,
            &EventSender::new(raw_tx, 0),
            cancel,
            None,
            config,
            trigger(CompactReason::Manual, instructions),
            None,
            RetryPolicy::default(),
            &RunLedger::default(),
        )
        .await
    }

    async fn summarize_history(
        provider: &MockProvider,
        history: &mut History,
        carry_len: usize,
        session_id: Option<&SessionRef>,
    ) {
        let model = default_model();
        compact_head(
            provider,
            &model,
            provider,
            history,
            &model,
            session_id,
            CompactReason::Manual,
            carry_len,
            &RunLedger::default(),
        )
        .await
        .unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    async fn compact_head(
        summary: &dyn Provider,
        model: &Model,
        session: &dyn Provider,
        history: &mut History,
        session_model: &Model,
        session_id: Option<&SessionRef>,
        reason: CompactReason,
        carry_len: usize,
        ledger: &RunLedger,
    ) -> Result<(), AgentError> {
        let (raw_tx, _rx) = unbounded_channel();
        let event_tx = EventSender::new(raw_tx, 0);
        let summarizer = Summarizer {
            provider: summary,
            model,
            session_provider: session,
            event_tx: &event_tx,
            session_model,
            session_id,
            cancel: &CancelToken::none(),
            context_size: 0,
            retry: RetryPolicy::default(),
            ledger,
        };
        let config = AgentConfig::default();
        let frame = new_frame(
            bare_context()(session_model, false).await,
            None,
            session_model,
        );
        let compacted = compact_history(
            &summarizer,
            history,
            &trigger(reason, None),
            carry_len,
            &config,
        )
        .await?;
        land(
            history,
            &mut ContextGauge::default(),
            frame,
            compacted,
            After::Idle,
            None,
            &config,
            session_model,
        );
        Ok(())
    }

    #[tokio::test]
    async fn compact_replaces_history_with_summary() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(vec![
            Message::user("first".into()),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: "reply".into(),
                }],
                ..Default::default()
            },
        ]);

        summarize(
            &provider,
            &mut history,
            &mut ContextGauge::default(),
            &AgentConfig::default(),
            None,
            &CancelToken::none(),
        )
        .await
        .unwrap();

        let msgs = history.as_slice();
        assert_eq!(msgs.len(), 2);
        assert!(matches!(msgs[0].role, Role::User));
        assert!(matches!(msgs[1].role, Role::Assistant));
        assert!(
            history.request_prefix().is_some(),
            "a standalone compaction leaves the session a frame, or `/btw` and the gauge have no prompt to read"
        );
    }

    const SUMMARISED_PROMPT: u32 = 150_000;
    const SUMMARISED_INPUT: u64 = 150_000;

    /// The measurement the gauge holds is of the transcript compaction just
    /// deleted, so left in place it sizes every later turn against a session
    /// that no longer exists.
    #[tokio::test]
    async fn compact_leaves_the_gauge_describing_the_summary() {
        let provider = MockProvider::new(vec![Ok(StreamResponse {
            usage: TokenUsage {
                input: SUMMARISED_INPUT,
                ..Default::default()
            },
            ..text_response(StopReason::EndTurn)
        })]);
        let mut history = History::new(vec![Message::user("first".into())]);
        let mut gauge = ContextGauge::restored(SUMMARISED_PROMPT);

        summarize(
            &provider,
            &mut history,
            &mut gauge,
            &AgentConfig::default(),
            None,
            &CancelToken::none(),
        )
        .await
        .unwrap();

        assert!(
            gauge.size() < SUMMARISED_PROMPT,
            "the gauge still sizes the session by the transcript it summarized away"
        );
    }

    #[test_case(vec![] ; "no_content")]
    #[test_case(vec![ContentBlock::Text { text: " \n".into() }] ; "blank_text")]
    #[test_case(vec![ContentBlock::Thinking { thinking: KEPT_TEXT.into(), signature: None, reasoning_id: None, progress_update: false }] ; "thinking_only")]
    #[tokio::test]
    async fn a_failed_compaction_leaves_the_context_alone(content: Vec<ContentBlock>) {
        let empty = || {
            Ok(StreamResponse {
                message: Message {
                    role: Role::Assistant,
                    content: content.clone(),
                    ..Default::default()
                },
                usage: TokenUsage {
                    input: SUMMARISED_INPUT / 2,
                    output: SUMMARISED_INPUT / 10,
                    ..Default::default()
                },
                stop_reason: Some(StopReason::EndTurn),
                ..Default::default()
            })
        };
        let provider = MockProvider::new(vec![empty(), empty()]);
        let mut history = History::new(vec![Message::user(KEPT_TEXT.into())]);
        let mut gauge = ContextGauge::restored(SUMMARISED_PROMPT);
        let (raw_tx, mut rx) = unbounded_channel();
        let model = default_model();
        let cancel = CancelToken::none();

        let result = compact(
            &provider,
            &small_context_model(SUMMARY_CONTEXT_WINDOW),
            &model,
            &provider,
            &mut history,
            &mut gauge,
            &bare_context(),
            false,
            None,
            &EventSender::new(raw_tx, 0),
            &cancel,
            None,
            &AgentConfig::default(),
            trigger(CompactReason::Manual, None),
            None,
            RetryPolicy::default(),
            &RunLedger::default(),
        )
        .await;

        assert!(matches!(result, Err(AgentError::EmptySummary)));
        assert_eq!(gauge.size(), SUMMARISED_PROMPT);
        assert_eq!(history.len(), 1);
        assert_eq!(history.as_slice()[0].user_text(), Some(KEPT_TEXT));
        let events: Vec<_> = iter::from_fn(|| rx.try_recv().ok())
            .map(|e| e.event)
            .collect();
        let [
            AgentEvent::CompactionStarted,
            AgentEvent::TurnComplete(first),
            AgentEvent::TurnComplete(retry),
        ] = events.as_slice()
        else {
            panic!("{events:?}");
        };
        for turn in [first, retry] {
            assert_eq!(turn.context_size, Some(SUMMARISED_PROMPT));
            assert_eq!(turn.context_window, model.context_window);
        }
    }

    const ATTEMPT_INPUT: u64 = 1_000;

    enum Reply {
        Overflow,
        Empty,
        Summary,
    }

    fn scripted(reply: &Reply) -> Result<StreamResponse, AgentError> {
        let usage = TokenUsage {
            input: ATTEMPT_INPUT,
            ..Default::default()
        };
        match reply {
            Reply::Overflow => Err(overflow_error()),
            Reply::Empty => Ok(StreamResponse {
                message: Message {
                    role: Role::Assistant,
                    ..Default::default()
                },
                usage,
                stop_reason: Some(StopReason::MaxTokens),
                ..Default::default()
            }),
            Reply::Summary => Ok(StreamResponse {
                usage,
                ..text_response(StopReason::EndTurn)
            }),
        }
    }

    /// Every attempt that came back is a paid request, so each reports its own
    /// turn and the `Done` usage sums them all.
    #[test_case(&[Reply::Empty, Reply::Summary], true ; "empty_then_summary")]
    #[test_case(&[Reply::Overflow, Reply::Empty, Reply::Summary], true ; "overflow_then_empty_then_summary")]
    #[test_case(&[Reply::Overflow, Reply::Overflow, Reply::Empty], false ; "no_retry_past_the_attempt_budget")]
    #[tokio::test]
    async fn empty_summary_retry(replies: &[Reply], summarised: bool) {
        let provider = MockProvider::new(replies.iter().map(scripted).collect());
        let mut history = History::new(vec![
            Message::user(KEPT_TEXT.into()),
            Message::user("second".into()),
        ]);
        let (raw_tx, mut rx) = unbounded_channel();
        let model = default_model();
        let cancel = CancelToken::none();

        let result = compact(
            &provider,
            &model,
            &model,
            &provider,
            &mut history,
            &mut ContextGauge::default(),
            &bare_context(),
            false,
            None,
            &EventSender::new(raw_tx, 0),
            &cancel,
            None,
            &AgentConfig::default(),
            trigger(CompactReason::Manual, None),
            None,
            RetryPolicy::default(),
            &RunLedger::default(),
        )
        .await;

        assert_eq!(provider.requests.lock().unwrap().len(), replies.len());
        let answered = replies
            .iter()
            .filter(|reply| !matches!(reply, Reply::Overflow))
            .count();
        let events: Vec<_> = iter::from_fn(|| rx.try_recv().ok())
            .map(|e| e.event)
            .collect();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::CompactionStarted))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::CompactionDone { .. }))
                .count(),
            usize::from(summarised)
        );
        let turns = events
            .iter()
            .filter(|event| matches!(event, AgentEvent::TurnComplete(_)))
            .count();
        assert_eq!(turns, answered);
        let kept = history
            .as_slice()
            .iter()
            .any(|message| message.user_text() == Some(KEPT_TEXT));
        assert_eq!(kept, !summarised);
        if summarised {
            assert_eq!(result.unwrap(), DoneReason::Compact);
            let Some(AgentEvent::Done { usage, .. }) = events.last() else {
                panic!("{events:?}");
            };
            assert_eq!(usage.input, ATTEMPT_INPUT * answered as u64);
        } else {
            assert!(matches!(result, Err(AgentError::EmptySummary)));
        }
    }

    #[tokio::test]
    async fn compact_reports_a_cancel_as_an_ending_not_a_failure() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(vec![Message::user(KEPT_TEXT.into())]);
        let (trigger, cancel) = CancelToken::new();
        trigger.cancel();

        let reason = summarize(
            &provider,
            &mut history,
            &mut ContextGauge::default(),
            &AgentConfig::default(),
            None,
            &cancel,
        )
        .await
        .expect("a cancel is an ending, not a failure");

        assert_eq!(reason, DoneReason::Cancelled);
        assert!(
            provider.requests.lock().unwrap().is_empty(),
            "the cancel should have landed before the request went out"
        );
        assert_eq!(
            history.as_slice()[0].user_text(),
            Some(KEPT_TEXT),
            "a cancelled compaction must leave the transcript alone"
        );
    }

    /// Runs a manual compaction from an empty gauge and hands back every event
    /// it sent.
    async fn compact_events(
        provider: &MockProvider,
        history: &mut History,
        ledger: &RunLedger,
        cancel: &CancelToken,
        context: &RunContextBuilder,
    ) -> (Result<DoneReason, AgentError>, Vec<AgentEvent>) {
        let (raw_tx, mut rx) = unbounded_channel();
        let model = default_model();
        let result = compact(
            provider,
            &model,
            &model,
            provider,
            history,
            &mut ContextGauge::default(),
            context,
            false,
            None,
            &EventSender::new(raw_tx, 0),
            cancel,
            None,
            &AgentConfig::default(),
            trigger(CompactReason::Manual, None),
            None,
            RetryPolicy::default(),
            ledger,
        )
        .await;
        (
            result,
            iter::from_fn(|| rx.try_recv().ok())
                .map(|e| e.event)
                .collect(),
        )
    }

    /// The mock holds no responses, so any request would panic. A cancel wins
    /// over an empty history: it is what the user asked for last.
    #[test_case(Vec::new(), false, DoneReason::Compact ; "empty_history")]
    #[test_case(Vec::new(), true, DoneReason::Cancelled ; "cancel_on_an_empty_history")]
    #[test_case(vec![Message::user(KEPT_TEXT.into())], true, DoneReason::Cancelled ; "cancel_before_the_call")]
    #[tokio::test]
    async fn an_ending_without_a_request_sends_one_done_with_no_turn(
        messages: Vec<Message>,
        cancelled: bool,
        expected: DoneReason,
    ) {
        let provider = MockProvider::new(Vec::new());
        let mut history = History::new(messages);
        let (trigger, cancel) = CancelToken::new();
        if cancelled {
            trigger.cancel();
        }

        let (result, events) = compact_events(
            &provider,
            &mut history,
            &RunLedger::default(),
            &cancel,
            &bare_context(),
        )
        .await;

        assert_eq!(result.unwrap(), expected);
        let endings: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::Done {
                    num_turns, reason, ..
                } => Some((*num_turns, *reason)),
                _ => None,
            })
            .collect();
        assert_eq!(endings, [(0, expected)]);
    }

    /// The mock holds no responses, so a summary request would panic.
    #[tokio::test]
    async fn a_cancel_during_the_context_build_ends_it_before_the_summary() {
        let provider = MockProvider::new(Vec::new());
        let mut history = History::new(vec![Message::user(KEPT_TEXT.into())]);
        let (trigger, cancel) = CancelToken::new();
        let fire = trigger.handle();
        let stuck: RunContextBuilder = Arc::new(move |_, _| {
            let fire = fire.clone();
            Box::pin(async move {
                fire.fire();
                pending().await
            })
        });

        let (result, events) = compact_events(
            &provider,
            &mut history,
            &RunLedger::default(),
            &cancel,
            &stuck,
        )
        .await;

        assert_eq!(result.unwrap(), DoneReason::Cancelled);
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Done {
                reason: DoneReason::Cancelled,
                ..
            }
        )));
        assert_eq!(history.as_slice()[0].user_text(), Some(KEPT_TEXT));
    }

    /// `summary_prompt_appends_instructions` covers the merge, this one the
    /// wiring around it.
    #[tokio::test]
    async fn compact_sends_instructions_and_appends_post() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(vec![Message::user("work".into())]);
        let config = AgentConfig {
            compaction_instructions: Some(CONFIG_EXTRA.into()),
            post_compaction_instructions: Some(POST.into()),
            ..Default::default()
        };

        summarize(
            &provider,
            &mut history,
            &mut ContextGauge::default(),
            &config,
            Some(REQUEST_EXTRA),
            &CancelToken::none(),
        )
        .await
        .unwrap();

        let requests = provider.requests.lock().unwrap();
        assert!(matches!(
            &requests[0].last().unwrap().content[0],
            ContentBlock::Text { text }
                if text.contains(CONFIG_EXTRA) && text.contains(REQUEST_EXTRA)
        ));
        assert!(matches!(
            &history.as_slice().last().unwrap().content[0],
            ContentBlock::Text { text } if text == POST
        ));
    }

    const SUMMARY: &str = "We fixed the flaky test in run.rs";

    #[tokio::test]
    async fn manual_compact_reports_the_summary() {
        let usage = TokenUsage {
            input: SUMMARISED_INPUT / 2,
            output: SUMMARY.len() as u64,
            ..Default::default()
        };
        let provider = MockProvider::new(vec![Ok(StreamResponse {
            message: Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: SUMMARY.into(),
                }],
                ..Default::default()
            },
            usage,
            ..text_response(StopReason::EndTurn)
        })]);
        let mut history = History::new(vec![Message::user("work".into())]);

        let (result, events) = compact_events(
            &provider,
            &mut history,
            &RunLedger::default(),
            &CancelToken::none(),
            &bare_context(),
        )
        .await;
        assert_eq!(result.unwrap(), DoneReason::Compact);

        let [
            AgentEvent::CompactionStarted,
            AgentEvent::TurnComplete(turn),
            AgentEvent::CompactionDone {
                context_size_after,
                context_window,
                summary,
                ..
            },
            AgentEvent::Done {
                usage: done_usage,
                context_size,
                context_window: done_window,
                ..
            },
        ] = events.as_slice()
        else {
            panic!("{events:?}");
        };
        assert_eq!(summary, SUMMARY);
        assert_eq!(*done_usage, usage);
        assert_eq!(context_size, context_size_after);
        let session_window = default_model().context_window;
        assert_eq!(
            [turn.context_window, *context_window, *done_window],
            [session_window; 3]
        );
    }

    #[test_case(None, None, false, false ; "no_instructions")]
    #[test_case(Some(CONFIG_EXTRA), None, true, false ; "config_only")]
    #[test_case(None, Some(REQUEST_EXTRA), false, true ; "request_only")]
    #[test_case(Some(CONFIG_EXTRA), Some(REQUEST_EXTRA), true, true ; "both_kept")]
    #[test_case(Some(CONFIG_EXTRA), Some("   "), true, false ; "blank_request_ignored")]
    #[test_case(Some(" \n "), Some(REQUEST_EXTRA), false, true ; "blank_config_ignored")]
    fn summary_prompt_appends_instructions(
        config_extra: Option<&str>,
        request: Option<&str>,
        has_config: bool,
        has_request: bool,
    ) {
        let prompt = summary_prompt(
            &AgentConfig {
                compaction_instructions: config_extra.map(str::to_owned),
                ..AgentConfig::default()
            },
            request,
        );

        assert!(prompt.starts_with(COMPACTION_USER));
        assert_eq!(
            prompt.len() > COMPACTION_USER.len(),
            has_config || has_request
        );
        assert_eq!(prompt.contains(CONFIG_EXTRA), has_config);
        assert_eq!(prompt.contains(REQUEST_EXTRA), has_request);
    }

    const SUMMARY_FAILURE: &str = "model not found";
    const NOT_FOUND_STATUS: u16 = 404;
    const RATE_LIMITED_STATUS: u16 = 429;
    /// Longer than any test takes, so a cache only goes cold on purpose.
    const CACHE_TTL: Duration = Duration::from_secs(60 * 60);
    fn texts(history: &History) -> Vec<Option<&str>> {
        history
            .as_slice()
            .iter()
            .map(Message::first_text_content)
            .collect()
    }

    const LIVE_SYSTEM: &str = "the session's own system prompt";
    const LIVE_TOOL: &str = "live_tool";
    const THOUGHT: &str = "thinking it over";
    const SIGNATURE: &str = "signed";
    const OTHER_SPEC: &str = "anthropic/claude-opus-5";
    const THINKING_BUDGET: u32 = 4_096;
    /// Above the thinking room and below the model's cap, so a request asks
    /// for exactly this, and not [`SUMMARY_OUTPUT_BUDGET`].
    const LIVE_OUTPUT_BUDGET: u32 = 20_000;

    fn thinking_reply(text: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thinking {
                    thinking: THOUGHT.into(),
                    signature: Some(SIGNATURE.into()),
                    reasoning_id: None,
                    progress_update: false,
                },
                ContentBlock::Text { text: text.into() },
            ],
            ..Default::default()
        }
    }

    /// A session that sent requests for `model` with `sent`, under a frame
    /// built before its messages so their signatures stay.
    fn live_session(model: &Model, sent: Option<RequestOptions>) -> History {
        let mut history = History::new(Vec::new());
        let tools = RequestTools::assembled(
            json!([{ "name": LIVE_TOOL }]),
            &AgentConfig::default(),
            model,
        );
        fit_frame(
            &mut history,
            RunContext::fixed(LIVE_SYSTEM.into(), tools),
            None,
            model,
        );
        for message in [
            Message::user(KEPT_TEXT.into()),
            thinking_reply(KEPT_TEXT),
            Message::user(CARRIED.into()),
            thinking_reply(SUMMARY),
        ] {
            history.push(message);
        }
        if let Some(opts) = sent {
            history.note_sent(opts, LIVE_OUTPUT_BUDGET, Instant::now());
        }
        history
    }

    fn thinking_opts() -> RequestOptions {
        RequestOptions {
            thinking: ThinkingConfig::Budget(THINKING_BUDGET),
            ..Default::default()
        }
    }

    async fn compact_forked(
        reason: CompactReason,
        summary: &MockProvider,
        session: &MockProvider,
        history: &mut History,
        session_model: &Model,
        ledger: &RunLedger,
    ) -> Result<(), AgentError> {
        compact_head(
            summary,
            &default_model(),
            session,
            history,
            session_model,
            None,
            reason,
            0,
            ledger,
        )
        .await
    }

    /// The summary provider holds no responses, so a summary would panic.
    #[tokio::test]
    async fn fork_sends_the_live_prefix_and_keeps_only_text() {
        let model = default_model();
        let session = MockProvider::new(vec![Ok(StreamResponse {
            message: thinking_reply(SUMMARY),
            ..text_response(StopReason::EndTurn)
        })])
        .warm();
        let mut history = live_session(&model, Some(thinking_opts()));
        let transcript = history.as_slice().to_vec();
        let wire = history.request_prefix().unwrap().1.clone();

        compact_forked(
            CompactReason::Manual,
            &MockProvider::new(Vec::new()),
            &session,
            &mut history,
            &model,
            &RunLedger::default(),
        )
        .await
        .unwrap();

        assert_eq!(*session.systems.lock().unwrap(), [LIVE_SYSTEM]);
        assert_eq!(*session.tools.lock().unwrap(), [wire]);
        assert_eq!(
            *session.opts.lock().unwrap(),
            [thinking_opts().clamped(&model)]
        );
        assert_eq!(
            *session.turn_outputs.lock().unwrap(),
            [Some(LIVE_OUTPUT_BUDGET)]
        );
        let requests = session.requests.lock().unwrap();
        let [sent] = requests.as_slice() else {
            panic!("{requests:?}");
        };
        assert_eq!(sent[..transcript.len()], transcript);
        assert_eq!(sent.len(), transcript.len() + 1);
        let prompt = sent.last().unwrap().first_text_content().unwrap();
        assert!(prompt.starts_with(FORK_TEXT_ONLY));
        assert_eq!(
            history.as_slice()[1].content,
            [ContentBlock::Text {
                text: SUMMARY.into()
            }]
        );
    }

    /// One way a fork can stop paying, set up on a session that would
    /// otherwise fork.
    struct ForkCase {
        model: Model,
        history: History,
        cache_ttl: Option<Duration>,
        reason: CompactReason,
    }

    fn fork_case() -> ForkCase {
        let model = default_model();
        ForkCase {
            history: live_session(&model, Some(thinking_opts())),
            model,
            cache_ttl: Some(CACHE_TTL),
            reason: CompactReason::Manual,
        }
    }

    /// Whichever provider gets the one request tells which route ran. Late
    /// tools are left to `History::sent_prefix`'s own cases.
    #[test_case(|_| {}, true ; "whole_input")]
    #[test_case(|case| case.history = live_session(&case.model, None), false ; "fresh_frame")]
    #[test_case(|case| case.cache_ttl = Some(Duration::ZERO), false ; "stale")]
    #[test_case(|case| case.cache_ttl = None, false ; "unknown_cache")]
    #[test_case(|case| case.reason = CompactReason::Overflow, false ; "overflow")]
    #[test_case(|case| case.model.context_window = LIVE_OUTPUT_BUDGET, false ; "budget_does_not_fit")]
    #[test_case(|case| case.model.pricing = ModelPricing::per_million(3.0, 15.0, 0.0, 3.0), false ; "no_cache_discount")]
    #[test_case(|case| { case.history.strip_thinking(); }, false ; "rewritten_history")]
    #[test_case(|case| case.history = live_session(&Model::from_spec(OTHER_SPEC).unwrap(), Some(thinking_opts())), false ; "switched_model")]
    #[tokio::test]
    async fn fork_only_extends_a_warm_sent_request(change: fn(&mut ForkCase), forked: bool) {
        let mut case = fork_case();
        change(&mut case);
        let ForkCase {
            model,
            mut history,
            cache_ttl,
            reason,
        } = case;
        let reply = || vec![Ok(text_response(StopReason::EndTurn))];
        let summary = MockProvider::new(reply());
        let session = MockProvider {
            cache_ttl,
            ..MockProvider::new(reply())
        };

        compact_forked(
            reason,
            &summary,
            &session,
            &mut history,
            &model,
            &RunLedger::default(),
        )
        .await
        .unwrap();

        let asked = |provider: &MockProvider| provider.requests.lock().unwrap().len();
        assert_eq!(
            (asked(&session), asked(&summary)),
            (usize::from(forked), usize::from(!forked))
        );
    }

    fn tool_call_reply() -> Result<StreamResponse, AgentError> {
        let mut reply = thinking_reply(SUMMARY);
        reply.content.extend(tool_use(LIVE_TOOL).content);
        Ok(StreamResponse {
            message: reply,
            ..text_response(StopReason::ToolUse)
        })
    }

    fn empty_reply() -> Result<StreamResponse, AgentError> {
        Ok(StreamResponse {
            message: Message {
                role: Role::Assistant,
                ..Default::default()
            },
            ..text_response(StopReason::EndTurn)
        })
    }

    const BAD_REQUEST_STATUS: u16 = 400;
    /// Quotes room for less than [`LIVE_OUTPUT_BUDGET`], which a planned
    /// budget would be retried at.
    const BUDGET_OVERFLOW: &str =
        "input length and `max_tokens` exceed context limit: 30000 + 20000 > 40000";

    /// The session provider holds one response, so a retry would panic, and
    /// a wait would hang. A smaller replayed budget would miss the cache.
    #[test_case(|| Ok(text_response(StopReason::MaxTokens)) ; "truncated")]
    #[test_case(empty_reply ; "empty")]
    #[test_case(tool_call_reply ; "called_tools")]
    #[test_case(|| Err(AgentError::api(RATE_LIMITED_STATUS, SUMMARY_FAILURE)) ; "rate_limited")]
    #[test_case(|| Err(overflow_error()) ; "overflow")]
    #[test_case(|| Err(AgentError::api(BAD_REQUEST_STATUS, BUDGET_OVERFLOW)) ; "budget_overflow")]
    #[test_case(|| Err(AgentError::api(NOT_FOUND_STATUS, SUMMARY_FAILURE)) ; "error")]
    #[tokio::test]
    async fn a_fork_fault_summarizes_instead(reply: fn() -> Result<StreamResponse, AgentError>) {
        let model = default_model();
        let session = MockProvider::new(vec![reply()]).warm();
        let summary = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = live_session(&model, Some(thinking_opts()));

        compact_forked(
            CompactReason::Manual,
            &summary,
            &session,
            &mut history,
            &model,
            &RunLedger::default(),
        )
        .await
        .unwrap();

        assert_eq!(session.requests.lock().unwrap().len(), 1);
        assert_eq!(*summary.systems.lock().unwrap(), [COMPACTION_SYSTEM]);
        assert_eq!(texts(&history), [Some(SUMMARY_QUESTION), Some("response")]);
    }

    /// A summary cut at the full budget is asked once for a shorter one, and
    /// one cut at a squeezed budget is pruned instead. Still cut, it lands
    /// unless the user typed `/compact`. The mock holds exactly {attempts}
    /// responses, so one more retry would panic.
    #[test_case(CompactReason::Manual, None, 2, false ; "manual_fails")]
    #[test_case(CompactReason::Auto, None, 2, true ; "auto_lands")]
    #[test_case(CompactReason::Requested, None, 2, true ; "requested_lands")]
    #[test_case(CompactReason::Overflow, None, 2, true ; "overflow_lands")]
    #[test_case(CompactReason::Manual, Some(SUMMARY_OUTPUT_BUDGET), MAX_SUMMARY_ATTEMPTS, false ; "squeezed_manual_fails_after_its_retries")]
    #[test_case(CompactReason::Overflow, Some(SUMMARY_OUTPUT_BUDGET), MAX_SUMMARY_ATTEMPTS, true ; "squeezed_overflow_lands_on_the_last_attempt")]
    #[tokio::test]
    async fn a_cut_summary_lands_unless_manual(
        reason: CompactReason,
        summary_window: Option<u32>,
        attempts: u32,
        lands: bool,
    ) {
        let provider = MockProvider::new(
            (0..attempts)
                .map(|_| Ok(text_response(StopReason::MaxTokens)))
                .collect(),
        );
        let mut history = History::new(vec![Message::user(KEPT_TEXT.into())]);
        let model = default_model();
        let summary_model = summary_window.map_or_else(default_model, small_context_model);
        let result = compact_head(
            &provider,
            &summary_model,
            &provider,
            &mut history,
            &model,
            None,
            reason,
            0,
            &RunLedger::default(),
        )
        .await;

        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), attempts as usize);
        let asked_shorter = requests
            .last()
            .unwrap()
            .last()
            .and_then(Message::first_text_content)
            .is_some_and(|prompt| prompt.ends_with(SHORTER_SUMMARY));
        assert_eq!(asked_shorter, summary_window.is_none());
        if lands {
            result.unwrap();
            assert_eq!(texts(&history), [Some(SUMMARY_QUESTION), Some("response")]);
        } else {
            assert!(matches!(result, Err(AgentError::TruncatedSummary)));
            assert_eq!(texts(&history), [Some(KEPT_TEXT)]);
        }
    }

    /// The summary provider holds no responses, so a fallback would panic.
    #[tokio::test]
    async fn a_cancelled_fork_does_not_fall_back() {
        let model = default_model();
        let session = MockProvider::new(vec![Err(AgentError::Cancelled)]).warm();
        let mut history = live_session(&model, Some(thinking_opts()));
        let transcript = history.as_slice().to_vec();

        let result = compact_forked(
            CompactReason::Manual,
            &MockProvider::new(Vec::new()),
            &session,
            &mut history,
            &model,
            &RunLedger::default(),
        )
        .await;

        assert!(matches!(result, Err(AgentError::Cancelled)));
        assert_eq!(history.as_slice(), transcript);
    }

    #[tokio::test]
    async fn fork_bills_the_session_rate() {
        const INPUT_TOKENS: u64 = 1_000;
        const OUTPUT_TOKENS: u64 = 100;
        let usage = TokenUsage {
            input: INPUT_TOKENS,
            output: OUTPUT_TOKENS,
            ..Default::default()
        };
        let mut model = default_model();
        model.supports_fast_override = Some(FastSupport::Supported);
        model.pricing = ModelPricing {
            input: 1.0,
            output: 2.0,
            fast: Some(FastPricing {
                input: 3.0,
                output: 6.0,
            }),
            ..Default::default()
        };
        let session = MockProvider::new(vec![Ok(StreamResponse {
            usage,
            ..text_response(StopReason::EndTurn)
        })])
        .warm();
        let fast = RequestOptions {
            fast: true,
            ..Default::default()
        };
        let mut history = live_session(&model, Some(fast));
        let ledger = RunLedger::default();

        compact_forked(
            CompactReason::Manual,
            &MockProvider::new(Vec::new()),
            &session,
            &mut history,
            &model,
            &ledger,
        )
        .await
        .unwrap();

        assert!(session.opts.lock().unwrap()[0].fast);
        let totals = ledger.totals();
        assert_eq!(totals.cost, model.billed_cost(&usage, true));
        assert_eq!(totals.list_cost, model.list_cost(&usage, true));
    }

    #[tokio::test]
    async fn compact_preparation_removes_orphan_result_and_tool_image() {
        use std::sync::Arc;

        use maki_providers::{ImageMediaType, ImageSource};

        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let image = ContentBlock::Image {
            source: ImageSource::new(ImageMediaType::Png, Arc::from("aGVsbG8=")),
        };
        let mut orphan = Message {
            role: Role::User,
            content: vec![tool_result("orphan"), image.clone()],
            ..Default::default()
        };
        orphan.content.push(ContentBlock::Text {
            text: "keep text".into(),
        });
        let chat_image = Message {
            role: Role::User,
            content: vec![image],
            ..Default::default()
        };
        let mut history = History::new(vec![orphan, chat_image]);
        summarize_history(&provider, &mut history, 0, None).await;

        let requests = provider.requests.lock().unwrap();
        let request = &requests[0];
        assert!(
            !request
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| matches!(
                    block,
                    ContentBlock::ToolResult { .. } | ContentBlock::Image { .. }
                ))
        );
        assert!(
            request
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| matches!(block, ContentBlock::Text { text } if text == "keep text"))
        );
        assert!(request.iter().flat_map(|message| &message.content).any(
            |block| matches!(block, ContentBlock::Text { text } if text == IMAGE_PLACEHOLDER)
        ));
    }

    #[test_case(159_999, 0,       0,       0,      200_000, false ; "below_threshold")]
    #[test_case(160_000, 0,       0,       0,      200_000, true  ; "at_threshold")]
    #[test_case(100,     0,       0,       0,      100,     true  ; "tiny_context_window")]
    #[test_case(5_000,   165_000, 10_000,  0,      200_000, true  ; "cached_tokens_count_toward_overflow")]
    #[test_case(100_000, 0,       0,       80_000, 200_000, true  ; "output_tokens_count_toward_overflow")]
    #[test_case(262_144, 0,       0,       0,      262_144, true  ; "equal_context_and_max_output")]
    #[test_case(51_199,  0,       0,       0,      64_000,  false ; "small_window_below_scaled_threshold")]
    #[test_case(51_200,  0,       0,       0,      64_000,  true  ; "small_window_at_scaled_threshold")]
    // The output floor alone is the whole window here, so without a ceiling on
    // the reservation every one of these would overflow on an empty transcript.
    #[test_case(2_047,   0,       0,       0,      4_096,   false ; "llama_cpp_default_window_is_usable")]
    #[test_case(2_048,   0,       0,       0,      4_096,   true  ; "llama_cpp_default_window_still_compacts")]
    #[test_case(0,       0,       0,       0,      1_024,   false ; "an_empty_transcript_never_overflows")]
    fn overflow_detection(
        input: u64,
        cache_read: u64,
        cache_creation: u64,
        output: u64,
        ctx_window: u32,
        expected: bool,
    ) {
        let model = small_context_model(ctx_window);
        let usage = TokenUsage {
            input,
            output,
            cache_read,
            cache_creation,
            ..Default::default()
        };
        assert_eq!(
            is_overflow(usage.context_tokens(), &model, &AgentConfig::default()),
            expected
        );
    }

    #[test_case(CompactionBuffer::Tokens(10_000), 53_999, false ; "explicit_tokens_below")]
    #[test_case(CompactionBuffer::Tokens(10_000), 54_000, true  ; "explicit_tokens_honored")]
    #[test_case(CompactionBuffer::Percent(50),    32_000, true  ; "explicit_percent_at_threshold")]
    // A buffer under the output floor cannot leave a turn room to answer.
    #[test_case(CompactionBuffer::Tokens(1_000),  60_000, true  ; "buffer_below_the_output_floor_is_raised")]
    fn overflow_with_explicit_buffer(buffer: CompactionBuffer, input: u64, expected: bool) {
        let model = small_context_model(64_000);
        let config = AgentConfig {
            compaction_buffer: buffer,
            ..AgentConfig::default()
        };
        assert_eq!(is_overflow(input, &model, &config), expected);
    }

    #[test]
    fn strip_images_replaces_with_placeholder() {
        use maki_providers::{ImageMediaType, ImageSource};
        use std::sync::Arc;
        let source = ImageSource::new(ImageMediaType::Png, Arc::from("abc"));
        let mut messages = vec![Message::user_with_images("hello".into(), vec![source])];
        strip_images(&mut messages);
        assert_eq!(messages[0].content.len(), 2);
        assert!(
            matches!(&messages[0].content[0], ContentBlock::Text { text } if text == IMAGE_PLACEHOLDER)
        );
        assert!(matches!(&messages[0].content[1], ContentBlock::Text { text } if text == "hello"));
    }

    #[test]
    fn strip_thinking_removes_thinking_blocks() {
        let mut messages = vec![Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thinking {
                    thinking: "hmm".into(),
                    signature: Some("sig".into()),
                    reasoning_id: None,
                    progress_update: false,
                },
                ContentBlock::Text {
                    text: "hello".into(),
                },
                ContentBlock::RedactedThinking {
                    data: "opaque".into(),
                },
            ],
            ..Default::default()
        }];
        strip_thinking(&mut messages);
        assert_eq!(messages[0].content.len(), 1);
        assert!(matches!(&messages[0].content[0], ContentBlock::Text { text } if text == "hello"));
    }

    #[test_case(OLD_RESULT.len() + NEW_RESULT.len(), &[OLD_RESULT, NEW_RESULT] ; "whole_tail_fits")]
    #[test_case(NEW_RESULT.len(), &[TOOL_RESULT_PLACEHOLDER, NEW_RESULT] ; "only_newest_fits")]
    #[test_case(NEW_RESULT.len() - 1, &[OLD_RESULT, TOOL_RESULT_PLACEHOLDER] ; "oversized_newest_spares_the_older_ones")]
    fn collapse_tool_results_budgets_the_tail(budget: usize, expected: &[&str]) {
        let mut messages = vec![Message {
            role: Role::User,
            content: vec![
                ContentBlock::tool_result("t1", OLD_RESULT, false),
                ContentBlock::tool_result("t2", NEW_RESULT, false),
                ContentBlock::Text {
                    text: KEPT_TEXT.into(),
                },
            ],
            ..Default::default()
        }];
        collapse_tool_results(&mut messages, budget);

        for (block, expected) in messages[0].content.iter().zip(expected) {
            assert!(
                matches!(block, ContentBlock::ToolResult { content, .. } if content == expected)
            );
        }
        assert!(
            matches!(&messages[0].content[2], ContentBlock::Text { text } if text == KEPT_TEXT)
        );
    }

    fn tool_use(id: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::tool_use(id, "bash", serde_json::json!({}))],
            ..Default::default()
        }
    }

    fn tool_result(id: &str) -> ContentBlock {
        ContentBlock::tool_result(id, "output", false)
    }

    #[track_caller]
    fn assert_tool_results_have_calls(messages: &[Message]) {
        for (index, message) in messages.iter().enumerate() {
            for block in &message.content {
                let ContentBlock::ToolResult { tool_use_id, .. } = block else {
                    continue;
                };
                assert!(matches!(message.role, Role::User));
                assert!(index > 0);
                assert!(
                    messages[index - 1]
                        .tool_uses()
                        .any(|(id, _, _)| id == tool_use_id)
                );
            }
        }
    }

    #[tokio::test]
    async fn compact_history_retries_without_reproduced_orphan() {
        const TOOL_USE_ID: &str = "call_dMZDTpEfz2JxMvFbqFHua1Zy";

        let provider = MockProvider::new(vec![
            Err(overflow_error()),
            Err(overflow_error()),
            Ok(text_response(StopReason::EndTurn)),
        ]);
        let mut history = History::new(vec![
            Message::user("request".into()),
            tool_use(TOOL_USE_ID),
            Message {
                role: Role::User,
                content: vec![tool_result(TOOL_USE_ID)],
                ..Default::default()
            },
            Message::user("prompt".into()),
        ]);
        summarize_history(&provider, &mut history, 0, None).await;

        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert!(requests[0]
            .iter()
            .flat_map(|message| &message.content)
            .any(|block| matches!(block, ContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == TOOL_USE_ID)));
        // Attempt 1 only collapses the result, attempt 2 drops the round.
        assert!(requests[1]
            .iter()
            .flat_map(|message| &message.content)
            .any(|block| matches!(block, ContentBlock::ToolResult { content, .. } if content == TOOL_RESULT_PLACEHOLDER)));
        assert!(
            !requests[2]
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| matches!(block, ContentBlock::ToolResult { .. }))
        );
    }

    const NO_COLLAPSE_MSG: &str =
        "with no tool result to collapse the retry must prune instead of resending";

    /// A summary cut at a budget the window squeezed did not fit, like an
    /// overflow, and is cured the same way, even compacting for an overflow.
    /// Cut at the full budget it is asked for a shorter one instead, see
    /// `a_cut_summary_lands_unless_manual`.
    #[test_case(|| Err(overflow_error()), None ; "overflow")]
    #[test_case(|| Ok(text_response(StopReason::MaxTokens)), Some(SUMMARY_OUTPUT_BUDGET) ; "truncated_under_a_squeezed_budget")]
    #[tokio::test]
    async fn compact_history_prunes_when_there_is_nothing_to_collapse(
        first: fn() -> Result<StreamResponse, AgentError>,
        summary_window: Option<u32>,
    ) {
        let provider = MockProvider::new(vec![first(), Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(vec![
            Message::user("first".into()),
            Message::user("second".into()),
        ]);
        let session_model = default_model();
        let summary_model = summary_window.map_or_else(default_model, small_context_model);
        compact_head(
            &provider,
            &summary_model,
            &provider,
            &mut history,
            &session_model,
            None,
            CompactReason::Overflow,
            0,
            &RunLedger::default(),
        )
        .await
        .unwrap();

        let requests = provider.requests.lock().unwrap();
        assert!(requests[1].len() < requests[0].len(), "{NO_COLLAPSE_MSG}");
    }

    /// OpenCode Go rejects requests without `x-opencode-session`, so the
    /// summariser must ride the conversation's id like every other turn.
    #[tokio::test]
    async fn compact_history_sends_the_conversations_session_id() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(vec![Message::user("work".into())]);
        let session = SessionRef::generate();
        summarize_history(&provider, &mut history, 0, Some(&session)).await;

        let sessions = provider.sessions.lock().unwrap();
        assert_eq!(sessions[0].as_deref(), Some(session.as_str()));
    }

    const CARRIED: &str = "answer this next";
    const CARRY_UNSENT_MSG: &str = "carried input is not the summariser's to read";
    const CARRY_KEPT_MSG: &str = "carried input must outlive the summary verbatim";

    #[tokio::test]
    async fn compact_history_carries_the_tail_past_the_summary() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(vec![
            Message::user("first".into()),
            Message::user(CARRIED.into()),
        ]);
        summarize_history(&provider, &mut history, 1, None).await;

        let carried = |messages: &[Message]| {
            messages
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| matches!(block, ContentBlock::Text { text } if text == CARRIED))
        };
        assert!(
            !carried(&provider.requests.lock().unwrap()[0]),
            "{CARRY_UNSENT_MSG}"
        );
        assert!(carried(history.as_slice()), "{CARRY_KEPT_MSG}");
    }

    #[tokio::test]
    async fn compaction_keeps_observation_before_dependent_reply() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(vec![
            Message::observation("[monitor] build failed".into()),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: "I will fix it".into(),
                }],
                ..Default::default()
            },
        ]);
        summarize_history(&provider, &mut history, 0, None).await;

        let requests = provider.requests.lock().unwrap();
        assert!(requests[0][0].is_observation());
        assert!(matches!(requests[0][1].role, Role::Assistant));
    }

    #[test]
    fn truncate_oldest_round_preserves_text_beside_orphan() {
        let mut messages = vec![
            Message::user("request".into()),
            tool_use("expected"),
            Message {
                role: Role::User,
                content: vec![
                    tool_result("mismatched"),
                    ContentBlock::Text {
                        text: "keep me".into(),
                    },
                ],
                ..Default::default()
            },
            Message::user("prompt".into()),
        ];

        truncate_oldest_round(&mut messages);
        assert_tool_results_have_calls(&messages);

        assert_eq!(messages.len(), 2);
        assert!(
            matches!(&messages[0].content[..], [ContentBlock::Text { text }] if text == "keep me")
        );
        assert_tool_results_have_calls(&messages);
    }

    #[test]
    fn truncate_oldest_round_removes_single_user_message() {
        let mut messages = vec![
            Message::user("first".into()),
            Message::user("second".into()),
        ];
        truncate_oldest_round(&mut messages);
        assert_tool_results_have_calls(&messages);
        assert_eq!(messages.len(), 1);
        assert!(matches!(&messages[0].content[0], ContentBlock::Text { text } if text == "second"));
    }

    #[test]
    fn truncate_oldest_round_removes_assistant_tool_pair() {
        let mut messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::tool_use("t1", "bash", serde_json::json!({}))],
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::tool_result("t1", "output", false)],
                ..Default::default()
            },
            Message::user("keep me".into()),
        ];
        truncate_oldest_round(&mut messages);
        assert_tool_results_have_calls(&messages);
        assert_eq!(messages.len(), 1);
        assert!(
            matches!(&messages[0].content[0], ContentBlock::Text { text } if text == "keep me")
        );
    }

    #[test]
    fn truncate_oldest_round_removes_assistant_without_matching_tool_result() {
        let mut messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::tool_use("t1", "bash", serde_json::json!({}))],
                ..Default::default()
            },
            Message::user("no tool result".into()),
        ];
        truncate_oldest_round(&mut messages);
        assert_tool_results_have_calls(&messages);
        assert_eq!(messages.len(), 1);
        assert!(
            matches!(&messages[0].content[0], ContentBlock::Text { text } if text == "no tool result")
        );
    }

    #[test]
    fn truncate_oldest_round_noop_on_single_message() {
        let mut messages = vec![Message::user("only".into())];
        truncate_oldest_round(&mut messages);
        assert_tool_results_have_calls(&messages);
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn truncate_oldest_round_removes_plain_assistant() {
        let mut messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: "reply".into(),
                }],
                ..Default::default()
            },
            Message::user("keep me".into()),
        ];
        truncate_oldest_round(&mut messages);
        assert_tool_results_have_calls(&messages);
        assert_eq!(messages.len(), 1);
        assert!(
            matches!(&messages[0].content[0], ContentBlock::Text { text } if text == "keep me")
        );
    }

    #[test]
    fn truncate_oldest_round_consecutive_assistants_drains_until_user() {
        // [User, Assistant(no tools), Assistant(tools), User(results)] drains 2,
        // leaving Assistant-first — keep draining until first is User.
        let mut messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: "plain reply".into(),
                }],
                ..Default::default()
            },
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::tool_use("t1", "bash", serde_json::json!({}))],
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::tool_result("t1", "output", false)],
                ..Default::default()
            },
            Message::user("keep me".into()),
        ];
        truncate_oldest_round(&mut messages);
        assert_tool_results_have_calls(&messages);
        assert_eq!(messages.len(), 1);
        assert!(
            matches!(&messages[0].content[..], [ContentBlock::Text { text }] if text == "keep me")
        );
    }
}
