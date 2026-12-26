use std::env;
use std::io;
use std::slice;
use std::sync::Arc;
use std::time::{Duration, Instant};

use maki_config::AgentConfig;
use maki_providers::provider::Provider;
use maki_providers::retry::RetryPolicy;
use maki_providers::{
    CompactionMark, ContentBlock, ContextGauge, IMAGE_PLACEHOLDER, Message, Model, RequestOptions,
    Role, StopReason, estimate_message_tokens, estimate_prompt_tokens,
};
use maki_storage::id::SessionRef;
use serde_json::Value;
use tracing::{info, warn};

use super::frame::{NewFrame, RunContextBuilder, new_frame};
pub(super) use super::history::strip_thinking;
use super::history::{
    History, SentPrefix, UNAVAILABLE_RESULT, close_dangling_tool_calls, is_bound,
    remove_orphaned_tool_results, stamp_new,
};
use super::history_sink::{ContextRewriteItem, HistoryOp};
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

pub(super) const CONTINUE_AFTER_COMPACT: &str = "Context was automatically compacted mid-run; the user did not pause or send a new message. Continue executing immediately from where you left off without recapping or asking for confirmation. Only stop and ask the user if you are genuinely blocked by an unresolvable ambiguity or missing external input. If the summary contains a todo list, restore it with todo_write and keep it updated. If you learned important project context during this session, consider saving it to memory before it's lost.";
const BUDGET_EXHAUSTED: &str = "Branch summary exceeded the run budget";
const SUMMARY_QUESTION: &str = "What did we do so far?";
const FORK_TEXT_ONLY: &str = "Reply with text only and call no tools. They are listed only so this request shares the session's prompt cache.";
const TOOL_RESULT_PLACEHOLDER: &str = "[tool result]";
/// How much of the newest tool output survives a compaction verbatim. This
/// used to be a count, which kept three huge results and threw away thirty
/// cheap ones, so one giant MCP dump could sit in the protected tail and blow
/// the window on every retry.
pub(super) const RECENT_TOOL_RESULT_BUDGET: usize = 64 * 1024;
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
/// Ceiling on the kept tail, as a share of `usable`. A tail that eats the room
/// on a small window keeps the next prompt over the threshold, so every turn
/// reads as a new compaction.
const MAX_TAIL_PERCENT: u32 = 25;
/// The synthetic user message between the summary and an assistant-led tail,
/// keeping the roles alternating after the head's assistant message.
const TAIL_BRIDGE: &str = "Here are the most recent messages, kept verbatim:";
/// Overflow pruning and the empty and cut summary retries share this budget.
const MAX_SUMMARY_ATTEMPTS: u32 = 3;
const SHORTER_SUMMARY: &str = "\n\nYour last summary ran past its output limit. Write a shorter one and keep where the work stands now.";
const TEXT_ONLY_SUMMARY: &str = "You called a tool. Tool calls are not allowed here. Respond with a text summary only, no tool calls.";
const TOOL_CALL_REFUSED: &str = "Error: tool calls are not allowed in a summary request.";

/// What a summary request offers the model: nothing, so it can only write.
pub(super) static NO_TOOLS: Value = Value::Array(Vec::new());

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
    reason: CompactReason,
    result: Summary,
    summarized: usize,
    /// The last `carry_len` messages are input no turn has answered yet.
    carry_len: usize,
    duration: Duration,
}

pub(super) enum After {
    Run,
    Idle,
}

pub(super) struct Landed {
    /// Messages ahead of the kept tail and the carried input: the result,
    /// then the post-compaction instructions. A rollback goes back this far.
    pub lead: usize,
    /// Where input no turn has answered starts: past the kept tail, which
    /// the next request puts in front of the model, so a later compaction
    /// may summarize it. The carried input ahead of it stays carried until
    /// a turn answers it.
    pub carry_from: usize,
    pub done: AgentEvent,
}

/// The index where a verbatim tail may begin: walk backwards from the newest
/// message until `keep` tokens are covered, then snap forward to the first
/// message that can open the kept region. The message that pushes the walk
/// past `keep` is left out, so one large message cannot make the tail
/// outgrow the budget. A `keep` of 0, a budget over the whole transcript, or
/// a window with no seam leaves no tail and keeps the old behavior.
fn recent_cut(transcript: &[Message], keep: u32) -> usize {
    if keep == 0 {
        return transcript.len();
    }
    let mut spent: u32 = 0;
    let mut walked = transcript.len();
    for (at, message) in transcript.iter().enumerate().rev() {
        spent = spent.saturating_add(estimate_message_tokens(slice::from_ref(message)));
        walked = at;
        if spent >= keep {
            break;
        }
    }
    // A tail covering the whole transcript would only add a summary on top of
    // the history it summarizes.
    if walked == 0 {
        return transcript.len();
    }
    // The crossing message can be far larger than the room the walk had
    // left. When it pushed the walk past `keep`, the search starts after it,
    // so the tail stays under the budget.
    let from = if spent > keep { walked + 1 } else { walked };
    // A window of nothing but tool results has no seam and keeps no tail.
    (from..transcript.len())
        .find(|&at| opens_segment(&transcript[at]))
        .unwrap_or(transcript.len())
}

/// Whether a message can open the kept region: any message but a tool result
/// or host bookkeeping. A result at the seam would lose its call to the
/// summary, and an assistant message is fine because the head's bridge restores
/// the alternation. Context updates are dropped from the carried part anyway,
/// and a synthetic nudge at the seam would open the tail with it.
fn opens_segment(message: &Message) -> bool {
    !message.is_context_update()
        && message.display_text.as_deref() != Some("")
        && !message
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::ToolResult { .. }))
}

/// The tail budget for this compaction: none on an overflow, which must dig the
/// session out, and never more than a share of the room, so a small window does
/// not keep a tail that eats it.
fn tail_budget(reason: CompactReason, usable: u32, config: &AgentConfig) -> u32 {
    if reason == CompactReason::Overflow {
        return 0;
    }
    config
        .compaction_keep_recent
        .min(percent_of(usable, MAX_TAIL_PERCENT))
}

/// Summarize the head of `history` without changing it. [`land`] installs the result.
///
/// The tail held out of the summary is the newer of two protections: the last
/// `carry_len` messages, so input no turn has answered yet survives verbatim,
/// and the recent window `config.compaction_keep_recent` covers, so the model
/// keeps the last messages for context.
pub(super) async fn compact_history(
    summarizer: &Summarizer<'_>,
    history: &History,
    trigger: &CompactTrigger,
    carry_len: usize,
    config: &AgentConfig,
) -> Result<Compacted, AgentError> {
    if let Some(sink) = history.sink() {
        summarizer
            .cancel
            .race(sink.flush())
            .await
            .map_err(|_| AgentError::Cancelled)?
            .map_err(|message| AgentError::Io(io::Error::other(message)))?;
    }
    let started = Instant::now();
    summarizer.event_tx.send(AgentEvent::CompactionStarted)?;
    let keep = tail_budget(
        trigger.reason(),
        usable(summarizer.session_model, config),
        config,
    );
    let summarized =
        recent_cut(history.as_slice(), keep).min(history.len().saturating_sub(carry_len));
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
        reason: trigger.reason(),
        result,
        summarized,
        carry_len,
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
        reason,
        result,
        summarized,
        carry_len,
        duration,
    } = compacted;
    let (mut messages, mut item_origins, lead, carry_from) = rebuild_history_with_origins(
        result.messages,
        history.as_slice(),
        summarized,
        carry_len,
        config.post_compaction_instructions.as_deref(),
    );
    // An unanswered prompt says what to do next better than the generic nudge.
    if matches!(after, After::Run) && messages.len() == carry_from {
        messages.push(stamp_new(Message::synthetic(CONTINUE_AFTER_COMPACT.into())));
        item_origins.push((None, false));
    }
    // `restart_for_compaction` unbinds thinking signatures; mark any affected
    // item as transformed so `V4SessionLane` stores the unbound payload instead
    // of pointing to the original signed message via `Existing`.
    for (msg, (_, unchanged)) in messages.iter().zip(item_origins.iter_mut()) {
        if *unchanged && msg.content.iter().any(is_bound) {
            *unchanged = false;
        }
    }
    let context_size_before = gauge.size().max(result.input_tokens);
    history.restart_for_compaction(messages, frame);
    // The measurement the gauge holds describes the transcript that was just
    // summarized away, so what is left is all it may count.
    if let Some((system, tools)) = history.request_prefix() {
        gauge.reset(history.as_slice(), system, tools);
    }
    if let (Some(sink), Some(frame)) = (history.sink(), history.frame()) {
        let all_items: Vec<ContextRewriteItem> = history
            .as_slice()
            .iter()
            .zip(item_origins)
            .map(|(msg, (origin_index, unchanged))| ContextRewriteItem {
                origin_index,
                unchanged,
                message: msg.clone(),
            })
            .collect();
        let split = lead.min(all_items.len());
        let mut head = all_items;
        let tail = head.split_off(split);
        sink.emit(HistoryOp::Compaction {
            reason,
            frame: Arc::clone(frame),
            head,
            tail,
            carry_from,
            lead,
            tokens_before: context_size_before,
            tokens_after: gauge.size(),
        });
    }
    if let Some(mailbox) = mailbox {
        mailbox.settle_compact();
    }
    Landed {
        lead,
        carry_from,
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
    /// A preview must not silently prune earlier chunks to recover from overflow.
    Branch { model: &'a Model },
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
    pub(super) async fn branch_summary(
        &self,
        messages: &mut Vec<Message>,
        output_budget: u32,
    ) -> Result<String, AgentError> {
        // Planned output has a floor that may exceed the next merge's input budget.
        let mut model = self.model.clone();
        model.max_output_tokens = Some(
            output_budget
                .max(1)
                .min(model.max_output_tokens.unwrap_or(u32::MAX)),
        );
        self.request(&Route::Branch { model: &model }, messages)
            .await
            .map(|result| result.summary)
    }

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
        let summary_route = !matches!(route, Route::Fork(_));
        let lands_cut = matches!(
            route,
            Route::Summary {
                lands_cut: true,
                ..
            }
        );
        let mut retried_empty = false;
        let mut retried_cut = false;
        let mut retried_called = false;
        let mut called_tool_message: Option<Message> = None;
        let mut attempt = 0;

        loop {
            if matches!(route, Route::Branch { .. }) && self.ledger.exhausted() {
                return Err(AgentError::Config {
                    message: BUDGET_EXHAUSTED.into(),
                });
            }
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
                    let billed = model.billed_cost(&usage, opts.fast);
                    self.ledger.record(
                        &model.spec(),
                        usage,
                        billed,
                        model.subsidised_list_cost(&usage, opts.fast),
                    );
                    self.ledger
                        .add(usage, billed, model.list_cost(&usage, opts.fast));
                    if answered.response.message.has_tool_calls() {
                        called_tool_message = Some(answered.response.message.clone());
                    }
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
                SummaryFault::NoRoom(_) if matches!(route, Route::Summary { .. }) && can_retry => {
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
                SummaryFault::CalledTools if summary_route && can_retry && !retried_called => {
                    retried_called = true;
                    warn!(attempt, model = %model.id, "compaction summary contained a tool call, retrying with the call shown and a text-only instruction");
                    if let Some(msg) = called_tool_message.take() {
                        // Get the summary prompt text before pushing the model's
                        // response, since last() would then be the assistant message.
                        let prompt_text = messages
                            .last()
                            .and_then(|m| m.user_text())
                            .unwrap_or_default()
                            .to_owned();
                        let tool_results: Vec<ContentBlock> = msg
                            .content
                            .iter()
                            .filter_map(|b| match b {
                                ContentBlock::ToolUse { id, .. } => Some(
                                    ContentBlock::tool_result(id.clone(), TOOL_CALL_REFUSED, true),
                                ),
                                _ => None,
                            })
                            .collect();
                        messages.push(msg);
                        let mut content = tool_results;
                        content.push(ContentBlock::Text {
                            text: format!("{prompt_text}\n\n{TEXT_ONLY_SUMMARY}"),
                        });
                        messages.push(Message {
                            role: Role::User,
                            content,
                            ..Default::default()
                        });
                    }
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
            Route::Branch { .. } | Route::Summary { .. } => StreamRequest {
                provider: self.provider,
                model: if let Route::Branch { model } = route {
                    model
                } else {
                    self.model
                },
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
pub(super) fn pair_tool_calls(messages: &mut Vec<Message>) {
    remove_orphaned_tool_results(messages);
    close_dangling_tool_calls(messages, UNAVAILABLE_RESULT);
}

/// Rebuild the transcript after a compaction: the result, its last message
/// marked as the head it wrote, then the tail that was not summarized, which
/// carries no mark. Returns the new list, the length of its head, and where
/// the input no turn has answered starts. Context updates are
/// dropped here, as [`History::restart`] would, so the counts hold. A cut
/// may split a tool call from its result. No provider takes that, so
/// the head is paired before it lands. A tail that opens with an assistant
/// message gets a synthetic user bridge between it and the head, so the
/// roles alternate.
///
/// The head carries the first kept message's stamp, not "now". It is followed
/// by the carried tail, whose stamps predate the summary call that just
/// returned. Stamping the head now would run the transcript's clock backwards
/// at the join, and a timing reader would see a negative gap. The compaction
/// call's own wall time then falls to the first carried message instead.
#[cfg(test)]
fn rebuild_history(
    result: Vec<Message>,
    history: &[Message],
    summarized: usize,
    carry_len: usize,
    post_compaction_instructions: Option<&str>,
) -> (Vec<Message>, usize, usize) {
    let (msgs, _origins, lead, carry_from) = rebuild_history_with_origins(
        result,
        history,
        summarized,
        carry_len,
        post_compaction_instructions,
    );
    (msgs, lead, carry_from)
}

/// Pair tool calls while preserving each message's exact `(origin_index, unchanged)`
/// metadata. Any message whose content blocks are stripped is marked `unchanged = false`,
/// any message dropped whole has its metadata dropped too, and any synthetic closing
/// tool-result message appended at the end gets `(None, false)`.
fn pair_tracked_tool_calls(tracked: &mut Vec<(Message, Option<usize>, bool)>) {
    let mut i = 0;
    while i < tracked.len() {
        if !matches!(tracked[i].0.role, Role::User) {
            i += 1;
            continue;
        }
        let valid_ids: Vec<String> = if i > 0 && matches!(tracked[i - 1].0.role, Role::Assistant) {
            tracked[i - 1]
                .0
                .tool_uses()
                .map(|(id, _, _)| id.to_owned())
                .collect()
        } else {
            Vec::new()
        };
        let content_len = tracked[i].0.content.len();
        let mut had_results = false;
        let mut kept_results = false;
        tracked[i].0.content.retain(|b| match b {
            ContentBlock::ToolResult { tool_use_id, .. } => {
                had_results = true;
                let keep = valid_ids.iter().any(|id| id == tool_use_id);
                kept_results |= keep;
                keep
            }
            _ => true,
        });
        if had_results && !kept_results {
            tracked[i]
                .0
                .content
                .retain(|b| !matches!(b, ContentBlock::Image { .. }));
        }
        if tracked[i].0.content.len() != content_len {
            tracked[i].2 = false;
        }
        if tracked[i].0.content.is_empty() {
            tracked.remove(i);
        } else {
            i += 1;
        }
    }

    let mut plain: Vec<Message> = tracked.iter().map(|(m, _, _)| m.clone()).collect();
    let before = plain.len();
    close_dangling_tool_calls(&mut plain, UNAVAILABLE_RESULT);
    for added in plain.into_iter().skip(before) {
        tracked.push((added, None, false));
    }
}

type RebuiltHistory = (Vec<Message>, Vec<(Option<usize>, bool)>, usize, usize);

fn rebuild_history_with_origins(
    mut result: Vec<Message>,
    history: &[Message],
    summarized: usize,
    carry_len: usize,
    post_compaction_instructions: Option<&str>,
) -> RebuiltHistory {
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
    // The carried part gets the same pairing as the head. Track each kept
    // message's exact pre-compaction index and whether it remained unmodified.
    let mut carried: Vec<(Message, Option<usize>, bool)> = history[summarized..]
        .iter()
        .enumerate()
        .filter(|(_, m)| !m.is_context_update())
        .map(|(offset, msg)| {
            let origin_idx = summarized + offset;
            let had_mark = msg.compaction.is_some();
            (
                Message {
                    compaction: None,
                    ..msg.clone()
                },
                Some(origin_idx),
                !had_mark,
            )
        })
        .collect();
    pair_tracked_tool_calls(&mut carried);
    // The head ends with the summary's assistant message, so an assistant-led
    // tail needs a user message between the two. The bridge is part of the
    // head, so the next compaction summarizes it away.
    let needs_bridge = new_history
        .last()
        .is_some_and(|last| matches!(last.role, Role::Assistant))
        && carried
            .first()
            .is_some_and(|(first, _, _)| matches!(first.role, Role::Assistant));
    if needs_bridge {
        new_history.push(stamp(Message::synthetic(TAIL_BRIDGE.to_owned())));
    }
    let lead = new_history.len();
    let mut origins: Vec<(Option<usize>, bool)> = vec![(None, false); lead];
    // The kept tail is in front of the model by the next request, so a later
    // compaction may summarize it. The carried input is not: no turn has
    // answered it yet, so it stays carried, and it is the last `carry_len`
    // messages of the old transcript. The count follows the same filter that
    // built the carried part, so dropped context updates do not shift the
    // boundary.
    let unanswered_from = history.len().saturating_sub(carry_len);
    let unanswered = history[unanswered_from..]
        .iter()
        .filter(|m| !m.is_context_update())
        .count();
    let carry_from = lead + carried.len().saturating_sub(unanswered);
    for (msg, origin, unchanged) in carried {
        new_history.push(msg);
        origins.push((origin, unchanged));
    }
    (new_history, origins, lead, carry_from)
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
        duration_ms,
        ttft_ms,
        ..
    } = answered;
    if response.stop_reason == Some(StopReason::Refusal) {
        // As in a turn, what came before the refusal is void.
        response.message.content.clear();
    }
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
            duration_ms,
            ttft_ms,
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

pub(super) fn strip_images(messages: &mut [Message]) {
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
pub(super) fn collapse_tool_results(messages: &mut [Message], mut budget: usize) -> bool {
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

    use arc_swap::ArcSwap;
    use maki_providers::model::FastSupport;
    use maki_providers::provider::{BoxFuture, Provider};
    use maki_providers::{
        ContentBlock, FastPricing, Message, Model, ModelInfo, ModelPricing, ProviderEvent,
        RequestOptions, Role, StopReason, StreamResponse, ThinkingConfig, TokenUsage,
    };
    use maki_storage::id::{MakiId, SessionRef};
    use maki_storage::sessions::{SealedBy, SessionClaim};
    use maki_storage::usage::{UsageLog, usage_scan};
    use serde_json::{Value, json};
    use tempfile::TempDir;
    use test_case::test_case;
    use tokio::sync::mpsc::UnboundedSender;
    use tokio::sync::mpsc::unbounded_channel;

    use super::*;
    use crate::agent::frame::{RunContext, fit_frame};
    use crate::agent::testing::{default_model, text_response};
    use crate::cancel::CancelToken;
    use crate::session::StoredSession;
    use crate::tools::RequestTools;
    use crate::{
        AgentConfig, BranchSummaryPath, BranchSummaryRequest, BranchSummaryScope, HistorySink,
        generate_branch_summary,
    };
    use maki_config::CompactionBuffer;

    const FLUSH_FAILURE: &str = "writer failed";
    const EXPERIMENT_A: &str = "experiment A passed";
    const EXPERIMENT_B: &str = "experiment B failed";
    const BRANCH_WINDOW: u32 = 4096;
    const LARGE_TURN_BYTES: usize = 5600;

    #[test_case(true ; "durable")]
    #[test_case(false ; "failed_flush")]
    #[tokio::test]
    async fn compaction_requires_a_durable_prefix(durable: bool) {
        let (tx, mut rx) = unbounded_channel();
        let provider = MockProvider::new(vec![scripted(&Reply::Summary)]);
        let mut history =
            History::new(vec![Message::user(KEPT_TEXT.into())]).with_sink(HistorySink::new(tx));
        let gauge = &mut ContextGauge::default();
        let config = &AgentConfig::default();
        let cancel = &CancelToken::none();
        let (result, ()) = tokio::join!(
            summarize(&provider, &mut history, gauge, config, None, cancel),
            async {
                let Some(HistoryOp::Flush(ack)) = rx.recv().await else {
                    panic!()
                };
                assert!(provider.requests.lock().unwrap().is_empty());
                ack.send(if durable {
                    Ok(())
                } else {
                    Err(FLUSH_FAILURE.into())
                })
                .unwrap();
            }
        );
        if !durable {
            assert_eq!(result.unwrap_err().to_string(), FLUSH_FAILURE);
            assert!(provider.requests.lock().unwrap().is_empty());
            assert!(rx.try_recv().is_err());
            return;
        }
        result.unwrap();
        let HistoryOp::Compaction {
            head,
            tail,
            lead,
            frame,
            reason,
            tokens_after,
            ..
        } = rx.try_recv().unwrap()
        else {
            panic!()
        };
        assert_eq!(reason, CompactReason::Manual);
        assert_eq!(tokens_after, gauge.size());
        assert_eq!(history.frame(), Some(&frame));
        let head_msgs: Vec<Message> = head.into_iter().map(|item| item.message).collect();
        let tail_msgs: Vec<Message> = tail.into_iter().map(|item| item.message).collect();
        assert_eq!(head_msgs, history.as_slice()[..lead]);
        assert_eq!(tail_msgs, history.as_slice()[lead..]);
    }

    #[test_case(true ; "separate_siblings")]
    #[test_case(false ; "oversized_path")]
    #[tokio::test]
    async fn branch_summary_isolates_chunks_and_bills_retries(subtree: bool) {
        let provider = MockProvider::new(
            [Reply::Empty, Reply::Summary, Reply::Summary, Reply::Summary]
                .iter()
                .map(scripted)
                .collect(),
        );
        let model = small_context_model(BRANCH_WINDOW);
        let config = AgentConfig::default();
        let ledger = Arc::new(RunLedger::default());
        let path = |branch_id, label: &str| BranchSummaryPath {
            branch_id,
            label: Some(label.into()),
            messages: vec![Message::user(label.into())],
        };
        let scope = if subtree {
            BranchSummaryScope::Subtree {
                lca: 1,
                branches: vec![path(2, EXPERIMENT_A), path(3, EXPERIMENT_B)],
            }
        } else {
            BranchSummaryScope::SinceLca { from: 4, lca: 1 }
        };
        let messages = if subtree {
            Vec::new()
        } else {
            vec![
                Message::user("a".repeat(LARGE_TURN_BYTES)),
                tool_use(CUT_ID),
                Message {
                    role: Role::User,
                    content: vec![tool_result(CUT_ID)],
                    ..Default::default()
                },
                Message::user("b".repeat(LARGE_TURN_BYTES)),
            ]
        };
        let request = BranchSummaryRequest {
            scope,
            messages,
            source_tip: 4,
            destination: 5,
            custom_instructions: Some(REQUEST_EXTRA.into()),
        };
        let draft = generate_branch_summary(
            request,
            &provider,
            &model,
            &config,
            &CancelToken::none(),
            RetryPolicy::default(),
            &ledger,
        )
        .await
        .unwrap();
        assert_eq!((draft.destination, draft.from_id, draft.lca_id), (5, 4, 1));
        assert_eq!(draft.usage.input, 4 * ATTEMPT_INPUT);
        assert_eq!(draft.usage, ledger.totals().usage);
        assert_eq!(draft.cost, ledger.totals().cost);
        assert!(
            provider
                .tools
                .lock()
                .unwrap()
                .iter()
                .all(|tools| *tools == NO_TOOLS)
        );
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 4);
        for request in requests.iter() {
            assert!(
                request
                    .last()
                    .unwrap()
                    .user_text()
                    .unwrap()
                    .contains(REQUEST_EXTRA)
            );
            assert_tool_results_have_calls(request);
            assert!(
                estimate_prompt_tokens(request, COMPACTION_SYSTEM, &NO_TOOLS)
                    <= usable(&model, &config)
            );
        }
        if subtree {
            assert!(contains_text(&requests[0], EXPERIMENT_A));
            assert!(!contains_text(&requests[0], EXPERIMENT_B));
            assert!(contains_text(&requests[2], EXPERIMENT_B));
            assert!(!contains_text(&requests[2], EXPERIMENT_A));
            for label in [EXPERIMENT_A, EXPERIMENT_B] {
                assert!(
                    requests[3]
                        .iter()
                        .any(|m| m.user_text().is_some_and(|text| text.contains(label)))
                );
            }
        } else {
            assert!(requests[0].iter().any(Message::has_tool_calls));
            assert!(!requests[2].iter().any(Message::has_tool_calls));
        }
    }

    #[test_case(true ; "cancelled_before_start")]
    #[test_case(false ; "failed_after_retry")]
    #[tokio::test]
    async fn branch_summary_failure_returns_no_draft(cancelled: bool) {
        let (trigger, cancel) = CancelToken::new();
        if cancelled {
            trigger.cancel();
        }
        let ledger = Arc::new(RunLedger::default());
        let provider = MockProvider::new(vec![scripted(&Reply::Empty), scripted(&Reply::Empty)]);
        let request = BranchSummaryRequest {
            scope: BranchSummaryScope::Range { start: 1, end: 2 },
            destination: 3,
            messages: vec![Message::user(KEPT_TEXT.into())],
            source_tip: 2,
            custom_instructions: None,
        };
        let result = generate_branch_summary(
            request,
            &provider,
            &default_model(),
            &AgentConfig::default(),
            &cancel,
            RetryPolicy::default(),
            &ledger,
        )
        .await;
        if cancelled {
            assert!(matches!(result, Err(AgentError::Cancelled)));
            assert!(provider.requests.lock().unwrap().is_empty());
        } else {
            assert!(matches!(result, Err(AgentError::EmptySummary)));
            assert_eq!(ledger.totals().usage.input, 2 * ATTEMPT_INPUT);
        }
    }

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
        let (rebuilt, lead, carry_from) = rebuild_history(result, &history, 1, 0, None);
        assert_eq!(lead, 2, "a prompt and its summary head the transcript");
        assert_eq!(rebuilt.len(), 2 + 2, "pair + the carried tail");
        // No carry was asked for, so the carry starts past everything kept.
        assert_eq!(carry_from, rebuilt.len(), "nothing is carried");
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
        let (rebuilt, lead, _carry_from) = rebuild_history(result, &carried, 0, 0, None);

        let head_end = &rebuilt[lead - 1];
        assert_eq!(head_end.compaction.as_ref().map(|m| m.len), Some(lead));
        assert!(!head_end.has_tool_calls(), "{rebuilt:?}");
        assert_tool_results_have_calls(&rebuilt);
    }

    const UNANSWERED: &str = "unanswered";

    /// The kept tail is in front of the model by the next request, so it
    /// leaves the carry. The input no turn has answered stays carried.
    #[test]
    fn rebuild_history_keeps_only_the_unanswered_part_carried() {
        let history = vec![
            Message::user("summarized".into()),
            Message::user("kept tail".into()),
            Message::user(UNANSWERED.into()),
        ];
        let result = vec![
            Message::user(SUMMARY_QUESTION.into()),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: "the summary".into(),
                }],
                ..Default::default()
            },
        ];
        // The cut kept the last two messages, but only the last one is input
        // no turn has answered.
        let (rebuilt, lead, carry_from) = rebuild_history(result, &history, 1, 1, None);

        assert_eq!(lead, 2);
        assert_eq!(
            rebuilt.len(),
            4,
            "the head, the tail and the unanswered input"
        );
        assert_eq!(carry_from, 3, "the carry resumes at the unanswered input");
        assert!(contains_text(&rebuilt[carry_from..], UNANSWERED));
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
    const LEDGER_PROJECT: &str = "/home/dev/maki";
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
        config: &AgentConfig,
    ) {
        let model = default_model();
        compact_head(
            provider,
            &model,
            provider,
            history,
            &model,
            session_id,
            config,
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
        config: &AgentConfig,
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
            config,
        )
        .await?;
        land(
            history,
            &mut ContextGauge::default(),
            frame,
            compacted,
            After::Idle,
            None,
            config,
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
        RefusedMidway,
        Summary,
        ToolCall,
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
            Reply::RefusedMidway => Ok(StreamResponse {
                usage,
                ..text_response(StopReason::Refusal)
            }),
            Reply::Summary => Ok(StreamResponse {
                usage,
                ..text_response(StopReason::EndTurn)
            }),
            Reply::ToolCall => Ok(StreamResponse {
                message: Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::Text {
                            text: "Let me compact this session.".into(),
                        },
                        ContentBlock::tool_use(
                            "tc_1",
                            "compact",
                            serde_json::json!({"instructions": "summarize"}),
                        ),
                    ],
                    ..Default::default()
                },
                usage,
                stop_reason: Some(StopReason::ToolUse),
                ..Default::default()
            }),
        }
    }

    /// Every attempt that came back is a paid request, so each reports its own
    /// turn and the `Done` usage sums them all.
    #[test_case(&[Reply::Empty, Reply::Summary], true ; "empty_then_summary")]
    #[test_case(&[Reply::Overflow, Reply::Empty, Reply::Summary], true ; "overflow_then_empty_then_summary")]
    #[test_case(&[Reply::Overflow, Reply::Overflow, Reply::Empty], false ; "no_retry_past_the_attempt_budget")]
    #[test_case(&[Reply::RefusedMidway, Reply::Summary], true ; "refused_midway_then_summary")]
    #[test_case(&[Reply::RefusedMidway, Reply::RefusedMidway], false ; "refused_midway_twice_fails")]
    #[test_case(&[Reply::ToolCall, Reply::Summary], true ; "tool_call_then_summary")]
    #[test_case(&[Reply::ToolCall, Reply::ToolCall], false ; "tool_call_twice_fails")]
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
        // When a tool call triggered a retry, the second request should show
        // the model's tool call followed by error results and a correction.
        if replies.iter().any(|r| matches!(r, Reply::ToolCall)) {
            let requests = provider.requests.lock().unwrap();
            if requests.len() > 1 {
                let second = &requests[1];
                let has_tool_call = second
                    .iter()
                    .any(|m| m.role == Role::Assistant && m.has_tool_calls());
                assert!(has_tool_call, "second request should include the tool call");
                let has_tool_result = second.iter().any(|m| {
                    m.content
                        .iter()
                        .any(|b| matches!(b, ContentBlock::ToolResult { .. }))
                });
                assert!(
                    has_tool_result,
                    "second request should include tool results"
                );
                let last = second.last().unwrap();
                assert_eq!(last.role, Role::User);
                let text = last
                    .content
                    .iter()
                    .find_map(|b| match b {
                        ContentBlock::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .unwrap_or_default();
                assert!(
                    text.ends_with(TEXT_ONLY_SUMMARY),
                    "last message should end with TEXT_ONLY_SUMMARY"
                );
                assert!(
                    !text.contains("Let me compact this session"),
                    "last message should not contain the model's response text"
                );
            }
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
            &AgentConfig::default(),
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
    #[test_case(|| Ok(text_response(StopReason::Refusal)) ; "refused_midway")]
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
            &AgentConfig::default(),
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

    /// A summary is billed to the session like any other round, so it reaches
    /// the ledger under the model that wrote it.
    #[tokio::test]
    async fn a_compaction_round_reaches_the_session_ledger() {
        const INPUT_TOKENS: u64 = 1_000;
        const OUTPUT_TOKENS: u64 = 100;
        let tmp = TempDir::new().unwrap();
        let id = MakiId::generate();
        let ledger = RunLedger::default().with_usage(Some(Arc::new(UsageLog::new(
            tmp.path().to_path_buf(),
            id,
            Arc::new(ArcSwap::from_pointee(LEDGER_PROJECT.to_owned())),
        ))));
        let provider = MockProvider::new(vec![Ok(StreamResponse {
            usage: TokenUsage {
                input: INPUT_TOKENS,
                output: OUTPUT_TOKENS,
                ..Default::default()
            },
            ..text_response(StopReason::EndTurn)
        })])
        .warm();
        let mut history = History::new(vec![Message::user(KEPT_TEXT.into())]);

        let (result, _) = compact_events(
            &provider,
            &mut history,
            &ledger,
            &CancelToken::none(),
            &bare_context(),
        )
        .await;
        assert_eq!(result.unwrap(), DoneReason::Compact);

        let rows = usage_scan(tmp.path()).unwrap();
        let recorded = rows.get(&id).expect("the round is recorded");
        let [row] = recorded.as_slice() else {
            panic!("expected one row, got {}", recorded.len());
        };
        assert_eq!(row.model, default_model().spec());
        assert_eq!(row.usage.input, INPUT_TOKENS);
        assert_eq!(row.usage.output, OUTPUT_TOKENS);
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
        summarize_history(&provider, &mut history, 0, None, &AgentConfig::default()).await;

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
                ContentBlock::EncryptedReasoning {
                    reasoning_id: None,
                    model: None,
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
        summarize_history(&provider, &mut history, 0, None, &AgentConfig::default()).await;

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
            &AgentConfig::default(),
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
        summarize_history(
            &provider,
            &mut history,
            0,
            Some(&session),
            &AgentConfig::default(),
        )
        .await;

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
        summarize_history(&provider, &mut history, 1, None, &AgentConfig::default()).await;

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

    const TAIL_TEXT: &str = "the tail question";
    const NEXT_SUMMARY: &str = "We fixed the flaky test and then its neighbour";
    const TAIL_UNSENT_MSG: &str = "the kept tail is not the summariser's to read";
    const TAIL_KEPT_MSG: &str = "the kept tail must outlive the summary verbatim";

    /// Exact token sizes: 10, 1, 1, 4. A budget of 5 stops the walk on the
    /// tool result at index 2, a budget of 6 on the call at index 1.
    fn sized_tail_history() -> Vec<Message> {
        vec![
            Message::user("o".repeat(40)),
            tool_use("x"),
            Message {
                role: Role::User,
                content: vec![tool_result("x")],
                ..Default::default()
            },
            Message::user(TAIL_TEXT.into()),
        ]
    }

    fn contains_text(messages: &[Message], text: &str) -> bool {
        messages
            .iter()
            .flat_map(|message| &message.content)
            .any(|block| matches!(block, ContentBlock::Text { text: at } if at == text))
    }

    #[test]
    fn recent_cut_disabled_when_zero() {
        let transcript = sized_tail_history();
        assert_eq!(recent_cut(&transcript, 0), transcript.len());
    }

    #[test]
    fn recent_cut_skips_the_tail_when_the_budget_covers_everything() {
        let transcript = sized_tail_history();
        assert_eq!(recent_cut(&transcript, 1_000), transcript.len());
    }

    #[test]
    fn recent_cut_snaps_forward_past_a_tool_result() {
        // The walk stops on the tool result at index 2, but a result never
        // opens a segment: the seam is the tail question at index 3.
        let transcript = sized_tail_history();
        assert_eq!(recent_cut(&transcript, 5), 3);
    }

    #[test]
    fn recent_cut_takes_an_assistant_seam() {
        let transcript = vec![
            Message::user("o".repeat(40)),
            tool_use("x"),
            Message {
                role: Role::User,
                content: vec![tool_result("x")],
                ..Default::default()
            },
            tool_use("y"),
            Message {
                role: Role::User,
                content: vec![tool_result("y")],
                ..Default::default()
            },
        ];
        // A run of tool calls has no user prompt to cut at, so the seam is
        // the call that opens the tail, at index 3.
        assert_eq!(recent_cut(&transcript, 3), 3);
    }

    #[test]
    fn recent_cut_drops_the_tail_when_no_seam_follows() {
        let transcript = vec![
            Message::user("o".repeat(40)),
            tool_use("x"),
            Message {
                role: Role::User,
                content: vec![tool_result("x")],
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![tool_result("y")],
                ..Default::default()
            },
        ];
        // The walk stops on the last result at index 3 and nothing after it
        // opens a segment, so no tail is kept.
        assert_eq!(recent_cut(&transcript, 1), transcript.len());
    }

    #[test]
    fn recent_cut_passes_over_a_synthetic_nudge() {
        let transcript = vec![
            Message::user("o".repeat(40)),
            tool_use("x"),
            Message {
                role: Role::User,
                content: vec![tool_result("x")],
                ..Default::default()
            },
            Message::synthetic("save your notes first".into()),
            Message::user(TAIL_TEXT.into()),
        ];
        // The walk stops on the nudge at index 3, which is bookkeeping, so
        // the seam is the real message after it.
        assert_eq!(recent_cut(&transcript, 6), 4);
    }

    /// Sizes 10, 100, 1. The budget of 50 stops on the 100-token message, and
    /// it is far larger than the room left, so the tail is the message after
    /// it alone.
    #[test]
    fn recent_cut_drops_a_message_that_overshoots_the_budget() {
        let transcript = vec![
            Message::user("a".repeat(40)),
            Message::user("x".repeat(400)),
            Message::user("newest".into()),
        ];
        assert_eq!(recent_cut(&transcript, 50), 2);

        // The newest message alone over the budget leaves no tail at all.
        let transcript = vec![
            Message::user("a".repeat(40)),
            Message::user("x".repeat(400)),
        ];
        assert_eq!(recent_cut(&transcript, 50), transcript.len());
    }

    #[test_case(CompactReason::Overflow, 20_000, 100_000, 0 ; "overflow_keeps_no_tail")]
    #[test_case(CompactReason::Auto, 20_000, 100_000, 20_000 ; "budget_under_the_cap")]
    #[test_case(CompactReason::Auto, 100_000, 51_200, 12_800 ; "capped_at_a_quarter_of_the_room")]
    fn tail_budget_is_none_on_overflow_and_capped(
        reason: CompactReason,
        keep: u32,
        usable: u32,
        expected: u32,
    ) {
        let config = AgentConfig {
            compaction_keep_recent: keep,
            ..AgentConfig::default()
        };
        assert_eq!(tail_budget(reason, usable, &config), expected);
    }

    #[tokio::test]
    async fn compaction_keeps_the_recent_tail_beside_the_summary() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(sized_tail_history());
        let config = AgentConfig {
            compaction_keep_recent: 5,
            ..AgentConfig::default()
        };
        summarize_history(&provider, &mut history, 0, None, &config).await;

        assert!(
            !contains_text(&provider.requests.lock().unwrap()[0], TAIL_TEXT),
            "{TAIL_UNSENT_MSG}"
        );
        let msgs = history.as_slice();
        assert!(contains_text(msgs, TAIL_TEXT), "{TAIL_KEPT_MSG}");
        // The head plus the tail question, the tool round summarized away.
        assert_eq!(msgs.len(), 3);
        assert!(matches!(msgs[0].role, Role::User));
        assert!(matches!(msgs[1].role, Role::Assistant));
    }

    /// Two compactions over the same first kept message write the same
    /// question with the same stamp, so only the summary tells them apart.
    #[test_case(5, 0 ; "kept_tail")]
    #[test_case(0, 1 ; "unanswered_prompt")]
    #[tokio::test]
    async fn a_summary_replaced_over_the_same_tail_is_archived(keep: u32, carry_len: usize) {
        let summary = |text: &str| {
            Ok(StreamResponse {
                message: thinking_reply(text),
                ..text_response(StopReason::EndTurn)
            })
        };
        let provider = MockProvider::new(vec![summary(SUMMARY), summary(NEXT_SUMMARY)]);
        let stamped = (1..)
            .zip(sized_tail_history())
            .map(|(at, message)| Message {
                created_at: Some(at),
                ..message
            });
        let mut history = History::new(stamped.collect());
        let config = AgentConfig {
            compaction_keep_recent: keep,
            ..AgentConfig::default()
        };
        let tmp = TempDir::new().unwrap();
        let mut session = Arc::new(StoredSession::new("model", "/p"));
        let claim = SessionClaim::acquire_in(session.id, tmp.path()).unwrap();
        let mut save = |history: &History| {
            let meta = session.meta.clone();
            StoredSession::checkpoint(
                &mut session,
                Some(history.snapshot()),
                meta,
                TokenUsage::default(),
                |_| Vec::new(),
                Vec::new,
            );
            claim.persist(&session).unwrap();
        };

        save(&history);
        summarize_history(&provider, &mut history, carry_len, None, &config).await;
        save(&history);
        let summarized_once = history.as_slice().to_vec();
        summarize_history(&provider, &mut history, carry_len, None, &config).await;
        save(&history);
        save(&history);

        assert_eq!(history.as_slice()[0], summarized_once[0]);
        assert!(contains_text(history.as_slice(), NEXT_SUMMARY));
        let windows = StoredSession::archive_windows_in(claim.id(), tmp.path());
        let [_, last] = windows[..] else {
            panic!("{windows:?}");
        };
        assert_eq!(last.sealed_by, SealedBy::Compaction);
        let archived = StoredSession::archive_in(claim.id(), last.seq, tmp.path())
            .unwrap()
            .unwrap();
        assert_eq!(archived.messages(), summarized_once);
    }

    #[tokio::test]
    async fn compaction_bridges_an_assistant_led_tail() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(vec![
            Message::user("o".repeat(40)),
            tool_use("x"),
            Message {
                role: Role::User,
                content: vec![tool_result("x")],
                ..Default::default()
            },
            tool_use("y"),
            Message {
                role: Role::User,
                content: vec![tool_result("y")],
                ..Default::default()
            },
        ]);
        let config = AgentConfig {
            compaction_keep_recent: 3,
            ..AgentConfig::default()
        };
        summarize_history(&provider, &mut history, 0, None, &config).await;

        let msgs = history.as_slice();
        // The head, the bridge, then the tool round the tail opens with.
        assert_eq!(msgs.len(), 5);
        assert!(matches!(msgs[2].role, Role::User));
        assert!(contains_text(msgs, TAIL_BRIDGE));
        assert!(matches!(msgs[3].role, Role::Assistant));
        assert_tool_results_have_calls(msgs);
    }

    #[tokio::test]
    async fn overflow_compaction_keeps_no_tail() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(sized_tail_history());
        let config = AgentConfig {
            compaction_keep_recent: 5,
            ..AgentConfig::default()
        };
        let model = default_model();
        compact_head(
            &provider,
            &model,
            &provider,
            &mut history,
            &model,
            None,
            &config,
            CompactReason::Overflow,
            0,
            &RunLedger::default(),
        )
        .await
        .unwrap();

        // The escape hatch reads everything and lands the summary alone.
        assert!(contains_text(
            &provider.requests.lock().unwrap()[0],
            TAIL_TEXT
        ));
        assert_eq!(history.as_slice().len(), 2);
    }

    #[tokio::test]
    async fn kept_tail_never_eats_unanswered_input() {
        let provider = MockProvider::new(vec![Ok(text_response(StopReason::EndTurn))]);
        let mut history = History::new(sized_tail_history());
        let config = AgentConfig {
            compaction_keep_recent: 5,
            ..AgentConfig::default()
        };
        // The tool round and the tail question are unanswered input, so the
        // carry, not the tail budget, is where the cut stops.
        summarize_history(&provider, &mut history, 3, None, &config).await;

        let request = &provider.requests.lock().unwrap()[0];
        assert_eq!(request.len(), 2, "only the oldest message was summarized");
        let msgs = history.as_slice();
        assert!(contains_text(msgs, TAIL_TEXT), "{TAIL_KEPT_MSG}");
        // The carried tool round opens with an assistant message, so the head
        // gets its bridge.
        assert_eq!(
            msgs.len(),
            6,
            "the head, the bridge and the three carried messages"
        );
        assert_tool_results_have_calls(msgs);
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
        summarize_history(&provider, &mut history, 0, None, &AgentConfig::default()).await;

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

    #[test]
    fn p1_1_rebuild_history_tracks_exact_origins_through_filter_and_tool_pairing() {
        // Pre-compaction history indices:
        // 0: User("old") - summarized
        // 1: context_update - filtered out in tail!
        // 2: User(ToolResult("orphan") + Text("keep with stripped result")) - modified in tail
        // 3: User("untouched tail turn") - kept unchanged in tail
        let history = vec![
            Message::user("old".into()),
            Message::context_update("cwd changed".into(), Default::default()),
            Message {
                role: Role::User,
                content: vec![
                    ContentBlock::tool_result("orphan_call", "res", false),
                    ContentBlock::Text {
                        text: "keep with stripped result".into(),
                    },
                ],
                ..Default::default()
            },
            Message::user("untouched tail turn".into()),
        ];
        let result = vec![
            Message::user(SUMMARY_QUESTION.into()),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: "summary".into(),
                }],
                ..Default::default()
            },
        ];
        let (rebuilt, origins, lead, _carry_from) =
            rebuild_history_with_origins(result, &history, 1, 0, None);
        assert_eq!(lead, 2);
        assert_eq!(rebuilt.len(), 4);
        assert_eq!(origins.len(), 4);
        // Synthetic head items have origin None, unchanged false.
        assert_eq!(origins[0], (None, false));
        assert_eq!(origins[1], (None, false));
        // Tail item 0 came from index 2 (not shifted by filtered index 1!) and was modified.
        assert_eq!(origins[2], (Some(2), false));
        // Tail item 1 came from index 3 and remained completely unchanged!
        assert_eq!(origins[3], (Some(3), true));
    }
}
