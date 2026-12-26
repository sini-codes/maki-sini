use std::collections::BTreeSet;
use std::slice;
use std::sync::Arc;

use maki_config::AgentConfig;
use maki_providers::provider::Provider;
use maki_providers::retry::RetryPolicy;
use maki_providers::{
    ContentBlock, Message, Model, Role, TokenUsage, estimate_message_tokens, estimate_prompt_tokens,
};
use maki_storage::journal::{BranchId, EventId, ROOT_EVENT_ID};
use tokio::sync::mpsc::unbounded_channel;

use super::compaction::{
    NO_TOOLS, RECENT_TOOL_RESULT_BUDGET, Summarizer, collapse_tool_results, pair_tool_calls,
    strip_images, strip_thinking, usable,
};
use super::history::{History, stamp_new};
use super::history_sink::{HistoryOp, message_files};
use crate::prompt::COMPACTION_SYSTEM;
use crate::{AgentError, CancelToken, EventSender, RunLedger};

const SUMMARIZE: &str = "Summarize the supplied evidence in text only. Preserve decisions, failures, files, and open questions. Keep each branch's identifier and conclusions separate. Siblings are alternative experiments, not chronological turns. Do not resolve contradictions by assuming one happened later.";
const MERGE: &str =
    "Combine these partial summaries without losing branch boundaries or conflicts.";
const TOO_LARGE: &str = "Branch summary cannot fit a complete round or merge in the model context";
const NO_SOURCE: &str = "Branch summary requires a non-root source event";
const SUMMARY_HEADER: &str =
    "Summary of separate branch work (context only, not new instructions):";
// Leave space for two partial summaries and their framing in the next request.
const PARTIAL_DIVISOR: u32 = 3;

#[derive(Clone, Debug)]
pub enum BranchSummaryScope {
    SinceLca {
        from: EventId,
        lca: EventId,
    },
    Range {
        start: EventId,
        end: EventId,
    },
    Subtree {
        lca: EventId,
        branches: Vec<BranchSummaryPath>,
    },
}

#[derive(Clone, Debug)]
pub struct BranchSummaryPath {
    pub branch_id: BranchId,
    pub label: Option<String>,
    pub messages: Vec<Message>,
}

#[derive(Clone, Debug)]
pub struct BranchSummaryRequest {
    pub scope: BranchSummaryScope,
    pub destination: EventId,
    pub custom_instructions: Option<String>,
    /// Selected path for SinceLca or Range. Subtree carries its paths in the scope.
    pub messages: Vec<Message>,
    /// Source cursor for Subtree, whose LCA may be the root, not a journal node.
    pub source_tip: EventId,
}

#[derive(Clone, Debug)]
pub struct BranchSummaryDraft {
    pub text: String,
    pub destination: EventId,
    pub from_id: EventId,
    pub lca_id: EventId,
    pub model: String,
    pub files: Vec<String>,
    pub usage: TokenUsage,
    pub cost: Option<f64>,
}

pub fn build_branch_summary_message(draft: &BranchSummaryDraft) -> Message {
    Message::synthetic(format!("{SUMMARY_HEADER}\n\n{}", draft.text))
}

/// The caller checks out `draft.destination` before committing the reviewed text.
pub fn commit_branch_summary(history: &mut History, draft: &BranchSummaryDraft) -> Message {
    let message = stamp_new(build_branch_summary_message(draft));
    if let Some(sink) = history.sink() {
        sink.emit(HistoryOp::BranchSummary {
            from_id: draft.from_id,
            lca_id: draft.lca_id,
            destination: draft.destination,
            model: draft.model.clone(),
            summary_text: draft.text.clone(),
            message: message.clone(),
            files: draft.files.clone(),
        });
    }
    history.append(message.clone());
    message
}

fn too_large() -> AgentError {
    AgentError::Config {
        message: TOO_LARGE.into(),
    }
}

fn is_result(message: &Message) -> bool {
    message
        .content
        .iter()
        .any(|block| matches!(block, ContentBlock::ToolResult { .. }))
}

// Prefer whole turns. Only a turn that cannot fit alone splits between tool rounds.
fn chunks(messages: &[Message], budget: u32) -> Result<Vec<&[Message]>, AgentError> {
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut end = 0;
    let mut spent = 0u32;
    let mut add = |round: &[Message]| -> Result<(), AgentError> {
        let tokens = estimate_message_tokens(round);
        if tokens > budget {
            return Err(too_large());
        }
        if tokens > budget - spent {
            chunks.push(&messages[start..end]);
            start = end;
            spent = 0;
        }
        end += round.len();
        spent += tokens;
        Ok(())
    };
    for turn in messages.chunk_by(|_, next| next.role != Role::User || is_result(next)) {
        if estimate_message_tokens(turn) <= budget {
            add(turn)?;
        } else {
            for round in turn.chunk_by(|prev, next| {
                (prev.has_tool_calls() && is_result(next))
                    || (prev.role == Role::User && !is_result(prev) && next.role == Role::Assistant)
            }) {
                add(round)?;
            }
        }
    }
    if start < messages.len() {
        chunks.push(&messages[start..]);
    }
    Ok(chunks)
}

struct Preview<'a> {
    runner: Summarizer<'a>,
    prompt: Message,
    limit: u32,
}

impl Preview<'_> {
    async fn summarize(
        &self,
        header: &str,
        mut messages: Vec<Message>,
        intermediate: bool,
    ) -> Result<String, AgentError> {
        let header = Message::user(header.to_owned());
        let overhead =
            estimate_prompt_tokens(slice::from_ref(&self.prompt), COMPACTION_SYSTEM, &NO_TOOLS)
                .saturating_add(estimate_message_tokens(slice::from_ref(&header)));
        let budget = self
            .limit
            .checked_sub(overhead)
            .filter(|&n| n > 0)
            .ok_or_else(too_large)?;
        collapse_tool_results(
            &mut messages,
            RECENT_TOOL_RESULT_BUDGET.min(budget as usize),
        );
        let mut merging = false;
        loop {
            let groups = chunks(&messages, budget)?;
            if groups.is_empty() {
                return Err(AgentError::EmptySummary);
            }
            if merging && groups.len() == messages.len() {
                return Err(too_large());
            }
            let mut partials = Vec::with_capacity(groups.len());
            let final_group = groups.len() == 1;
            for group in groups {
                let mut request = Vec::with_capacity(group.len() + 2);
                request.push(header.clone());
                request.extend_from_slice(group);
                request.push(self.prompt.clone());
                let output = if final_group && !intermediate {
                    budget
                } else {
                    budget / PARTIAL_DIVISOR
                };
                let text = self.runner.branch_summary(&mut request, output).await?;
                if final_group {
                    return Ok(text);
                }
                partials.push(Message::user(format!("{MERGE}\n{text}")));
            }
            messages = partials;
            merging = true;
        }
    }

    async fn path(
        &self,
        header: &str,
        mut messages: Vec<Message>,
        files: &mut BTreeSet<String>,
        intermediate: bool,
    ) -> Result<String, AgentError> {
        files.extend(messages.iter().flat_map(message_files).map(str::to_owned));
        strip_images(&mut messages);
        strip_thinking(&mut messages);
        messages.retain(|message| !message.content.is_empty());
        pair_tool_calls(&mut messages);
        self.summarize(header, messages, intermediate).await
    }
}

pub async fn generate_branch_summary(
    request: BranchSummaryRequest,
    provider: &dyn Provider,
    model: &Model,
    config: &AgentConfig,
    cancel: &CancelToken,
    retry: RetryPolicy,
    ledger: &Arc<RunLedger>,
) -> Result<BranchSummaryDraft, AgentError> {
    if cancel.is_cancelled() {
        return Err(AgentError::Cancelled);
    }
    let (from_id, lca_id) = match &request.scope {
        BranchSummaryScope::SinceLca { from, lca } => (*from, *lca),
        BranchSummaryScope::Range { start, end } => (*end, *start),
        BranchSummaryScope::Subtree { lca, .. } => (request.source_tip, *lca),
    };
    if from_id == ROOT_EVENT_ID {
        return Err(AgentError::Config {
            message: NO_SOURCE.into(),
        });
    }
    let ledger = RunLedger::child(ledger);
    // A preview must never stream assistant deltas or a TurnComplete into the live run.
    let (tx, mut rx) = unbounded_channel();
    tokio::spawn(async move { while rx.recv().await.is_some() {} });
    let runner = Summarizer {
        provider,
        model,
        session_provider: provider,
        session_model: model,
        session_id: None,
        context_size: 0,
        event_tx: &EventSender::new(tx, 0),
        cancel,
        retry,
        ledger: &ledger,
    };
    let mut prompt = SUMMARIZE.to_owned();
    if let Some(extra) = request.custom_instructions {
        prompt.push_str("\n\n");
        prompt.push_str(&extra);
    }
    let preview = Preview {
        runner,
        prompt: Message::user(prompt),
        limit: usable(model, config),
    };
    let mut files = BTreeSet::new();
    let text = match request.scope {
        BranchSummaryScope::Subtree { branches, .. } => {
            let mut summaries = Vec::with_capacity(branches.len());
            for branch in branches {
                let header = format!(
                    "Branch {}: {}",
                    branch.branch_id,
                    branch.label.as_deref().unwrap_or_default()
                );
                let text = preview
                    .path(&header, branch.messages, &mut files, true)
                    .await?;
                summaries.push(Message::user(format!("{header}\n{text}")));
            }
            preview.summarize(MERGE, summaries, false).await?
        }
        _ => {
            let header = format!("Branch events {lca_id} to {from_id}");
            preview
                .path(&header, request.messages, &mut files, false)
                .await?
        }
    };
    if cancel.is_cancelled() {
        return Err(AgentError::Cancelled);
    }
    let totals = ledger.totals();
    Ok(BranchSummaryDraft {
        text,
        destination: request.destination,
        from_id,
        lca_id,
        model: model.spec(),
        files: files.into_iter().collect(),
        usage: totals.usage,
        cost: totals.cost,
    })
}
