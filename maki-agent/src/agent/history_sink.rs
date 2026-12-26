use std::sync::Arc;

use maki_providers::Message;
use maki_storage::frame::StoredFrame;
use maki_storage::journal::{BranchId, EventId, LabelTarget};
use tokio::sync::{mpsc::UnboundedSender, oneshot};
use tracing::warn;

use super::CompactReason;
use crate::ToolOutput;

const CLOSED: &str = "history writer closed before flush";
const PATH_FIELDS: [&str; 2] = ["path", "file_path"];

/// One item emitted by a compaction or context rewrite, carrying its exact
/// pre-transform index into `History` (if derived from an existing message) and
/// whether its payload is byte-identical to that origin message.
#[derive(Debug, Clone)]
pub struct ContextRewriteItem {
    pub origin_index: Option<usize>,
    pub unchanged: bool,
    pub message: Message,
}

#[derive(Debug)]
pub enum HistoryOp {
    PushMessage {
        message: Message,
        frame: Option<Arc<StoredFrame>>,
        files: Vec<String>,
        tools: Vec<String>,
    },
    SetFrame {
        frame: Arc<StoredFrame>,
        model: String,
    },
    /// Durable context transformation (frame rebuild, late MCP tool addition,
    /// thinking-signature unbinding/stripping, or `History::restart`).
    RewriteContext {
        reason: &'static str,
        frame: Option<Arc<StoredFrame>>,
        model: Option<String>,
        items: Vec<ContextRewriteItem>,
    },
    Compaction {
        reason: CompactReason,
        frame: Arc<StoredFrame>,
        head: Vec<ContextRewriteItem>,
        tail: Vec<ContextRewriteItem>,
        carry_from: usize,
        lead: usize,
        tokens_before: u32,
        tokens_after: u32,
    },
    ToolOutput {
        tool_use_id: String,
        tool_name: String,
        is_error: bool,
        output: Arc<ToolOutput>,
    },
    BranchSummary {
        from_id: EventId,
        lca_id: EventId,
        destination: EventId,
        model: String,
        summary_text: String,
        message: Message,
        files: Vec<String>,
    },
    Checkout {
        branch_id: BranchId,
        cursor: EventId,
    },
    Label {
        target: LabelTarget,
        key: String,
        value: Option<String>,
    },
    Flush(oneshot::Sender<Result<(), String>>),
}

pub(super) fn message_files(message: &Message) -> impl Iterator<Item = &str> {
    message.tool_uses().filter_map(|(_, _, input)| {
        PATH_FIELDS
            .iter()
            .find_map(|field| input.get(field)?.as_str())
    })
}

#[derive(Clone)]
pub struct HistorySink(UnboundedSender<HistoryOp>);

impl HistorySink {
    pub fn new(sender: UnboundedSender<HistoryOp>) -> Self {
        Self(sender)
    }

    pub fn emit(&self, op: HistoryOp) {
        if self.0.send(op).is_err() {
            warn!("history writer disconnected");
        }
    }

    /// Wait for the writer to durably commit all preceding operations. The session
    /// owner must await this before checkout, fork, export or close.
    pub async fn flush(&self) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        self.0
            .send(HistoryOp::Flush(tx))
            .map_err(|_| CLOSED.to_owned())?;
        rx.await.map_err(|_| CLOSED.to_owned())?
    }
}
