use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::join_all;
use serde_json::Value;
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, error, warn};

use super::{HistoryOp, HistorySink};
use crate::agent::CallInstructions;
use crate::call_scope::{CallGuard, CallScope};
use crate::cancel::CancelToken;
use crate::mcp::transport::ToolReply;
use crate::mcp::{
    McpSession, TOOL_SEARCH_TOOL_NAME, ToolDeferral, UNKNOWN_MCP, internal_tool_name, is_wire_name,
};
use crate::tools::registry::{BoxFuture, RegisteredTool};
use crate::tools::{
    CallOrigin, FileKey, LocalTool, LocalToolFn, MovedCall, MovedLand, ToolAudience, ToolContext,
    ToolExecResult,
};
use crate::{
    AgentError, AgentEvent, CallRecord, TextOutput, ToolDoneEvent, ToolOutput, ToolStartEvent,
};

const DOOM_LOOP_THRESHOLD: usize = 3;
const DOOM_LOOP_MESSAGE: &str = "You have called this tool with the same (or nearly identical) input 3 times in a row. You are stuck in a loop. Break out and try a different approach.";
const UNKNOWN_TOOL_PREFIX: &str = "unknown tool";
const INVALID_ARGUMENTS_PREFIX: &str = "invalid tool input: the arguments were not valid JSON";
const MCP_SERVER_GONE: &str =
    "Its MCP server is not connected or no longer offers it, so it cannot be called now.";
/// A fork lists its origin's whole array for the prompt cache, so a listed
/// name can be one it may not run.
pub const NOT_CALLABLE_HERE: &str = "This session cannot call it, even if it is listed.";
const MCP_SUMMARY_PREFIX: &str = "mcp: ";
const SEARCH_QUERY_FIELD: &str = "query";

const SOURCE_NATIVE: &str = "native";
const SOURCE_LOCAL: &str = "local";
const SOURCE_MCP: &str = "mcp";
const SOURCE_UNKNOWN: &str = "unknown";
const SHELL_TOOLS: &[&str] = &["bash", "pwsh"];
const BASH_COMMAND_FIELD: &str = "command";
const GIT_COMMIT: &str = "git commit";
const GH_PR_CREATE: &str = "gh pr create";

const ERROR_CANCELLED: &str = "cancelled";
const ERROR_TIMEOUT: &str = "timeout";
const ERROR_DENIED: &str = "permission_denied";
const ERROR_NOT_FOUND: &str = "not_found";
const ERROR_INVALID_INPUT: &str = "invalid_input";
const ERROR_OTHER: &str = "error";

const DIFF_TIMEOUT: Duration = Duration::from_millis(100);

pub(super) struct RecentCalls(VecDeque<(String, u64)>);

impl RecentCalls {
    pub(super) fn new() -> Self {
        Self(VecDeque::new())
    }

    /// Sorts keys and trims strings first, so key reordering and whitespace
    /// churn around a value do not dodge the guard. Interior whitespace is
    /// kept, it can matter inside a command or pattern.
    fn hash_input(input: &Value) -> u64 {
        let mut input = input.clone();
        input.sort_all_objects();
        trim_strings(&mut input);
        let mut h = DefaultHasher::new();
        input.to_string().hash(&mut h);
        h.finish()
    }

    fn is_doom_loop(&self, name: &str, input: &Value) -> bool {
        let hash = Self::hash_input(input);
        self.0.len() >= DOOM_LOOP_THRESHOLD - 1
            && self
                .0
                .iter()
                .rev()
                .take(DOOM_LOOP_THRESHOLD - 1)
                .all(|(n, h)| n == name && *h == hash)
    }

    fn record(&mut self, name: String, input: &Value) {
        self.0.push_back((name, Self::hash_input(input)));
        if self.0.len() > DOOM_LOOP_THRESHOLD {
            self.0.pop_front();
        }
    }
}

fn trim_strings(value: &mut Value) {
    match value {
        Value::String(s) => *s = s.trim().to_owned(),
        Value::Array(items) => items.iter_mut().for_each(trim_strings),
        Value::Object(map) => map.values_mut().for_each(trim_strings),
        _ => {}
    }
}

pub async fn run(
    id: String,
    name: &str,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
) -> ToolDoneEvent {
    let resolved = resolve(ctx, name);
    let name = resolved.name;
    let source = maki_otel::enabled().then(|| resolved.route.source());
    let started = Instant::now();
    let Ran { mut done, moved } = run_inner(resolved, id, input, ctx, origin).await;
    let took = started.elapsed();
    let output = OutputPipeline {
        ctx,
        origin,
        tool: name,
        source,
    };
    match moved {
        None => output.apply(&mut done, input, Filtered::Final(took)),
        Some(moved) => {
            let tail = output.detach(&done, input, started);
            tail.publish(&mut done, moved);
        }
    }
    done.call = Some(Box::new(CallRecord {
        input: input.clone(),
        duration: took,
    }));
    done
}

/// What a route hands back. Only a native call can move, and then `done`
/// holds its receipt.
struct Ran {
    done: ToolDoneEvent,
    moved: Option<MovedCall>,
}

impl From<ToolDoneEvent> for Ran {
    fn from(done: ToolDoneEvent) -> Self {
        Self { done, moved: None }
    }
}

/// What dispatch makes of a tool's result, a moved call's final one included.
fn ran(id: String, tool: Arc<str>, result: ToolExecResult) -> Ran {
    let ToolExecResult {
        output,
        annotation,
        written_path,
        moved,
    } = result;
    let backgrounded = moved.is_some();
    let done = match output {
        Ok(output) => ToolDoneEvent {
            annotation,
            written_path,
            backgrounded,
            ..ToolDoneEvent::new(id, tool, output, false)
        },
        Err(message) => ToolDoneEvent {
            tool,
            backgrounded,
            ..ToolDoneEvent::error(id, message)
        },
    };
    Ran { done, moved }
}

struct OutputPipeline<'a> {
    ctx: &'a ToolContext,
    origin: CallOrigin,
    tool: &'a str,
    source: Option<Cow<'static, str>>,
}

#[derive(Clone, Copy)]
enum Filtered {
    Receipt,
    Final(Duration),
}

impl OutputPipeline<'_> {
    fn apply(&self, done: &mut ToolDoneEvent, input: &Value, filtered: Filtered) {
        if self.origin.is_model() {
            attach_call_instructions(self.ctx, done);
        }
        if let (Some(source), Filtered::Final(took)) = (&self.source, filtered) {
            report(done, self.tool, source, input, took);
        }
    }

    fn detach(self, receipt: &ToolDoneEvent, input: &Value, started: Instant) -> MovedPipeline {
        MovedPipeline {
            ctx: ToolContext {
                cancel: CancelToken::none(),
                ..self.ctx.clone()
            },
            origin: self.origin,
            source: self.source,
            id: receipt.id.clone(),
            tool: Arc::clone(&receipt.tool),
            input: input.clone(),
            started,
        }
    }
}

struct MovedPipeline {
    ctx: ToolContext,
    origin: CallOrigin,
    source: Option<Cow<'static, str>>,
    id: String,
    tool: Arc<str>,
    input: Value,
    started: Instant,
}

impl MovedPipeline {
    fn output(&self) -> OutputPipeline<'_> {
        OutputPipeline {
            ctx: &self.ctx,
            origin: self.origin,
            tool: &self.tool,
            source: self.source.clone(),
        }
    }

    fn publish(self, receipt: &mut ToolDoneEvent, moved: MovedCall) {
        self.output().apply(receipt, &self.input, Filtered::Receipt);
        if receipt.is_error {
            warn!(
                id = %self.id,
                tool = %self.tool,
                "the receipt reached the model as an error, so the call does not move"
            );
            receipt.backgrounded = false;
            drop(moved);
            return;
        }
        let MovedCall { result, land } = moved;
        tokio::spawn(self.land(result, Landing(Some(land))));
    }

    async fn land(self, result: BoxFuture<'static, Option<ToolExecResult>>, landing: Landing) {
        let Some(result) = result.await else {
            warn!(id = %self.id, tool = %self.tool, "moved call ended without a reply");
            landing.land(None);
            return;
        };
        let mut done = ran(self.id.clone(), Arc::clone(&self.tool), result).done;
        let took = self.started.elapsed();
        self.output()
            .apply(&mut done, &self.input, Filtered::Final(took));
        landing.land(Some(done));
    }
}

/// A published move's `land`. The model read the receipt, so a pipeline that
/// dies before landing (a panicking tool, an executor shutting down) still
/// lands `None`, and the model hears the call was lost.
struct Landing(Option<MovedLand>);

impl Landing {
    fn land(mut self, done: Option<ToolDoneEvent>) {
        if let Some(land) = self.0.take() {
            land(done);
        }
    }
}

impl Drop for Landing {
    fn drop(&mut self) {
        if let Some(land) = self.0.take() {
            land(None);
        }
    }
}

/// A file counts as seen only once its block is on an output the model reads,
/// and the insert is what settles which of two sibling calls that found the
/// same file in one turn carries it.
fn attach_call_instructions(ctx: &ToolContext, done: &mut ToolDoneEvent) {
    let found = ctx.call_instructions.take();
    if found.is_empty() {
        return;
    }
    let Some(slot) = Arc::make_mut(&mut done.output).instructions_slot() else {
        warn!(
            count = found.len(),
            "output shape cannot carry instruction blocks, dropping them"
        );
        return;
    };
    let blocks: Vec<_> = found
        .into_iter()
        .filter(|block| {
            !ctx.loaded_instructions
                .contains_or_insert(PathBuf::from(&block.path))
        })
        .collect();
    if !blocks.is_empty() {
        *slot = Some(blocks);
    }
}

enum Route<'a> {
    Local(&'a LocalTool),
    Native(RegisteredTool),
    ToolSearch(&'a McpSession),
    Mcp(&'a McpSession, Arc<str>),
    Unknown,
}

impl Route<'_> {
    fn source(&self) -> Cow<'static, str> {
        match self {
            Self::Native(entry) => entry.source.as_log_field(),
            Self::Local(_) => Cow::Borrowed(SOURCE_LOCAL),
            Self::Mcp(..) => Cow::Borrowed(SOURCE_MCP),
            Self::ToolSearch(_) => Cow::Borrowed(TOOL_SEARCH_TOOL_NAME),
            Self::Unknown => Cow::Borrowed(SOURCE_UNKNOWN),
        }
    }
}

/// A canonical name paired with where it goes. Only [`resolve`] builds one, so
/// no caller can act on a name it forgot to canonicalize.
struct Resolved<'a> {
    name: &'a str,
    route: Route<'a>,
}

/// Precedence, highest first: client (ACP) tools, the registry, then MCP.
/// The context is the only input, because resolving against one session and
/// executing against another is how a tool escapes its audience.
///
/// A registry name the request's filter left out goes nowhere, and does not
/// fall through to MCP either: a model told to call `bash` by a prompt that
/// never published it must get nothing back.
fn resolve<'a>(ctx: &'a ToolContext, name: &'a str) -> Resolved<'a> {
    // Names coming back from model JSON (batch children, `call_tool`, the
    // interpreter bridge) never passed through streaming.rs, so clean up here.
    let name = super::streaming::canonical_tool_name(name);
    let route = if let Some(local) = ctx.local_tools.get(name) {
        Route::Local(local)
    } else if let Some(entry) = ctx.registry.get(name) {
        if ctx.tool_filter.matches(name) {
            Route::Native(entry)
        } else {
            Route::Unknown
        }
    } else if let Some(mcp) = ctx.mcp.as_ref() {
        match mcp.resolve(name) {
            Some(qualified) => Route::Mcp(mcp, qualified),
            None if name == TOOL_SEARCH_TOOL_NAME => Route::ToolSearch(mcp),
            None => Route::Unknown,
        }
    } else {
        Route::Unknown
    };
    Resolved { name, route }
}

/// One callable name, as [`resolve`] would route it.
pub struct Callable {
    /// The name to dispatch. Always what `resolve` was asked, never an alias.
    pub name: String,
    /// A name a host that binds tools as identifiers can use, set only when
    /// `name` is not one already (MCP servers publish `srv__get-docs`). Call
    /// `name`, bind `alias`.
    pub alias: Option<String>,
    pub source: &'static str,
    /// The audience of whatever will run, not of whatever shares its name.
    pub audience: ToolAudience,
    /// Registry tools only. MCP and host tools publish their schema to the
    /// model in the request's tool array, so repeating it here would buy an
    /// allocation per call and nothing else.
    pub schema: Option<Value>,
}

/// Every name this context can dispatch, deduplicated in [`resolve`]'s
/// precedence, so an entry always describes the tool that a call to that name
/// would actually reach. It lives beside `resolve` so the two cannot drift into
/// answering differently.
///
/// Filtered by the same filter that built the request's tool array, so a name
/// the model never saw is not one a script can reach either. What is left is
/// the caller's own policy, read off `audience` (a sandbox wants
/// `INTERPRETER`).
///
/// Recompute per call: MCP republishes its index whenever a server comes or goes.
pub fn callable(ctx: &ToolContext) -> Vec<Callable> {
    let filter = &ctx.tool_filter;
    let mut out: Vec<Callable> = Vec::new();
    let mut claimed: HashSet<String> = HashSet::new();
    // A name belongs to the first source dispatch would reach, claimed before
    // any filter runs: a registry tool this audience may not call still owns its
    // name, or MCP would publish a way around it.
    let mut claim = |name: &str, audience: ToolAudience| {
        let first = claimed.insert(name.to_owned());
        first && audience.contains(ctx.audience)
    };
    let entry_of = |name: &str, source, audience, schema| Callable {
        name: name.to_owned(),
        alias: None,
        source,
        audience,
        schema,
    };

    let mut local: Vec<(&String, &LocalTool)> = ctx.local_tools.iter().collect();
    local.sort_by(|a, b| a.0.cmp(b.0));
    for (name, tool) in local {
        if claim(name, tool.audience) {
            out.push(entry_of(name, SOURCE_LOCAL, tool.audience, None));
        }
    }
    for entry in ctx.registry.iter().iter() {
        let audience = entry.tool.audience();
        if !claim(entry.name(), audience) || !filter.matches(entry.name()) {
            continue;
        }
        out.push(entry_of(
            entry.name(),
            SOURCE_NATIVE,
            audience,
            Some(entry.tool.schema()),
        ));
    }
    if let Some(mcp) = ctx.mcp.as_ref() {
        let mut names = mcp.wire_names();
        names.push(TOOL_SEARCH_TOOL_NAME.to_owned());
        names.sort();
        for name in names {
            // MCP has no audience system: a server is reachable or it is not,
            // and a session holding one already offers its tools to the model.
            if claim(&name, ToolAudience::all()) {
                out.push(entry_of(&name, SOURCE_MCP, ToolAudience::all(), None));
            }
        }
    }
    assign_aliases(&mut out);
    out
}

/// Fills in `alias` for names an identifier cannot hold. A collision (a server
/// publishing both `get-docs` and `get_docs`) leaves both aliases unset rather
/// than pointing one name at the other's tool.
fn assign_aliases(tools: &mut [Callable]) {
    let aliases: Vec<Option<String>> = tools.iter().map(|t| identifier_alias(&t.name)).collect();
    let mut claims: HashMap<String, usize> = HashMap::new();
    for claimant in tools
        .iter()
        .map(|t| t.name.clone())
        .chain(aliases.iter().flatten().cloned())
    {
        *claims.entry(claimant).or_default() += 1;
    }
    // An alias always claims itself once, and never its own name, or
    // `identifier_alias` would have declined it. A second claim is therefore
    // another tool's name or alias, and then neither of them may have it.
    for (tool, alias) in tools.iter_mut().zip(aliases) {
        if alias.as_deref().is_some_and(|a| claims[a] == 1) {
            tool.alias = alias;
        }
    }
}

fn identifier_alias(name: &str) -> Option<String> {
    let is_body = |c: char| c.is_ascii_alphanumeric() || c == '_';
    // A leading digit is not something substitution can fix without inventing a
    // character the model never saw.
    if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    name.chars().any(|c| !is_body(c)).then(|| {
        name.chars()
            .map(|c| if is_body(c) { c } else { '_' })
            .collect()
    })
}

async fn run_inner(
    resolved: Resolved<'_>,
    id: String,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
) -> Ran {
    let name = resolved.name;
    match resolved.route {
        Route::Local(local) => run_local_tool(&local.handler, id, name, input, ctx, origin)
            .await
            .into(),
        Route::Native(entry) => run_native_tool(entry, id, name, input, ctx, origin).await,
        Route::ToolSearch(mcp) => run_tool_search(mcp, id, input, ctx, origin).into(),
        Route::Mcp(mcp, qualified) => execute_mcp_tool(ctx, mcp, &id, qualified, input, origin)
            .await
            .into(),
        Route::Unknown => {
            warn!(tool = %name, "unknown tool");
            let why = if ctx.mcp.is_some() && is_wire_name(name) {
                MCP_SERVER_GONE
            } else {
                NOT_CALLABLE_HERE
            };
            let text = format!("{UNKNOWN_TOOL_PREFIX}: {name}. {why}");
            ToolDoneEvent::new(
                id,
                Arc::from(UNKNOWN_MCP),
                ToolOutput::Plain(text.into()),
                true,
            )
            .into()
        }
    }
}

/// Parse errors skip the start event so the UI never shows a phantom spinner.
async fn run_native_tool(
    entry: RegisteredTool,
    id: String,
    name: &str,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
) -> Ran {
    let tool_id: Arc<str> = Arc::from(entry.tool.name());
    let started = Instant::now();

    let done_error = |msg: String| -> Ran {
        ToolDoneEvent {
            tool: Arc::clone(&tool_id),
            ..ToolDoneEvent::error(id.clone(), msg)
        }
        .into()
    };

    let invocation = match entry.tool.parse(input) {
        Ok(inv) => inv,
        Err(e) => {
            warn!(
                tool = %name,
                source = %entry.source.as_log_field(),
                input_preview = %crate::tools::schema::preview(&input.to_string()),
                error = %e,
                "tool input parse failed"
            );
            return done_error(e.to_string());
        }
    };

    let mutated = invocation.mutable_path().map(FileKey::new);

    if origin.is_model() {
        let (summary, render_header, compact_header) = invocation.start_header().await.into_parts();
        let start = ToolStartEvent {
            id: id.clone(),
            tool: Arc::clone(&tool_id),
            summary,
            render_header,
            annotation: invocation.start_annotation(),
            input: None,
            raw_input: Some(input.clone()),
            output: invocation.start_output(ctx),
            compact_header,
        };
        let _ = ctx.event_tx.send(AgentEvent::ToolStart(Box::new(start)));
    }

    invocation.start(ctx).await;

    let _guard = match &mutated {
        Some(key) => {
            let guard = ctx.file_access.acquire(key).await;
            if ctx.config.stale_read_check
                && let Err(message) = ctx.file_access.check_before_edit(key)
            {
                return done_error(message);
            }
            Some(guard)
        }
        None => None,
    };

    let result = invocation.execute(ctx).await;

    // Nothing else could have touched the file while the guard was held, so the
    // mtime is refreshed here instead of by each write plugin remembering to.
    // Only on success: a failed or half-finished write must leave the changed
    // mtime visible, so the next edit is correctly told the file moved. A
    // receipt is half-finished: the moved work may still write.
    if result.output.is_ok()
        && result.moved.is_none()
        && let Some(key) = &mutated
    {
        ctx.file_access.record_read(key);
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    match &result.output {
        Ok(_) => debug!(
            tool = %name,
            source = %entry.source.as_log_field(),
            elapsed_ms,
            backgrounded = result.moved.is_some(),
            "tool ok"
        ),
        Err(message) => warn!(
            tool = %name,
            source = %entry.source.as_log_field(),
            elapsed_ms,
            error = %message,
            "tool failed"
        ),
    }
    ran(id, tool_id, result)
}

/// Header summary and body format of a call the registry cannot describe
/// (`tool_search`, MCP). Dispatch draws the standalone call from it and
/// `maki.api.get_tool` hands it to Lua, so a batch child looks the same.
#[derive(Debug)]
pub struct RoutedView {
    pub summary: String,
    pub markdown: bool,
}

impl RoutedView {
    fn tool_search(input: &Value) -> Self {
        Self {
            summary: search_query(input).to_owned(),
            markdown: true,
        }
    }

    fn mcp(qualified: &str) -> Self {
        Self {
            summary: format!("{MCP_SUMMARY_PREFIX}{qualified}"),
            markdown: false,
        }
    }

    fn output(&self, text: TextOutput) -> ToolOutput {
        if self.markdown {
            ToolOutput::Markdown(text)
        } else {
            ToolOutput::Plain(text)
        }
    }
}

fn search_query(input: &Value) -> &str {
    input[SEARCH_QUERY_FIELD].as_str().unwrap_or_default()
}

pub fn routed_view(name: &str, input: &Value) -> Option<RoutedView> {
    if name == TOOL_SEARCH_TOOL_NAME {
        Some(RoutedView::tool_search(input))
    } else if is_wire_name(name) {
        Some(RoutedView::mcp(&internal_tool_name(name)))
    } else {
        None
    }
}

/// MCP, local, and search tools never go through invocation parsing,
/// so there is no parsed input to show; the UI gets the raw JSON instead.
fn emit_raw_start(
    ctx: &ToolContext,
    origin: CallOrigin,
    id: &str,
    tool: &Arc<str>,
    summary: String,
    input: &Value,
) {
    if !origin.is_model() {
        return;
    }
    let start = ToolStartEvent {
        id: id.to_owned(),
        tool: Arc::clone(tool),
        summary,
        render_header: None,
        annotation: None,
        input: None,
        raw_input: Some(input.clone()),
        output: None,
        compact_header: None,
    };
    let _ = ctx.event_tx.send(AgentEvent::ToolStart(Box::new(start)));
}

/// Search only reveals names the deferred catalog already showed the model.
fn run_tool_search(
    mcp: &McpSession,
    id: String,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
) -> ToolDoneEvent {
    let tool_id: Arc<str> = Arc::from(TOOL_SEARCH_TOOL_NAME);
    let view = RoutedView::tool_search(input);
    emit_raw_start(ctx, origin, &id, &tool_id, view.summary.clone(), input);
    let deferral = ToolDeferral::for_model(&ctx.model);
    let (output, is_error) = match mcp.search_tools(search_query(input), origin, deferral) {
        Ok(found) => (found, false),
        Err(e) => (e.into(), true),
    };
    ToolDoneEvent::new(id, tool_id, view.output(output), is_error)
}

async fn run_local_tool(
    local: &LocalToolFn,
    id: String,
    name: &str,
    input: &Value,
    ctx: &ToolContext,
    origin: CallOrigin,
) -> ToolDoneEvent {
    let tool_id: Arc<str> = Arc::from(name);
    emit_raw_start(ctx, origin, &id, &tool_id, name.to_owned(), input);
    let tool_ctx = ToolContext {
        tool_use_id: Some(id.clone()),
        ..ctx.clone()
    };
    let (output, is_error) = match local(input.clone(), tool_ctx).await {
        Ok(output) => (output, false),
        Err(e) => {
            warn!(tool = %name, error = %e, "local tool failed");
            (e, true)
        }
    };
    ToolDoneEvent::new(id, tool_id, ToolOutput::Plain(output.into()), is_error)
}

async fn execute_mcp_tool(
    ctx: &ToolContext,
    mcp: &McpSession,
    id: &str,
    tool: Arc<str>,
    input: &Value,
    origin: CallOrigin,
) -> ToolDoneEvent {
    let view = RoutedView::mcp(&tool);
    emit_raw_start(ctx, origin, id, &tool, view.summary.clone(), input);
    let done = |output: TextOutput, is_error: bool| {
        ToolDoneEvent::new(
            id.to_owned(),
            Arc::clone(&tool),
            view.output(output),
            is_error,
        )
    };

    let loaded_tools = mcp.load_called(&tool, origin, ToolDeferral::for_model(&ctx.model));
    let (reply, is_error) = match mcp.call_tool(&tool, input).await {
        Ok(reply) => (reply, false),
        Err(e) => (
            ToolReply {
                text: e.to_string(),
                images: Vec::new(),
            },
            true,
        ),
    };
    done(
        TextOutput {
            loaded_tools,
            images: reply.images,
            ..reply.text.into()
        },
        is_error,
    )
}

fn record_output(sink: Option<&HistorySink>, name: &str, done: &ToolDoneEvent) {
    if let Some(sink) = sink {
        sink.emit(HistoryOp::ToolOutput {
            tool_use_id: done.id.clone(),
            tool_name: name.to_owned(),
            is_error: done.is_error,
            output: Arc::clone(&done.output),
        });
    }
}

/// Deduplicates doom-loop repeats, then runs remaining calls in parallel.
/// `true` when one of them moved to the background.
pub(super) async fn process_tool_calls(
    response: maki_providers::StreamResponse,
    recent_calls: &mut RecentCalls,
    history: &mut super::history::History,
    ctx: &ToolContext,
) -> Result<bool, AgentError> {
    let tool_uses: Vec<(String, String, Value, Option<String>)> = response
        .message
        .tool_uses_with_input_errors()
        .map(|(id, name, input, input_error)| {
            (
                id.to_owned(),
                name.to_owned(),
                input.clone(),
                input_error.map(ToOwned::to_owned),
            )
        })
        .collect();

    history.push(response.message);

    let mut immediate_errors: Vec<ToolDoneEvent> = Vec::new();
    let mut runnable: Vec<(String, String, Value)> = Vec::new();

    for (id, name, input, input_error) in tool_uses {
        if recent_calls.is_doom_loop(&name, &input) {
            warn!(tool = %name, "doom loop detected, skipping execution");
            immediate_errors.push(ToolDoneEvent::new(
                id,
                Arc::from(name.as_str()),
                ToolOutput::Plain(DOOM_LOOP_MESSAGE.into()),
                true,
            ));
        } else if let Some(error) = input_error {
            warn!(tool = %name, error = %error, "tool call arguments were not valid JSON");
            let text = format!(
                "{INVALID_ARGUMENTS_PREFIX} ({error}). Send the call again with complete JSON arguments."
            );
            immediate_errors.push(ToolDoneEvent::new(
                id,
                Arc::from(name.as_str()),
                ToolOutput::Plain(text.into()),
                true,
            ));
        } else {
            debug!(
                tool = %name,
                id = %id,
                input_preview = %crate::tools::schema::preview(&input.to_string()),
                "parsing tool call"
            );
            runnable.push((id, name.clone(), input.clone()));
        }
        recent_calls.record(name, &input);
    }

    for err in &immediate_errors {
        record_output(history.sink(), &err.tool, err);
        ctx.event_tx
            .try_send(AgentEvent::ToolDone(Box::new(err.clone())));
    }

    let mut ids = Vec::with_capacity(runnable.len());
    let mut calls = Vec::with_capacity(runnable.len());
    for (id, name, input) in runnable {
        let event_tx_clone = ctx.event_tx.clone();
        let sink = history.sink().cloned();
        let scope = Arc::new(CallScope::new(id.clone(), &ctx.cancel));
        let tool_ctx = ToolContext {
            tool_use_id: Some(id.clone()),
            call_instructions: CallInstructions::default(),
            cancel: scope.cancel().clone(),
            call: Some(Arc::clone(&scope)),
            ..ctx.clone()
        };
        let guard = CallGuard::new(scope);
        ids.push((id.clone(), history.sink().map(|_| name.clone())));
        // Abort on drop, so a run that ends mid-turn takes its calls with it.
        calls.push(AbortOnDropHandle::new(tokio::spawn(async move {
            let _guard = guard;
            let done = run(id, &name, &input, &tool_ctx, CallOrigin::Model).await;
            record_output(sink.as_ref(), &name, &done);
            event_tx_clone.try_send(AgentEvent::ToolDone(Box::new(done.clone())));
            done
        })));
    }

    // In the order the model issued the calls, whatever order they finished in.
    let results: Vec<ToolDoneEvent> = join_all(calls)
        .await
        .into_iter()
        .zip(ids)
        .map(|(joined, (id, name))| {
            joined.unwrap_or_else(|e| {
                error!(error = %e, "tool task panicked");
                let done = ToolDoneEvent::error(id, format!("internal error: tool panicked: {e}"));
                if let Some(name) = name {
                    record_output(history.sink(), &name, &done);
                }
                done
            })
        })
        .collect();

    let moved = results.iter().any(|done| done.backgrounded);
    let mut all_results = results;
    all_results.extend(immediate_errors);
    let tool_msg = crate::types::tool_results(all_results);
    ctx.event_tx.send(AgentEvent::ToolResultsSubmitted {
        message: Box::new(tool_msg.clone()),
    })?;
    history.push(tool_msg);
    Ok(moved)
}

/// Low-cardinality buckets, because a raw error message would give the
/// collector a new attribute value on every call.
fn classify_error(text: &str) -> &'static str {
    let text = text.to_ascii_lowercase();
    if text.contains("cancel") {
        ERROR_CANCELLED
    } else if text.contains("timed out") || text.contains("timeout") {
        ERROR_TIMEOUT
    } else if text.contains("permission denied") || text.contains("not allowed") {
        ERROR_DENIED
    } else if text.contains("no such file") || text.contains("not found") {
        ERROR_NOT_FOUND
    } else if text.contains("invalid") || text.contains("expected") {
        ERROR_INVALID_INPUT
    } else {
        ERROR_OTHER
    }
}

fn changed_lines(before: &str, after: &str, timeout: Duration) -> (u64, u64) {
    let mut added = 0;
    let mut removed = 0;
    let diff = similar::TextDiff::configure()
        .timeout(timeout)
        .diff_lines(before, after);
    for change in diff.iter_all_changes() {
        match change.tag() {
            similar::ChangeTag::Insert => added += 1,
            similar::ChangeTag::Delete => removed += 1,
            similar::ChangeTag::Equal => {}
        }
    }
    (added, removed)
}

/// The same heuristic Claude Code uses: look at what the shell was asked to
/// do, not at what it printed.
fn git_activity(name: &str, input: &Value) {
    if !SHELL_TOOLS.contains(&name) {
        return;
    }
    let Some(command) = input.get(BASH_COMMAND_FIELD).and_then(Value::as_str) else {
        return;
    };
    if command.contains(GIT_COMMIT) {
        maki_otel::emit::commit_created();
    }
    if command.contains(GH_PR_CREATE) {
        maki_otel::emit::pull_request_created();
    }
}

fn report(done: &ToolDoneEvent, name: &str, source: &str, input: &Value, took: Duration) {
    let error_text = done.is_error.then(|| done.output.as_text());
    let tool_input = maki_otel::logs_tool_details().then(|| input.to_string());
    maki_otel::emit::tool_result(&maki_otel::emit::ToolResult {
        tool_name: name,
        tool_source: source,
        success: !done.is_error,
        duration: took,
        error_type: error_text.as_deref().map(classify_error),
        tool_input: tool_input.as_deref(),
    });
    if let ToolOutput::Diff { before, after, .. } = done.output.as_ref() {
        let (added, removed) = changed_lines(before, after, DIFF_TIMEOUT);
        maki_otel::emit::lines_of_code(added, removed);
    }
    if !done.is_error {
        git_activity(name, input);
    }
}

#[cfg(test)]
mod tests {
    use std::iter;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use maki_providers::{ContentBlock, Message, Role, StreamResponse};
    use serde_json::json;
    use test_case::test_case;
    use tokio::sync::mpsc::unbounded_channel;

    use super::*;
    use crate::agent::history::History;
    use crate::cancel::CancelToken;
    use crate::mcp::test_support::stub_session;
    use crate::mcp::{ToolDeferral, tool_names};
    use crate::template::Vars;
    use crate::tools::registry::{Tool, ToolRegistry, ToolSource};
    use crate::tools::test_support::{mock_tool, stub_ctx, stub_ctx_with};
    use crate::tools::{RequestTools, TOOL_NAME_FIELD, ToolAudience, ToolFilter, local_tool};
    use crate::{Envelope, EventSender, InstructionBlock};

    const TEST_ID: &str = "t1";
    const PROBE_WIRE: &str = "srv__probe";
    const PROBE_QUALIFIED: &str = "srv.probe";
    const OTHER_WIRE: &str = "srv__other";
    const OTHER_QUALIFIED: &str = "srv.other";
    const SHADOWED_NAME: &str = "batch";
    const CLIENT_NAME: &str = "client_probe";
    const TEST_PLUGIN: &str = "test";
    const TEST_PLUGIN_SOURCE: &str = "lua:test";
    const INSTRUCTED_TOOL: &str = "instructed";
    const PARENT_TOOL: &str = "parent";
    const CHILD_TEXT: &str = "child_done";
    const INSTRUCTION_PATH: &str = "/repo/sub/AGENTS.md";
    const INSTRUCTION_CONTENT: &str = "sub rules";
    const SEARCH_QUERY_FIELD: &str = "query";
    const SEARCH_QUERY: &str = "probe";
    const PARSE_ERROR: &str = "expected value at line 1 column 12";

    fn search_input() -> Value {
        json!({ SEARCH_QUERY_FIELD: SEARCH_QUERY })
    }

    fn recent_calls(entries: &[(&str, Value)]) -> RecentCalls {
        let mut rc = RecentCalls::new();
        for (n, v) in entries {
            rc.record(n.to_string(), v);
        }
        rc
    }

    #[test_case("read", &[("read", "/a"), ("read", "/a")], true  ; "triggers_at_threshold")]
    #[test_case("read", &[("read", "/a")],                 false ; "below_threshold")]
    #[test_case("read", &[("read", "/a"), ("read", "/b")], false ; "different_input_breaks_chain")]
    #[test_case("grep", &[("glob", "/a"), ("glob", "/a")], false ; "different_tool_name")]
    #[test_case("bash", &[("bash", "/a"), ("bash", "/b"), ("bash", "/a")], false ; "interrupted_chain")]
    #[test_case("bash", &[("bash", "/a"), ("bash", "/a ")], true  ; "near_duplicate_whitespace_triggers")]
    fn doom_loop_detection(name: &str, history: &[(&str, &str)], expected: bool) {
        let entries: Vec<_> = history
            .iter()
            .map(|(n, p)| (*n, serde_json::json!({"path": p})))
            .collect();
        let input = serde_json::json!({"path": "/a"});
        assert_eq!(recent_calls(&entries).is_doom_loop(name, &input), expected);
    }

    #[test_case(json!({"path": "/a "}), json!({"path": "\n/a"}), true ; "trimmed_whitespace")]
    #[test_case(json!({"path": "/a", "offset": 1}), json!({"offset": 1, "path": "/a"}), true ; "reordered_keys")]
    #[test_case(json!({"command": "grep \"a  b\""}), json!({"command": "grep \"a b\""}), false ; "interior_whitespace_kept")]
    #[test_case(json!({"path": "/a", "offset": 1}), json!({"path": "/a", "offset": 201}), false ; "paginated_read")]
    fn doom_loop_input_normalization(a: Value, b: Value, same: bool) {
        assert_eq!(
            RecentCalls::hash_input(&a) == RecentCalls::hash_input(&b),
            same
        );
    }

    fn local_ctx(
        name: &str,
        f: impl Fn(&Value) -> Result<String, String> + Send + Sync + 'static,
    ) -> ToolContext {
        let mut ctx = stub_ctx();
        ctx.local_tools = Arc::new(HashMap::from([(
            name.to_owned(),
            local_tool(ToolAudience::all(), move |input, _ctx| {
                let result = f(&input);
                Box::pin(async move { result })
            }),
        )]));
        ctx
    }

    async fn dispatch(ctx: &ToolContext, name: &str, input: &Value) -> ToolDoneEvent {
        run(TEST_ID.into(), name, input, ctx, CallOrigin::Model).await
    }

    async fn dispatch_nested(ctx: &ToolContext, name: &str, input: &Value) -> ToolDoneEvent {
        run(TEST_ID.into(), name, input, ctx, CallOrigin::Nested).await
    }

    fn with_mcp(mut ctx: ToolContext, mcp: &McpSession) -> ToolContext {
        ctx.mcp = Some(mcp.clone());
        ctx
    }

    /// Publishes the tools with empty descriptions: search matches on the name.
    fn stub_mcp(qualified: &[&str]) -> McpSession {
        let tools: Vec<_> = qualified.iter().map(|name| (*name, "")).collect();
        stub_session(&tools)
    }

    fn mcp_ctx(mcp: &McpSession) -> ToolContext {
        with_mcp(stub_ctx(), mcp)
    }

    fn registered(tool: Arc<dyn Tool>) -> Arc<ToolRegistry> {
        let registry = ToolRegistry::new();
        register(&registry, tool);
        Arc::new(registry)
    }

    fn register(registry: &ToolRegistry, tool: Arc<dyn Tool>) {
        registry
            .register(
                tool,
                ToolSource {
                    plugin: TEST_PLUGIN.into(),
                },
            )
            .unwrap();
    }

    fn registry_with(names: &[&str]) -> Arc<ToolRegistry> {
        let registry = ToolRegistry::new();
        for name in names {
            register(&registry, mock_tool(name, ToolAudience::all()));
        }
        Arc::new(registry)
    }

    #[tokio::test]
    async fn local_tool_shadows_registry_and_maps_errors() {
        let mut ctx = local_ctx(SHADOWED_NAME, |input| {
            Ok(format!("local:{}", input["path"]))
        });
        ctx.registry = registry_with(&[SHADOWED_NAME]);
        let done = dispatch(&ctx, SHADOWED_NAME, &serde_json::json!({"path": "/a"})).await;
        assert!(!done.is_error);
        assert_eq!(done.output.as_text(), r#"local:"/a""#);

        let ctx = local_ctx("boom", |_| Err("nope".into()));
        let done = dispatch(&ctx, "boom", &serde_json::json!({})).await;
        assert!(done.is_error);
        assert_eq!(done.output.as_text(), "nope");
    }

    #[tokio::test]
    async fn nested_call_instructions_surface_once_on_the_model_call() {
        let mut ctx = stub_ctx();
        ctx.local_tools = Arc::new(HashMap::from([
            (
                INSTRUCTED_TOOL.to_owned(),
                local_tool(ToolAudience::all(), |_, ctx| {
                    Box::pin(async move {
                        ctx.call_instructions.record(vec![InstructionBlock {
                            path: INSTRUCTION_PATH.into(),
                            content: INSTRUCTION_CONTENT.into(),
                        }]);
                        Ok(CHILD_TEXT.into())
                    })
                }),
            ),
            (
                PARENT_TOOL.to_owned(),
                local_tool(ToolAudience::all(), |_, ctx| {
                    Box::pin(async move {
                        let child =
                            dispatch_nested(&ctx, INSTRUCTED_TOOL, &serde_json::json!({})).await;
                        Ok(child.output.as_text())
                    })
                }),
            ),
        ]));

        let done = dispatch(&ctx, PARENT_TOOL, &serde_json::json!({})).await;
        let text = done.output.as_text();
        assert_eq!(done.output.instructions().map(<[_]>::len), Some(1));
        assert!(text.starts_with(CHILD_TEXT));
        assert_eq!(
            text.matches(INSTRUCTION_CONTENT).count(),
            1,
            "the parent forwards the child's text verbatim, so a block in it would show twice"
        );
        assert!(ctx.call_instructions.take().is_empty());
        assert!(
            ctx.loaded_instructions
                .contains(&PathBuf::from(INSTRUCTION_PATH)),
            "attaching is what marks the file seen"
        );
    }

    #[tokio::test]
    async fn sibling_model_calls_carry_a_found_file_once() {
        let mut ctx = stub_ctx();
        ctx.local_tools = Arc::new(HashMap::from([(
            INSTRUCTED_TOOL.to_owned(),
            local_tool(ToolAudience::all(), |_, ctx| {
                Box::pin(async move {
                    ctx.call_instructions.record(vec![InstructionBlock {
                        path: INSTRUCTION_PATH.into(),
                        content: INSTRUCTION_CONTENT.into(),
                    }]);
                    Ok(CHILD_TEXT.into())
                })
            }),
        )]));
        let sibling = |ctx: &ToolContext| ToolContext {
            call_instructions: CallInstructions::default(),
            ..ctx.clone()
        };

        let first = dispatch(&sibling(&ctx), INSTRUCTED_TOOL, &serde_json::json!({})).await;
        let second = dispatch(&sibling(&ctx), INSTRUCTED_TOOL, &serde_json::json!({})).await;
        assert_eq!(first.output.instructions().map(<[_]>::len), Some(1));
        assert!(
            second.output.instructions().is_none(),
            "both found the file before either was marked; only the first attaches"
        );
    }

    #[tokio::test]
    async fn functions_prefixed_name_dispatches_to_canonical_tool() {
        let ctx = local_ctx("ok", |_| Ok("ran".into()));
        let done = dispatch(&ctx, "functions.ok", &serde_json::json!({})).await;
        assert!(!done.is_error);
        assert_eq!(done.output.as_text(), "ran");
    }

    #[tokio::test]
    async fn local_tool_notify_emits_tool_start_with_raw_input() {
        let (tx, mut rx) = unbounded_channel::<Envelope>();
        let event_tx = crate::EventSender::new(tx, 0);
        let mut ctx = crate::tools::test_support::stub_ctx_with(Some(&event_tx), None);
        ctx.local_tools = Arc::new(HashMap::from([(
            "local_echo".to_owned(),
            local_tool(ToolAudience::all(), |input: Value, _ctx| {
                let out = input.to_string();
                Box::pin(async move { Ok(out) })
            }),
        )]));

        let input = serde_json::json!({"path": "/a"});
        let done = dispatch(&ctx, "local_echo", &input).await;
        assert!(!done.is_error);

        let envelope = rx
            .try_recv()
            .expect("ToolStart must be emitted before the tool completes");
        let AgentEvent::ToolStart(start) = envelope.event else {
            panic!("expected ToolStart, got {:?}", envelope.event);
        };
        assert_eq!(start.tool.as_ref(), "local_echo");
        assert_eq!(start.summary, "local_echo");
        assert_eq!(start.raw_input, Some(input));
    }

    #[tokio::test]
    async fn tool_search_routes_and_loads_matches() {
        let mcp = stub_mcp(&[PROBE_QUALIFIED]);
        let done = dispatch(
            &mcp_ctx(&mcp),
            TOOL_SEARCH_TOOL_NAME,
            &serde_json::json!({"query": "probe"}),
        )
        .await;
        assert!(!done.is_error, "got: {}", done.output.as_text());
        assert_eq!(done.tool.as_ref(), TOOL_SEARCH_TOOL_NAME);
        assert!(done.output.as_text().contains(PROBE_WIRE));

        let mut tools = serde_json::json!([]);
        mcp.extend_tools(&mut tools, ToolDeferral::Client);
        assert!(
            tool_names(&tools).contains(&PROBE_WIRE),
            "searched tool must join the next request"
        );
    }

    #[test_case(serde_json::json!({"query": "  "}) ; "blank_query")]
    #[test_case(serde_json::json!({}) ; "missing_query")]
    #[tokio::test]
    async fn tool_search_bad_query_is_error_event(input: Value) {
        let done = dispatch(
            &mcp_ctx(&stub_mcp(&[PROBE_QUALIFIED])),
            TOOL_SEARCH_TOOL_NAME,
            &input,
        )
        .await;
        assert!(done.is_error);
        assert_eq!(done.output.as_text(), crate::mcp::SEARCH_EMPTY_QUERY);
    }

    /// Lua draws a batch child from `routed_view`, so the standalone call
    /// must emit the same summary and body format.
    #[test_case(TOOL_SEARCH_TOOL_NAME, search_input(), SEARCH_QUERY,     true  ; "tool_search_shows_query_as_markdown")]
    #[test_case(PROBE_WIRE,            json!({}),      "mcp: srv.probe", false ; "mcp_tool_shows_qualified_name_as_plain")]
    #[tokio::test]
    async fn routed_view_matches_the_dispatched_call(
        name: &str,
        input: Value,
        summary: &str,
        markdown: bool,
    ) {
        let view = routed_view(name, &input).expect("routed name");
        assert_eq!(view.summary, summary);
        assert_eq!(view.markdown, markdown);

        let (tx, mut events) = unbounded_channel();
        let ctx = with_mcp(
            stub_ctx_with(Some(&EventSender::new(tx, 0)), None),
            &stub_mcp(&[PROBE_QUALIFIED]),
        );
        let done = dispatch(&ctx, name, &input).await;
        let start = iter::from_fn(|| events.try_recv().ok())
            .find_map(|envelope| match envelope.event {
                AgentEvent::ToolStart(start) => Some(start),
                _ => None,
            })
            .expect("ToolStart is emitted");
        assert_eq!(start.summary, view.summary);
        assert_eq!(done.output.is_markdown(), view.markdown);
    }

    #[tokio::test]
    async fn calling_deferred_mcp_tool_loads_it_and_records_the_load_in_its_result() {
        let mcp = stub_mcp(&[PROBE_QUALIFIED]);
        let done = dispatch(&mcp_ctx(&mcp), PROBE_WIRE, &serde_json::json!({})).await;
        assert_eq!(done.tool.as_ref(), PROBE_QUALIFIED, "must route to MCP");
        assert_eq!(done.output.loaded_tools(), [PROBE_WIRE]);

        let mut tools = serde_json::json!([]);
        mcp.extend_tools(&mut tools, ToolDeferral::Client);
        assert_eq!(
            tool_names(&tools),
            vec![PROBE_WIRE],
            "called tool must join the next request"
        );
    }

    /// `McpSession::new` rebuilds the loaded set from history, which holds no
    /// nested call, so loading one here would make the live tool array differ
    /// from the resumed one.
    #[test_case(PROBE_WIRE, serde_json::json!({}), PROBE_QUALIFIED ; "tool_call")]
    #[test_case(TOOL_SEARCH_TOOL_NAME, serde_json::json!({"query": "probe"}), TOOL_SEARCH_TOOL_NAME ; "tool_search")]
    #[tokio::test]
    async fn nested_call_reaches_mcp_without_loading_anything(
        name: &str,
        input: Value,
        routed: &str,
    ) {
        let mcp = stub_mcp(&[PROBE_QUALIFIED]);
        let done = dispatch_nested(&mcp_ctx(&mcp), name, &input).await;
        assert_eq!(done.tool.as_ref(), routed, "must route to MCP");
        assert!(done.output.loaded_tools().is_empty());

        let mut tools = serde_json::json!([]);
        mcp.extend_tools(&mut tools, ToolDeferral::Client);
        assert_eq!(
            tool_names(&tools),
            vec![TOOL_SEARCH_TOOL_NAME],
            "a nested call must not change the next request"
        );
    }

    #[tokio::test]
    async fn local_tool_named_tool_search_shadows_mcp_search() {
        let mcp = stub_mcp(&[PROBE_QUALIFIED]);
        let ctx = with_mcp(
            local_ctx(TOOL_SEARCH_TOOL_NAME, |_| Ok("local wins".into())),
            &mcp,
        );
        let done = dispatch(
            &ctx,
            TOOL_SEARCH_TOOL_NAME,
            &serde_json::json!({"query": "probe"}),
        )
        .await;
        assert_eq!(done.output.as_text(), "local wins");
    }

    #[test]
    fn telemetry_source_names_the_plugin_for_registry_tools() {
        let mut ctx = mcp_ctx(&stub_mcp(&[PROBE_QUALIFIED, OTHER_QUALIFIED]));
        ctx.registry = registry_with(&[PROBE_WIRE]);
        assert_eq!(resolve(&ctx, PROBE_WIRE).route.source(), TEST_PLUGIN_SOURCE);
        assert_eq!(resolve(&ctx, OTHER_WIRE).route.source(), SOURCE_MCP);
    }

    #[test]
    fn resolve_prefers_local_over_registry_and_registry_over_mcp() {
        let mcp = stub_mcp(&[PROBE_QUALIFIED]);
        let mut ctx = with_mcp(local_ctx(PROBE_WIRE, |_| Ok(String::new())), &mcp);
        ctx.registry = registry_with(&[PROBE_WIRE]);

        assert!(matches!(resolve(&ctx, PROBE_WIRE).route, Route::Local(_)));

        ctx.local_tools = Arc::default();
        assert!(matches!(resolve(&ctx, PROBE_WIRE).route, Route::Native(_)));

        ctx.registry = Arc::new(ToolRegistry::new());
        assert!(matches!(resolve(&ctx, PROBE_WIRE).route, Route::Mcp(..)));
    }

    fn callable_names(ctx: &ToolContext) -> Vec<String> {
        callable(ctx).into_iter().map(|c| c.name).collect()
    }

    /// A deferred MCP tool is missing from the request's tool array and is still
    /// a name the sandbox may bind.
    #[test]
    fn callable_lists_host_and_deferred_mcp_names() {
        let mcp = stub_mcp(&[PROBE_QUALIFIED, OTHER_QUALIFIED]);
        let ctx = with_mcp(local_ctx(CLIENT_NAME, |_| Ok(String::new())), &mcp);
        assert_eq!(
            callable_names(&ctx),
            [CLIENT_NAME, OTHER_WIRE, PROBE_WIRE, TOOL_SEARCH_TOOL_NAME]
        );
    }

    /// A shadowed name appears once, described by whatever `resolve` picks:
    /// listing it under the loser's audience is how a script gets handed a tool
    /// its own audience was denied.
    #[test]
    fn callable_describes_a_shadowed_name_by_what_dispatch_runs() {
        let mcp = stub_mcp(&[PROBE_QUALIFIED]);
        let mut ctx = with_mcp(local_ctx(PROBE_WIRE, |_| Ok(String::new())), &mcp);
        ctx.registry = registry_with(&[PROBE_WIRE]);

        let probe = |ctx: &ToolContext| {
            let all = callable(ctx);
            assert_eq!(all.iter().filter(|c| c.name == PROBE_WIRE).count(), 1);
            all.into_iter()
                .find(|c| c.name == PROBE_WIRE)
                .expect("the name is dispatchable")
        };
        assert_eq!(probe(&ctx).source, SOURCE_LOCAL);

        ctx.local_tools = Arc::default();
        let native = probe(&ctx);
        assert_eq!(native.source, SOURCE_NATIVE);
        assert!(native.schema.is_some(), "registry tools carry their schema");
    }

    /// The sandbox gets the same tools the request's array does. Otherwise a
    /// tool the user disabled, or one the host cannot service (ACP without
    /// form elicitation drops `question`), comes back through a script.
    #[tokio::test]
    async fn callable_drops_what_the_requests_filter_dropped() {
        let mut ctx = stub_ctx();
        ctx.registry = registry_with(&[PROBE_WIRE, OTHER_WIRE]);
        let tools = RequestTools::build(
            &ctx.registry,
            &Vars::new(),
            &ctx.model,
            &ctx.config,
            &[PROBE_WIRE],
            false,
            false,
        )
        .await;
        ctx.tool_filter = Arc::clone(tools.filter());

        assert_eq!(tool_names(tools.definitions()), [OTHER_WIRE]);
        assert_eq!(callable_names(&ctx), [OTHER_WIRE]);
    }

    /// The filter gates dispatch, not only the list the sandbox sees, or a
    /// plugin pricing a session by the array it hands over would pay for less
    /// than the session reaches.
    #[tokio::test]
    async fn dispatch_refuses_a_registry_name_the_filter_left_out() {
        let mut ctx = stub_ctx();
        ctx.registry = registry_with(&[PROBE_WIRE, OTHER_WIRE]);
        ctx.tool_filter = Arc::new(ToolFilter::Only(vec![OTHER_WIRE.to_owned()]));

        let done = dispatch(&ctx, PROBE_WIRE, &serde_json::json!({})).await;

        assert!(done.is_error);
        assert!(done.output.as_text().starts_with(UNKNOWN_TOOL_PREFIX));
    }

    /// A host that trims the array it publishes (a Lua caller passing `except`)
    /// has answered for the sandbox too, because the filter comes off that same
    /// array.
    #[test]
    fn callable_drops_a_name_the_published_array_left_out() {
        let mut ctx = stub_ctx();
        ctx.registry = registry_with(&[PROBE_WIRE, OTHER_WIRE]);
        let tools = RequestTools::assembled(
            serde_json::json!([{ TOOL_NAME_FIELD: OTHER_WIRE }]),
            &ctx.config,
            &ctx.model,
        );
        ctx.tool_filter = Arc::clone(tools.filter());

        assert_eq!(callable_names(&ctx), [OTHER_WIRE]);
    }

    /// Losing on audience is not the same as freeing the name: MCP publishing
    /// the wire name of a gated registry tool must not become a way around it.
    #[test]
    fn mcp_cannot_republish_a_name_the_registry_gated() {
        let mut ctx = mcp_ctx(&stub_mcp(&[PROBE_QUALIFIED]));
        ctx.registry = registered(mock_tool(PROBE_WIRE, ToolAudience::MAIN));
        ctx.audience = ToolAudience::GENERAL_SUB;
        assert!(!callable_names(&ctx).contains(&PROBE_WIRE.to_owned()));
    }

    /// A host tool this session's audience excludes is not a callable name, even
    /// though `resolve` would route to it.
    #[test]
    fn callable_drops_names_this_audience_cannot_reach() {
        let mut ctx = stub_ctx();
        ctx.local_tools = Arc::new(HashMap::from([(
            CLIENT_NAME.to_owned(),
            local_tool(ToolAudience::MAIN, |_, _| {
                Box::pin(async { Ok(String::new()) })
            }),
        )]));
        assert_eq!(callable_names(&ctx), [CLIENT_NAME]);

        ctx.audience = ToolAudience::GENERAL_SUB;
        assert!(callable_names(&ctx).is_empty());
    }

    #[test_case("srv.get_docs", "srv__get_docs", None                  ; "identifier_needs_no_alias")]
    #[test_case("srv.get-docs", "srv__get-docs", Some("srv__get_docs") ; "hyphen_becomes_underscore")]
    fn alias_is_set_only_when_the_name_is_not_an_identifier(
        qualified: &str,
        wire: &str,
        expected: Option<&str>,
    ) {
        let ctx = mcp_ctx(&stub_mcp(&[qualified]));
        let entry = callable(&ctx)
            .into_iter()
            .find(|c| c.name == wire)
            .expect("the published tool is callable");
        assert_eq!(entry.alias.as_deref(), expected);
    }

    /// Two names collapsing onto one alias would silently point a caller at the
    /// wrong tool, so neither gets one.
    #[test]
    fn colliding_aliases_are_dropped() {
        let ctx = mcp_ctx(&stub_mcp(&["srv.get-docs", "srv.get_docs"]));
        assert!(callable(&ctx).iter().all(|c| c.alias.is_none()));
    }

    /// The model only fixes names it recognizes, so it hears back what it sent.
    #[test_case(None, "nonexistent.tool", false ; "without_mcp")]
    #[test_case(Some(PROBE_QUALIFIED), OTHER_WIRE, true ; "unpublished_wire_name")]
    #[tokio::test]
    async fn unknown_tool_errors_and_echoes_the_name_verbatim(
        published: Option<&str>,
        name: &str,
        server_gone: bool,
    ) {
        let mcp = published.map(|tool| stub_mcp(&[tool]));
        let ctx = match &mcp {
            Some(mcp) => mcp_ctx(mcp),
            None => stub_ctx(),
        };
        let done = dispatch(&ctx, name, &serde_json::json!({})).await;
        assert!(done.is_error);
        assert_eq!(done.tool.as_ref(), UNKNOWN_MCP);
        let text = done.output.as_text();
        assert!(text.starts_with(UNKNOWN_TOOL_PREFIX), "got: {text}");
        assert!(text.contains(name), "got: {text}");
        assert_eq!(text.contains(MCP_SERVER_GONE), server_gone, "got: {text}");
        assert_eq!(
            text.contains(NOT_CALLABLE_HERE),
            !server_gone,
            "got: {text}"
        );
    }

    const PROBE_TOOL: &str = "probe";
    const PARALLEL_IDS: [&str; 2] = ["call_a", "call_b"];

    /// What one model call saw of its own context while it ran.
    struct CallView {
        id: String,
        cancel: CancelToken,
        scope: Arc<CallScope>,
        cancelled_while_running: bool,
    }

    fn probe_turn(ids: &[&str]) -> StreamResponse {
        StreamResponse {
            message: Message {
                role: Role::Assistant,
                content: ids
                    .iter()
                    .map(|id| ContentBlock::tool_use(*id, PROBE_TOOL, json!({ "id": id })))
                    .collect(),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Runs one model turn of {ids} under {run}, with {on_call} inside each call.
    async fn run_turn(
        ids: &[&str],
        run: CancelToken,
        on_call: impl Fn(&ToolContext) + Send + Sync + 'static,
    ) -> Vec<CallView> {
        let (tx, _rx) = unbounded_channel::<Envelope>();
        let event_tx = EventSender::new(tx, 0);
        let mut ctx = stub_ctx_with(Some(&event_tx), None);
        ctx.cancel = run;
        let views = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&views);
        ctx.local_tools = Arc::new(HashMap::from([(
            PROBE_TOOL.to_owned(),
            local_tool(ToolAudience::all(), move |_input, call_ctx: ToolContext| {
                on_call(&call_ctx);
                record.lock().unwrap().push(CallView {
                    id: call_ctx.tool_use_id.clone().unwrap(),
                    cancel: call_ctx.cancel.clone(),
                    scope: call_ctx.call.clone().unwrap(),
                    cancelled_while_running: call_ctx.cancel.is_cancelled(),
                });
                Box::pin(async { Ok(String::new()) })
            }),
        )]));

        process_tool_calls(
            probe_turn(ids),
            &mut RecentCalls::new(),
            &mut History::new(Vec::new()),
            &ctx,
        )
        .await
        .unwrap();
        std::mem::take(&mut *views.lock().unwrap())
    }

    fn malformed_response() -> StreamResponse {
        StreamResponse {
            message: Message {
                role: Role::Assistant,
                content: vec![ContentBlock::invalid_tool_use(
                    "bad",
                    PROBE_TOOL,
                    PARSE_ERROR.to_owned(),
                )],
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn malformed_arguments_answer_with_an_error_and_never_run_the_tool() {
        let (tx, mut rx) = unbounded_channel::<Envelope>();
        let event_tx = EventSender::new(tx, 0);
        let mut ctx = stub_ctx_with(Some(&event_tx), None);
        let executed = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&executed);
        ctx.local_tools = Arc::new(HashMap::from([(
            PROBE_TOOL.to_owned(),
            local_tool(ToolAudience::all(), move |_input, _ctx| {
                flag.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(String::new()) })
            }),
        )]));

        process_tool_calls(
            malformed_response(),
            &mut RecentCalls::new(),
            &mut History::new(Vec::new()),
            &ctx,
        )
        .await
        .unwrap();

        assert!(!executed.load(Ordering::SeqCst), "the tool must not run");
        let done = iter::from_fn(|| rx.try_recv().ok())
            .find_map(|env| match env.event {
                AgentEvent::ToolDone(done) => Some(done),
                _ => None,
            })
            .expect("an error result");
        assert!(done.is_error);
        let text = done.output.as_text();
        assert!(text.starts_with(INVALID_ARGUMENTS_PREFIX), "got: {text}");
        assert!(text.contains(PARSE_ERROR), "got: {text}");
    }

    /// Malformed calls hash as `{}`, so an identical broken retry still counts
    /// toward the doom loop.
    #[tokio::test]
    async fn repeated_malformed_arguments_trip_the_doom_loop() {
        let (tx, mut rx) = unbounded_channel::<Envelope>();
        let event_tx = EventSender::new(tx, 0);
        let ctx = stub_ctx_with(Some(&event_tx), None);
        let mut recent_calls = RecentCalls::new();
        let mut history = History::new(Vec::new());

        for attempt in 1..=DOOM_LOOP_THRESHOLD {
            process_tool_calls(malformed_response(), &mut recent_calls, &mut history, &ctx)
                .await
                .unwrap();
            let text = iter::from_fn(|| rx.try_recv().ok())
                .find_map(|env| match env.event {
                    AgentEvent::ToolDone(done) => Some(done.output.as_text()),
                    _ => None,
                })
                .expect("a tool result");
            if attempt == DOOM_LOOP_THRESHOLD {
                assert_eq!(text, DOOM_LOOP_MESSAGE);
            } else {
                assert!(text.starts_with(INVALID_ARGUMENTS_PREFIX), "got: {text}");
            }
        }
    }

    #[tokio::test]
    async fn parallel_calls_each_get_their_own_scope_and_token_that_ends_with_the_call() {
        let (_run_trigger, run) = CancelToken::new();
        let views = run_turn(&PARALLEL_IDS, run.clone(), |_| {}).await;

        assert_eq!(views.len(), PARALLEL_IDS.len());
        for view in &views {
            assert_eq!(view.scope.id(), view.id);
            assert!(view.cancel.same_as(view.scope.cancel()));
            assert!(!view.cancelled_while_running);
            assert!(view.cancel.is_cancelled());
        }
        assert!(!Arc::ptr_eq(&views[0].scope, &views[1].scope));
        assert!(!run.is_cancelled(), "a call ending must not end the run");
    }

    /// Results keep the model's call order whatever order the calls finish
    /// in, and a panicking call still answers, so the turn can go on.
    #[tokio::test]
    async fn results_keep_call_order_and_a_panicking_call_still_answers() {
        const SLOW_ID: &str = "slow";
        const PANICKING_ID: &str = "boom";
        const FAST_ID: &str = "fast";
        const SLOW_DELAY: Duration = Duration::from_millis(50);
        const PANIC_MESSAGE: &str = "probe exploded";

        let (tx, _rx) = unbounded_channel::<Envelope>();
        let event_tx = EventSender::new(tx, 0);
        let mut ctx = stub_ctx_with(Some(&event_tx), None);
        ctx.local_tools = Arc::new(HashMap::from([(
            PROBE_TOOL.to_owned(),
            local_tool(ToolAudience::all(), |input, _ctx| {
                Box::pin(async move {
                    match input["id"].as_str() {
                        Some(SLOW_ID) => {
                            tokio::time::sleep(SLOW_DELAY).await;
                            Ok(SLOW_ID.to_owned())
                        }
                        Some(PANICKING_ID) => panic!("{PANIC_MESSAGE}"),
                        _ => Ok(FAST_ID.to_owned()),
                    }
                })
            }),
        )]));
        let mut history = History::new(Vec::new());

        process_tool_calls(
            probe_turn(&[SLOW_ID, PANICKING_ID, FAST_ID]),
            &mut RecentCalls::new(),
            &mut history,
            &ctx,
        )
        .await
        .unwrap();

        let results = history.as_slice().last().unwrap();
        let answers: Vec<(&str, bool, &str)> = results
            .content
            .iter()
            .map(|block| match block {
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                    ..
                } => (tool_use_id.as_str(), *is_error, content.as_str()),
                other => panic!("not a tool result: {other:?}"),
            })
            .collect();
        assert_eq!(
            answers
                .iter()
                .map(|(id, is_error, _)| (*id, *is_error))
                .collect::<Vec<_>>(),
            [(SLOW_ID, false), (PANICKING_ID, true), (FAST_ID, false)]
        );
        assert!(answers[1].2.contains(PANIC_MESSAGE), "{}", answers[1].2);
    }

    #[tokio::test]
    async fn cancelling_the_run_cancels_an_unmoved_call() {
        let (run_trigger, run) = CancelToken::new();
        let run_trigger = Mutex::new(Some(run_trigger));
        let views = run_turn(&PARALLEL_IDS[..1], run, move |_| {
            if let Some(trigger) = run_trigger.lock().unwrap().take() {
                trigger.cancel();
            }
        })
        .await;

        assert!(views[0].cancelled_while_running);
    }
}

#[cfg(test)]
mod telemetry_tests {
    use test_case::test_case;

    use super::*;

    const BEFORE: &str = "a\nb\nc\n";
    const AFTER: &str = "a\nB\nc\nd\n";
    /// Under `DIFF_TIMEOUT` a stalled CI runner gets the coarser counts.
    const NO_TIMEOUT: Duration = Duration::MAX;

    #[test_case("operation was cancelled", ERROR_CANCELLED; "cancelled")]
    #[test_case("command timed out after 120s", ERROR_TIMEOUT; "timed_out")]
    #[test_case("permission denied: bash", ERROR_DENIED; "denied")]
    #[test_case("no such file or directory", ERROR_NOT_FOUND; "missing_file")]
    #[test_case("invalid input: expected a string", ERROR_INVALID_INPUT; "invalid")]
    #[test_case("boom", ERROR_OTHER; "fallback")]
    fn errors_bucket_into_low_cardinality_types(text: &str, expected: &str) {
        assert_eq!(classify_error(text), expected);
    }

    #[test]
    fn diffs_count_added_and_removed_lines() {
        assert_eq!(changed_lines(BEFORE, AFTER, NO_TIMEOUT), (2, 1));
        assert_eq!(changed_lines(BEFORE, BEFORE, NO_TIMEOUT), (0, 0));
    }
}
