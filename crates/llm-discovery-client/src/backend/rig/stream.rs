//! The streamed chat call: rig's `Streamed` events mapped to [`ChatEvent`]s (D11, D27).
//!
//! - **D11:** tool-call ordinals are assigned here, 0, 1, ... in order of first appearance. rig's part
//!   number counts every part of the reply (text and reasoning too) and is never used as an index. The
//!   mapper keys its state by part in a map, so a server-supplied number, however large, never sizes a
//!   `Vec`. The call id appears only in [`ChatEvent::ToolCallEnd`], where rig has it.
//! - **D27:** at most 128 tool calls and 128 parts (rig's "choices") per reply, and 1 MiB of arguments per
//!   call. A violation ends the stream with `TooLarge`, and dropping the rig stream closes the connection.
//!   The bytes of the whole stream are bounded by the transport (`max_stream_bytes`), which also bounds
//!   what the final response accumulates: text and reasoning cannot outgrow the bytes that carried them.
//! - **Cancellation:** there is no spawned task. The mapper owns rig's stream, so dropping the
//!   [`ChatStream`] drops the body and closes the connection.
//! - **Errors** arrive in-band and end the stream. A stream that ends without the provider's end is
//!   `Truncated`.

use std::collections::{HashMap, VecDeque};

use futures_util::StreamExt;
use rig_core::completion::CompletionResponse;
use rig_core::completion::FinishReason as RigFinish;
use rig_core::driver::DynModel;
use rig_core::operation::Completion;
use rig_core::streaming::{Item, PartKind, StreamEvent, Streamed};
use serde_json::Value;

use super::convert::{self, ErrorContext};
use crate::chat::{ChatEvent, ChatRequest, ChatResponse, ChatStream, FinishReason, Usage};
use crate::error::{ClientError, MAX_TEXT_BYTES, Scrubber};
use crate::key::ApiKey;
use crate::message::{AiMessage, ToolCall};
use crate::options::Protocol;

/// Tool calls per reply (D27).
pub(super) const MAX_TOOL_CALLS: usize = 128;
/// Parts ("choices") per reply (D27).
pub(super) const MAX_PARTS: usize = 128;
/// Bytes of arguments per tool call (D27).
pub(super) const MAX_ARGUMENT_BYTES: usize = 1 << 20;

/// What the stream needs of its client after the call returns: owned, because the stream outlives the
/// borrow of the backend.
struct Owned {
    origin: String,
    model: String,
    key: Option<ApiKey>,
}

impl Owned {
    fn context(&self) -> ErrorContext<'_> {
        ErrorContext {
            origin: &self.origin,
            model: &self.model,
            key: self.key.as_ref(),
        }
    }

    fn scrub(&self) -> Scrubber<'_> {
        Scrubber::new(self.key.as_ref())
    }

    fn too_large(&self, limit: usize, what: &'static str) -> ClientError {
        ClientError::too_large(&self.origin, &self.model, limit, what)
    }

    fn decode(&self, reason: &str) -> ClientError {
        ClientError::decode(&self.origin, Some(&self.model), reason, self.scrub())
    }
}

/// What a part of the reply is, as far as the mapper needs to know.
enum Part {
    Text,
    Reasoning,
    Tool {
        /// The ordinal the adapter assigned.
        ordinal: usize,
        /// Bytes of arguments so far.
        bytes: usize,
    },
    /// An image or an opaque provider item: nothing is surfaced for it.
    Other,
}

/// The state of one streamed reply.
struct State {
    rig: Option<Streamed<Completion>>,
    owned: Owned,
    parts: HashMap<usize, Part>,
    tool_calls: usize,
    ready: VecDeque<Result<ChatEvent, ClientError>>,
    finished: bool,
}

impl State {
    fn new(owned: Owned, opened: Result<Streamed<Completion>, ClientError>) -> Self {
        let (rig, ready, finished) = match opened {
            Ok(rig) => (Some(rig), VecDeque::new(), false),
            Err(error) => (None, VecDeque::from([Err(error)]), true),
        };
        Self {
            rig,
            owned,
            parts: HashMap::new(),
            tool_calls: 0,
            ready,
            finished,
        }
    }

    /// Pulls the next item from rig and queues whatever it maps to.
    async fn advance(&mut self) {
        let Some(rig) = self.rig.as_mut() else {
            self.finished = true;
            return;
        };
        match rig.next().await {
            Some(Ok(item)) => self.item(item),
            Some(Err(error)) => {
                let error = convert::map_error(&error, &self.owned.context());
                self.fail(error);
            }
            None => self.conclude().await,
        }
    }

    /// Queues `error` as the last item and drops rig's stream, which closes the connection.
    fn fail(&mut self, error: ClientError) {
        self.ready.push_back(Err(error));
        self.rig = None;
        self.finished = true;
    }

    /// The provider ended the reply: fold it into the final response.
    async fn conclude(&mut self) {
        let Some(rig) = self.rig.take() else {
            self.finished = true;
            return;
        };
        self.finished = true;
        let event = match rig.finish().await {
            Ok(response) => response_of(&response, &self.owned).map(ChatEvent::Done),
            Err(error) => Err(convert::map_error(&error, &self.owned.context())),
        };
        self.ready.push_back(event);
    }

    fn item(&mut self, item: Item<StreamEvent>) {
        let Item::Event(event) = item else {
            // A payload the decoder does not model: nothing to surface.
            tracing::debug!(operation = "stream", "an unmodelled payload was skipped");
            return;
        };
        match event {
            StreamEvent::Start { part, kind, name } => self.start(part.index(), kind, name),
            StreamEvent::Text { text, .. } => {
                if !text.is_empty() {
                    self.ready.push_back(Ok(ChatEvent::TextDelta(text)));
                }
            }
            StreamEvent::Reasoning { text, .. } => {
                if !text.is_empty() {
                    self.ready.push_back(Ok(ChatEvent::ReasoningDelta(text)));
                }
            }
            StreamEvent::Arguments { part, json } => self.arguments(part.index(), json),
            StreamEvent::End { content, .. } => {
                if let Some(call) = content.as_tool_call() {
                    self.ready
                        .push_back(Ok(ChatEvent::ToolCallEnd(tool_call(call))));
                }
            }
        }
    }

    fn start(
        &mut self,
        key: usize,
        kind: PartKind,
        name: Option<rig_core::completion::message::ToolName>,
    ) {
        // Tool calls are checked first: they are the more specific limit, and every tool call is also a part.
        if matches!(kind, PartKind::ToolCall) && self.tool_calls >= MAX_TOOL_CALLS {
            let error = self.owned.too_large(MAX_TOOL_CALLS, "tool calls per reply");
            return self.fail(error);
        }
        if self.parts.len() >= MAX_PARTS {
            let error = self.owned.too_large(MAX_PARTS, "parts per reply");
            return self.fail(error);
        }
        let state = match kind {
            PartKind::Text => Part::Text,
            PartKind::Reasoning => Part::Reasoning,
            PartKind::ToolCall => {
                let ordinal = self.tool_calls;
                self.tool_calls += 1;
                let name = name.map(|n| n.as_str().to_owned()).unwrap_or_default();
                self.ready
                    .push_back(Ok(ChatEvent::tool_call_start(ordinal, name)));
                Part::Tool { ordinal, bytes: 0 }
            }
            _ => Part::Other,
        };
        self.parts.insert(key, state);
    }

    fn arguments(&mut self, key: usize, json: String) {
        let Some(Part::Tool { ordinal, bytes }) = self.parts.get_mut(&key) else {
            let error = self
                .owned
                .decode("a tool-call fragment for an unknown call");
            return self.fail(error);
        };
        *bytes = bytes.saturating_add(json.len());
        if *bytes > MAX_ARGUMENT_BYTES {
            let error = self
                .owned
                .too_large(MAX_ARGUMENT_BYTES, "tool-call arguments");
            return self.fail(error);
        }
        if !json.is_empty() {
            let index = *ordinal;
            self.ready
                .push_back(Ok(ChatEvent::tool_call_delta(index, json)));
        }
    }
}

/// A tool call as the crate's own type. Arguments that were not a JSON object come through as the text
/// the model sent, which `ToolCall::arguments_as` parses (and reports) like any other.
fn tool_call(call: &rig_core::completion::message::ToolCall) -> ToolCall {
    let arguments = match &call.function.invalid_arguments {
        Some(text) => Value::String(text.clone()),
        None => Value::Object(call.function.arguments.clone()),
    };
    ToolCall::new(call.id.to_string(), call.function.name.as_str(), arguments)
}

fn finish_reason(
    finish: Option<RigFinish>,
    has_tool_calls: bool,
    scrub: &Scrubber<'_>,
) -> FinishReason {
    match finish {
        Some(RigFinish::Stop) | None if has_tool_calls => FinishReason::ToolCalls,
        Some(RigFinish::Stop) | None => FinishReason::Stop,
        Some(RigFinish::Length) => FinishReason::Length,
        Some(RigFinish::ToolCalls) => FinishReason::ToolCalls,
        Some(RigFinish::ContentFilter) => FinishReason::ContentFilter,
        Some(RigFinish::Other(reason)) => FinishReason::Other(scrub.clean(&reason, MAX_TEXT_BYTES)),
        Some(_) => FinishReason::Other("unknown".to_owned()),
    }
}

/// The final response of a streamed reply.
fn response_of(response: &CompletionResponse, owned: &Owned) -> Result<ChatResponse, ClientError> {
    if let Some(reason) = &response.error {
        return Err(ClientError::backend(&owned.origin, reason, owned.scrub()));
    }
    let reasoning = response.reasoning();
    let mut message = AiMessage::new(response.text());
    message.reasoning = (!reasoning.is_empty()).then_some(reasoning);
    // A call the provider cut off (a `length` finish in the middle of its arguments) never completed, so it is
    // not handed back as a call to run; the `Length` finish reason tells the caller why.
    let cut_off: Vec<_> = response.cut_off_calls().map(|call| &call.id).collect();
    message.tool_calls = response
        .tool_calls()
        .filter(|call| !cut_off.contains(&&call.id))
        .map(tool_call)
        .collect();
    let finish = finish_reason(
        response.finish_reason(),
        !message.tool_calls.is_empty(),
        &owned.scrub(),
    );
    let mut out = ChatResponse::new(message, finish);
    let usage = &response.usage;
    if usage.input_tokens.is_some()
        || usage.output_tokens.is_some()
        || usage.reasoning_tokens.is_some()
    {
        let mut counts = Usage::new(usage.input_tokens, usage.output_tokens);
        counts.reasoning_tokens = usage.reasoning_tokens;
        out = out.with_usage(counts);
    }
    Ok(out)
}

/// Streams `request` through `model`. Errors arrive in-band. The request is mapped and the stream opened
/// here; the connection is made when the stream is first polled.
pub(super) fn stream(
    model: &DynModel<Completion>,
    request: ChatRequest,
    protocol: Protocol,
    ctx: ErrorContext<'_>,
) -> ChatStream {
    let owned = Owned {
        origin: ctx.origin.to_owned(),
        model: ctx.model.to_owned(),
        key: ctx.key.cloned(),
    };
    let opened = convert::request(&request, protocol).and_then(|mapped| {
        model
            .stream(mapped)
            .map_err(|error| convert::map_error(&error, &owned.context()))
    });
    // D31: the operation, origin, model and protocol; never a body, a query or the key.
    tracing::debug!(
        operation = "stream",
        origin = %owned.origin,
        model = %owned.model,
        protocol = ?protocol,
        "sending"
    );
    let state = State::new(owned, opened);
    ChatStream::from_stream(futures_util::stream::unfold(
        state,
        |mut state| async move {
            loop {
                if let Some(event) = state.ready.pop_front() {
                    return Some((event, state));
                }
                if state.finished {
                    return None;
                }
                state.advance().await;
            }
        },
    ))
}
