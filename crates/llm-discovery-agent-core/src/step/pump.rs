//! The stream pump (D93): one spawned task per model attempt that owns the `ChatStream` and the origin permit
//! and moves events into a bounded, coalescing buffer.
//!
//! - Consecutive text deltas merge into the last entry, so do reasoning deltas, and tool-call deltas merge per
//!   call index. Text costs one slot per run of deltas, however many the server sends.
//! - The buffer is bounded by `StreamBuffer`. When it is full the pump stops reading, so back-pressure reaches
//!   this socket only. If it stays full for the stall timeout, the pump drops the stream and the permit and the
//!   consumer sees [`End::Stalled`].
//! - When the server finishes (or fails) the stream and the permit are dropped at once, whether or not the
//!   consumer has read the buffer.
//! - Dropping the [`Pump`] aborts the task.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use llm_discovery_client::{ChatEvent, ChatResponse, ChatStream, ClientError, ToolCall};
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::config::StreamBuffer;
use crate::pool::iface::Permit;

/// One buffered model event.
#[derive(Debug)]
pub(crate) enum Entry {
    /// Coalesced reply text.
    Text(String),
    /// Coalesced reasoning text.
    Reasoning(String),
    /// A tool call began.
    ToolStart { index: usize, name: String },
    /// Coalesced argument text of one call.
    ToolDelta { index: usize, arguments: String },
    /// A tool call is complete.
    ToolEnd(ToolCall),
    /// The reply is complete.
    Done(ChatResponse),
}

impl Entry {
    fn text_bytes(&self) -> usize {
        match self {
            Self::Text(text) | Self::Reasoning(text) => text.len(),
            _ => 0,
        }
    }
}

/// How the stream ended.
#[derive(Debug)]
pub(crate) enum End {
    /// The server finished (a `Done` entry came before, or the stream just ended).
    Finished,
    /// The stream failed.
    Failed(ClientError),
    /// The buffer stayed full for the stall timeout (D93).
    Stalled,
}

/// What [`Pump::next`] yields.
#[derive(Debug)]
pub(crate) enum Item {
    /// A buffered event.
    Entry(Entry),
    /// The end; delivered once the buffer is empty, then again as `Finished`.
    End(End),
}

#[derive(Default)]
struct State {
    entries: VecDeque<Entry>,
    text_bytes: usize,
    end: Option<End>,
    delivered_end: bool,
}

struct Shared {
    state: Mutex<State>,
    data: Notify,
    space: Notify,
    limits: StreamBuffer,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn is_full(&self, state: &State) -> bool {
        state.entries.len() >= self.limits.max_events.get()
            || state.text_bytes >= self.limits.max_text_bytes.get()
    }

    fn push(&self, entry: Entry) {
        let mut state = self.lock();
        state.text_bytes += entry.text_bytes();
        match (state.entries.back_mut(), entry) {
            (Some(Entry::Text(last)), Entry::Text(more))
            | (Some(Entry::Reasoning(last)), Entry::Reasoning(more)) => last.push_str(&more),
            (
                Some(Entry::ToolDelta {
                    index: last_index,
                    arguments,
                }),
                Entry::ToolDelta {
                    index,
                    arguments: more,
                },
            ) if *last_index == index => arguments.push_str(&more),
            (_, entry) => state.entries.push_back(entry),
        }
        drop(state);
        self.data.notify_one();
    }

    fn finish(&self, end: End) {
        self.lock().end = Some(end);
        self.data.notify_one();
    }
}

/// A running pump. Dropping it aborts the task, which drops the stream and the permit.
pub(crate) struct Pump {
    shared: Arc<Shared>,
    task: JoinHandle<()>,
}

impl Pump {
    /// Starts the pump on the current tokio runtime. It owns `stream` and `permit`.
    pub(crate) fn spawn(
        stream: ChatStream,
        permit: Permit,
        limits: StreamBuffer,
        stall: Duration,
    ) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            data: Notify::new(),
            space: Notify::new(),
            limits,
        });
        let task = tokio::spawn(drive(Arc::clone(&shared), stream, permit, stall));
        Self { shared, task }
    }

    /// The next buffered event, or the end. Waits while the buffer is empty and the stream is running.
    pub(crate) async fn next(&self) -> Item {
        loop {
            {
                let mut state = self.shared.lock();
                if let Some(entry) = state.entries.pop_front() {
                    state.text_bytes = state.text_bytes.saturating_sub(entry.text_bytes());
                    drop(state);
                    self.shared.space.notify_one();
                    return Item::Entry(entry);
                }
                if let Some(end) = state.end.take() {
                    state.delivered_end = true;
                    return Item::End(end);
                }
                if state.delivered_end {
                    return Item::End(End::Finished);
                }
            }
            self.shared.data.notified().await;
        }
    }
}

impl Drop for Pump {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Waits until the buffer has room. `false` when it stayed full for `stall`.
async fn wait_for_space(shared: &Shared, stall: Duration) -> bool {
    let deadline = Instant::now() + stall;
    loop {
        {
            let state = shared.lock();
            if !shared.is_full(&state) {
                return true;
            }
        }
        if tokio::time::timeout_at(deadline, shared.space.notified())
            .await
            .is_err()
        {
            let state = shared.lock();
            return !shared.is_full(&state);
        }
    }
}

async fn drive(shared: Arc<Shared>, mut stream: ChatStream, permit: Permit, stall: Duration) {
    let end = loop {
        if !wait_for_space(&shared, stall).await {
            break End::Stalled;
        }
        match stream.next().await {
            None => break End::Finished,
            Some(Err(error)) => break End::Failed(error),
            Some(Ok(event)) => {
                let done = matches!(event, ChatEvent::Done(_));
                match event {
                    ChatEvent::TextDelta(text) => shared.push(Entry::Text(text)),
                    ChatEvent::ReasoningDelta(text) => shared.push(Entry::Reasoning(text)),
                    ChatEvent::ToolCallStart { index, name, .. } => {
                        shared.push(Entry::ToolStart { index, name });
                    }
                    ChatEvent::ToolCallDelta {
                        index, arguments, ..
                    } => {
                        shared.push(Entry::ToolDelta { index, arguments });
                    }
                    ChatEvent::ToolCallEnd(call) => shared.push(Entry::ToolEnd(call)),
                    ChatEvent::Done(response) => shared.push(Entry::Done(response)),
                    _ => {}
                }
                if done {
                    break End::Finished;
                }
            }
        }
    };
    // The server is finished with us (or we are with it): release the transport and the origin now.
    drop(stream);
    drop(permit);
    shared.finish(end);
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use llm_discovery_client::mock::MockChatModel;
    use llm_discovery_client::{AiMessage, ChatModel, ChatRequest, FinishReason};
    use tokio::sync::Semaphore;

    use super::*;

    fn limits(events: usize, bytes: usize) -> StreamBuffer {
        StreamBuffer::new(
            NonZeroUsize::new(events).unwrap(),
            NonZeroUsize::new(bytes).unwrap(),
        )
    }

    fn done() -> ChatEvent {
        ChatEvent::Done(ChatResponse::new(AiMessage::new("x"), FinishReason::Stop))
    }

    fn held(semaphore: &Arc<Semaphore>) -> Permit {
        Permit::holding(Arc::clone(semaphore).try_acquire_owned().unwrap())
    }

    fn text(item: &Item) -> Option<&str> {
        match item {
            Item::Entry(Entry::Text(t)) => Some(t),
            _ => None,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn text_deltas_coalesce_while_the_consumer_lags() {
        let events: Vec<_> = (0..500)
            .map(|_| Ok(ChatEvent::TextDelta("ab".into())))
            .chain([Ok(done())])
            .collect();
        let pump = Pump::spawn(
            ChatStream::from_events(events),
            Permit::unlimited(),
            limits(256, 1 << 20),
            Duration::from_secs(60),
        );
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(1)).await;
        let first = pump.next().await;
        assert_eq!(
            text(&first).map(str::len),
            Some(1000),
            "one entry holds all 500 deltas"
        );
        assert!(matches!(pump.next().await, Item::Entry(Entry::Done(_))));
        assert!(matches!(pump.next().await, Item::End(End::Finished)));
        assert!(
            matches!(pump.next().await, Item::End(End::Finished)),
            "the end repeats"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn reasoning_and_tool_deltas_coalesce_per_kind_and_index() {
        let events = vec![
            Ok(ChatEvent::ReasoningDelta("a".into())),
            Ok(ChatEvent::ReasoningDelta("b".into())),
            Ok(ChatEvent::tool_call_start(0, "t")),
            Ok(ChatEvent::tool_call_delta(0, "{\"x\"")),
            Ok(ChatEvent::tool_call_delta(0, ":1}")),
            Ok(ChatEvent::tool_call_delta(1, "{}")),
            Ok(ChatEvent::ToolCallEnd(ToolCall::new(
                "c",
                "t",
                serde_json::json!({"x": 1}),
            ))),
            Ok(done()),
        ];
        let pump = Pump::spawn(
            ChatStream::from_events(events),
            Permit::unlimited(),
            limits(256, 1 << 20),
            Duration::from_secs(60),
        );
        assert!(matches!(pump.next().await, Item::Entry(Entry::Reasoning(r)) if r == "ab"));
        assert!(matches!(
            pump.next().await,
            Item::Entry(Entry::ToolStart { index: 0, .. })
        ));
        assert!(
            matches!(pump.next().await, Item::Entry(Entry::ToolDelta { index: 0, arguments }) if arguments == "{\"x\":1}")
        );
        assert!(matches!(
            pump.next().await,
            Item::Entry(Entry::ToolDelta { index: 1, .. })
        ));
        assert!(matches!(pump.next().await, Item::Entry(Entry::ToolEnd(_))));
        assert!(matches!(pump.next().await, Item::Entry(Entry::Done(_))));
    }

    #[tokio::test(start_paused = true)]
    async fn the_permit_is_released_when_the_server_finishes_though_nobody_reads() {
        let semaphore = Arc::new(Semaphore::new(1));
        let pump = Pump::spawn(
            ChatStream::from_events([Ok(ChatEvent::TextDelta("hi".into())), Ok(done())]),
            held(&semaphore),
            limits(256, 1 << 20),
            Duration::from_secs(60),
        );
        assert_eq!(
            semaphore.available_permits(),
            0,
            "held before the task runs"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert_eq!(semaphore.available_permits(), 1, "released at server end");
        assert!(
            text(&pump.next().await).is_some(),
            "the buffer is still readable"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_full_buffer_for_the_stall_timeout_ends_with_stalled_and_releases_the_permit() {
        let semaphore = Arc::new(Semaphore::new(1));
        let calls: Vec<_> = (0..10)
            .map(|n| {
                Ok(ChatEvent::ToolCallEnd(ToolCall::new(
                    format!("c{n}"),
                    "t",
                    serde_json::json!({}),
                )))
            })
            .collect();
        let pump = Pump::spawn(
            ChatStream::from_events(calls),
            held(&semaphore),
            limits(2, 1 << 20),
            Duration::from_secs(60),
        );
        tokio::time::sleep(Duration::from_secs(30)).await;
        assert_eq!(
            semaphore.available_permits(),
            0,
            "still waiting for the consumer"
        );
        tokio::time::sleep(Duration::from_secs(31)).await;
        assert_eq!(semaphore.available_permits(), 1, "stalled: released");
        assert!(matches!(pump.next().await, Item::Entry(Entry::ToolEnd(_))));
        assert!(matches!(pump.next().await, Item::Entry(Entry::ToolEnd(_))));
        assert!(matches!(pump.next().await, Item::End(End::Stalled)));
    }

    #[tokio::test(start_paused = true)]
    async fn a_consumer_that_reads_in_time_keeps_the_stream_alive() {
        let calls: Vec<_> = (0..6)
            .map(|n| {
                Ok(ChatEvent::ToolCallEnd(ToolCall::new(
                    format!("c{n}"),
                    "t",
                    serde_json::json!({}),
                )))
            })
            .chain([Ok(done())])
            .collect();
        let pump = Pump::spawn(
            ChatStream::from_events(calls),
            Permit::unlimited(),
            limits(2, 1 << 20),
            Duration::from_secs(60),
        );
        let mut seen = 0;
        loop {
            match pump.next().await {
                Item::Entry(_) => seen += 1,
                Item::End(end) => {
                    assert!(matches!(end, End::Finished));
                    break;
                }
            }
            tokio::time::sleep(Duration::from_secs(10)).await;
        }
        assert_eq!(seen, 7);
    }

    #[tokio::test(start_paused = true)]
    async fn the_text_byte_bound_also_fills_the_buffer() {
        let pump = Pump::spawn(
            ChatStream::from_events([
                Ok(ChatEvent::TextDelta("0123456789".into())),
                Ok(ChatEvent::TextDelta("more".into())),
            ]),
            Permit::unlimited(),
            limits(256, 8),
            Duration::from_secs(5),
        );
        tokio::time::sleep(Duration::from_secs(6)).await;
        assert_eq!(
            text(&pump.next().await),
            Some("0123456789"),
            "the second delta was never read"
        );
        assert!(matches!(pump.next().await, Item::End(End::Stalled)));
    }

    #[tokio::test(start_paused = true)]
    async fn an_error_is_delivered_after_the_buffered_events() {
        let model =
            MockChatModel::new("m").fail(llm_discovery_client::mock::MockFailure::Status(500));
        let pump = Pump::spawn(
            model.stream(ChatRequest::default()),
            Permit::unlimited(),
            limits(256, 1 << 20),
            Duration::from_secs(60),
        );
        match pump.next().await {
            Item::End(End::Failed(error)) => assert!(error.is_transient()),
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn dropping_the_pump_aborts_the_task_and_frees_the_permit() {
        let semaphore = Arc::new(Semaphore::new(1));
        let model = MockChatModel::new("m").hang();
        let pump = Pump::spawn(
            model.stream(ChatRequest::default()),
            held(&semaphore),
            limits(256, 1 << 20),
            Duration::from_secs(60),
        );
        tokio::task::yield_now().await;
        assert_eq!(semaphore.available_permits(), 0);
        drop(pump);
        tokio::task::yield_now().await;
        assert_eq!(semaphore.available_permits(), 1);
    }
}
