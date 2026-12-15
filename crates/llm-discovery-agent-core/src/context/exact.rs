//! `ExactCounter`, over the client's `count_tokens` (step 3.4, D37, D109).

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use llm_discovery_client::{ChatRequest, TokenCount};
use tokio::time::Instant;

use super::count::{HeuristicCounter, MESSAGE_OVERHEAD, pad};
use super::{TokenCounter, TokenEstimate};
use crate::config::Priority;
use crate::ids::BoxFuture;
use crate::pool::{ModelSlot, OriginLimits, SlotTrust};

/// How long a slot uses the heuristic after the server's count failed.
const ERROR_COOLDOWN: Duration = Duration::from_secs(60);

/// The padding of an exact count over flattened text (D109). The heuristic keeps its own, larger factor.
const FLATTENED_PADDING: f64 = 1.05;

/// The most slots the counter remembers a state for.
const MAX_TRACKED: usize = 256;

#[derive(Debug, Clone, Copy)]
enum SlotState {
    /// The server cannot count (`Ok(None)`); the slot stays on the heuristic.
    Disabled,
    /// The last count failed; the slot is on the heuristic until then.
    CoolingDown(Instant),
}

/// A [`TokenCounter`] that asks the server (D37).
///
/// For a slot it calls the client's `count_tokens`, under a permit from the pool's [`OriginLimits`] at the
/// counter's priority, so counting never takes a place that a chat call needs. The count is advisory: it is
/// taken over the request flattened to text, so a count with `templated == false` is padded by 1.05 and given
/// the per-message overhead, and a templated count is taken as it is (D109).
///
/// The counter falls back to the [`HeuristicCounter`] when:
///
/// - the slot is quarantined (D83): no request goes to an origin the app has not trusted;
/// - the server answered `Ok(None)`: the slot is then left on the heuristic for good;
/// - the last call failed: the slot uses the heuristic for 60 seconds.
///
/// It only ever asks the slot it is given, so a `same_tier_only` fallback policy cannot make it reach a slot of
/// another tier.
///
/// **Where to put it:** hand it to [`StagedContext::with_counter`](crate::StagedContext::with_counter). That is
/// the only place the server's count is used, because only the manager knows the slot of the step.
/// [`AgentBuilder::token_counter`](crate::AgentBuilder::token_counter) feeds the re-count after hooks (D89),
/// which has no slot, so an `ExactCounter` given there counts with the heuristic.
///
/// **Privacy:** the counter sends the whole flattened conversation (messages, tool calls, results and tool
/// schemas) to the server's tokenize endpoint. Some servers log those requests more completely than chat.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{ExactCounter, OriginLimits, Priority};
///
/// let counter = ExactCounter::new(OriginLimits::new()).with_priority(Priority::Background);
/// # let _ = counter;
/// ```
pub struct ExactCounter {
    limits: OriginLimits,
    priority: Priority,
    heuristic: HeuristicCounter,
    states: Mutex<Table>,
}

/// The remembered states, each with the tick it was written at, so the oldest can be evicted.
#[derive(Default)]
struct Table {
    entries: HashMap<String, (SlotState, u64)>,
    tick: u64,
}

impl std::fmt::Debug for ExactCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExactCounter")
            .field("priority", &self.priority)
            .finish_non_exhaustive()
    }
}

impl ExactCounter {
    /// A counter that takes its permits from `limits` (the pool's, so the limit is shared with chat).
    #[must_use]
    pub fn new(limits: OriginLimits) -> Self {
        Self {
            limits,
            priority: Priority::Interactive,
            heuristic: HeuristicCounter::new(),
            states: Mutex::new(Table::default()),
        }
    }

    /// Sets the priority of the permit. The default is [`Priority::Interactive`]; give a background turn's
    /// counter [`Priority::Background`], so it queues behind interactive work.
    #[must_use]
    pub fn with_priority(mut self, priority: Priority) -> Self {
        self.priority = priority;
        self
    }

    /// Sets the heuristic used when the server cannot be asked.
    #[must_use]
    pub fn with_heuristic(mut self, heuristic: HeuristicCounter) -> Self {
        self.heuristic = heuristic;
        self
    }

    /// The key a slot's state is kept under: its origin and model id.
    fn key(slot: &ModelSlot) -> String {
        let info = slot.model.describe();
        let origin = info
            .origin
            .as_ref()
            .map_or_else(String::new, |u| u.as_str().to_owned());
        format!("{origin}|{}", info.model_id)
    }

    /// Whether the slot should be asked now.
    fn usable(&self, key: &str) -> bool {
        let table = self.states.lock().unwrap_or_else(PoisonError::into_inner);
        match table.entries.get(key) {
            None => true,
            Some((SlotState::Disabled, _)) => false,
            Some((SlotState::CoolingDown(until), _)) => Instant::now() >= *until,
        }
    }

    /// Remembers `state` for `key`. When the table is full, expired cool-downs go first, then the oldest entry,
    /// so the newest state is always kept and the table stays within `MAX_TRACKED`.
    fn record(&self, key: String, state: Option<SlotState>) {
        let mut table = self.states.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(state) = state else {
            table.entries.remove(&key);
            return;
        };
        if table.entries.len() >= MAX_TRACKED && !table.entries.contains_key(&key) {
            let now = Instant::now();
            table.entries.retain(|_, (s, _)| {
                matches!(s, SlotState::Disabled)
                    || matches!(s, SlotState::CoolingDown(t) if *t > now)
            });
            while table.entries.len() >= MAX_TRACKED {
                let oldest = table
                    .entries
                    .iter()
                    .min_by_key(|(_, (_, at))| *at)
                    .map(|(k, _)| k.clone());
                match oldest {
                    Some(oldest) => {
                        table.entries.remove(&oldest);
                    }
                    None => break,
                }
            }
        }
        table.tick = table.tick.wrapping_add(1);
        let at = table.tick;
        table.entries.insert(key, (state, at));
    }

    /// The server's count as an estimate (D109).
    fn estimate_of(count: TokenCount, request: &ChatRequest) -> TokenEstimate {
        if count.templated {
            return TokenEstimate::new(count.tokens, true);
        }
        #[allow(clippy::cast_precision_loss)]
        let raw = count.tokens as f64 + MESSAGE_OVERHEAD * request.messages.len() as f64;
        TokenEstimate::new(pad(raw, FLATTENED_PADDING), true)
    }
}

impl TokenCounter for ExactCounter {
    fn count<'a>(&'a self, request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
        // no slot to ask
        Box::pin(std::future::ready(self.heuristic.estimate(request)))
    }

    fn count_for<'a>(
        &'a self,
        slot: &'a ModelSlot,
        request: &'a ChatRequest,
    ) -> BoxFuture<'a, TokenEstimate> {
        Box::pin(async move {
            if slot.trust == SlotTrust::Quarantined {
                return self.heuristic.estimate(request);
            }
            let key = Self::key(slot);
            if !self.usable(&key) {
                return self.heuristic.estimate(request);
            }
            let origin = slot.model.describe().origin;
            let _permit = self.limits.acquire(origin.as_ref(), self.priority).await;
            match slot.model.count_tokens(request).await {
                Ok(Some(count)) => {
                    self.record(key, None);
                    Self::estimate_of(count, request)
                }
                Ok(None) => {
                    tracing::debug!(
                        "the server cannot count tokens; using the heuristic for this slot"
                    );
                    self.record(key, Some(SlotState::Disabled));
                    self.heuristic.estimate(request)
                }
                Err(_) => {
                    tracing::debug!(
                        "the server's token count failed; using the heuristic for 60 s"
                    );
                    self.record(
                        key,
                        Some(SlotState::CoolingDown(Instant::now() + ERROR_COOLDOWN)),
                    );
                    self.heuristic.estimate(request)
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use llm_discovery_client::{
        ApiKey, ChatEvent, ChatModel, ChatResponse, ChatStream, ClientError, ModelFeature,
        ModelInfo, Support, Url,
    };

    use super::*;
    use crate::pool::SlotOptions;

    type CountResult = Result<Option<TokenCount>, ClientError>;

    /// A model whose `count_tokens` is scripted and counted; its chat calls are never made.
    struct Fake {
        info: ModelInfo,
        script: Mutex<VecDeque<CountResult>>,
        calls: Arc<AtomicUsize>,
    }

    impl ChatModel for Fake {
        fn model_id(&self) -> &str {
            &self.info.model_id
        }

        fn supports(&self, _feature: &ModelFeature) -> Support {
            Support::Unknown
        }

        fn chat(
            &self,
            _request: ChatRequest,
        ) -> Pin<Box<dyn Future<Output = Result<ChatResponse, ClientError>> + Send + '_>> {
            unreachable!("the counter never chats")
        }

        fn stream(&self, _request: ChatRequest) -> ChatStream {
            ChatStream::from_events(Vec::<Result<ChatEvent, ClientError>>::new())
        }

        fn describe(&self) -> ModelInfo {
            self.info.clone()
        }

        fn count_tokens(
            &self,
            _request: &ChatRequest,
        ) -> Pin<Box<dyn Future<Output = CountResult> + Send + '_>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let next = self
                .script
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front()
                .unwrap_or(Ok(None));
            Box::pin(std::future::ready(next))
        }
    }

    fn origin() -> Url {
        Url::parse("http://127.0.0.1:7000/").expect("url")
    }

    fn fake(script: Vec<CountResult>) -> (ModelSlot, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut info = ModelInfo::new("m");
        info.origin = Some(origin());
        let model = Fake {
            info,
            script: Mutex::new(script.into()),
            calls: Arc::clone(&calls),
        };
        (ModelSlot::new(Arc::new(model), None), calls)
    }

    fn request() -> ChatRequest {
        ChatRequest::new(vec![
            llm_discovery_client::Message::human("hello"),
            llm_discovery_client::Message::human("world"),
        ])
    }

    fn failure() -> ClientError {
        ClientError::from(ApiKey::new("").unwrap_err())
    }

    fn counter() -> ExactCounter {
        ExactCounter::new(OriginLimits::new())
    }

    #[tokio::test]
    async fn an_exact_count_is_padded_by_one_point_oh_five_with_message_overhead() {
        let (slot, calls) = fake(vec![Ok(Some(TokenCount::new(100, false)))]);
        let got = counter().count_for(&slot, &request()).await;
        // (100 + 2 messages * 4) * 1.05 = 113.4, rounded up
        assert_eq!(got, TokenEstimate::new(114, true));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_templated_count_is_taken_as_it_is() {
        let (slot, _) = fake(vec![Ok(Some(TokenCount::new(100, true)))]);
        let got = counter().count_for(&slot, &request()).await;
        assert_eq!(got, TokenEstimate::new(100, true));
    }

    #[tokio::test]
    async fn none_disables_the_slot_after_one_request() {
        let (slot, calls) = fake(vec![Ok(None)]);
        let c = counter();
        let heuristic = HeuristicCounter::new().estimate(&request());
        assert_eq!(c.count_for(&slot, &request()).await, heuristic);
        assert_eq!(c.count_for(&slot, &request()).await, heuristic);
        assert_eq!(c.count_for(&slot, &request()).await, heuristic);
        assert_eq!(calls.load(Ordering::SeqCst), 1, "one request, then none");
    }

    #[tokio::test(start_paused = true)]
    async fn an_error_gives_the_heuristic_for_sixty_seconds() {
        let (slot, calls) = fake(vec![
            Err(failure()),
            Ok(Some(TokenCount::new(100, true))),
            Ok(Some(TokenCount::new(100, true))),
        ]);
        let c = counter();
        let heuristic = HeuristicCounter::new().estimate(&request());
        assert_eq!(c.count_for(&slot, &request()).await, heuristic);
        tokio::time::advance(Duration::from_secs(59)).await;
        assert_eq!(c.count_for(&slot, &request()).await, heuristic);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "no request inside the 60 s"
        );
        tokio::time::advance(Duration::from_secs(2)).await;
        assert_eq!(
            c.count_for(&slot, &request()).await,
            TokenEstimate::new(100, true)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn a_quarantined_slot_is_never_asked() {
        let (slot, calls) = fake(vec![Ok(Some(TokenCount::new(100, true)))]);
        let slot = slot.with_trust(SlotTrust::Quarantined);
        let got = counter().count_for(&slot, &request()).await;
        assert_eq!(got, HeuristicCounter::new().estimate(&request()));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn only_the_slot_it_is_given_is_asked() {
        // A second slot, of another tier, stands for what a fallback policy could reach: it is never asked.
        let (first, first_calls) = fake(vec![Ok(Some(TokenCount::new(10, true)))]);
        let (second, second_calls) = fake(vec![Ok(Some(TokenCount::new(20, true)))]);
        let second = second
            .with_options(SlotOptions::new().with_tier(crate::pool::SlotTier("cloud".into())));
        let got = counter().count_for(&first, &request()).await;
        assert_eq!(got.tokens, 10);
        assert_eq!(first_calls.load(Ordering::SeqCst), 1);
        assert_eq!(second_calls.load(Ordering::SeqCst), 0);
        drop(second);
    }

    #[tokio::test]
    async fn the_call_takes_a_permit_and_a_held_permit_blocks_it() {
        let (slot, calls) = fake(vec![Ok(Some(TokenCount::new(10, true)))]);
        let limits = OriginLimits::new();
        let c = ExactCounter::new(limits.clone());
        let held = limits.acquire(Some(&origin()), Priority::Interactive).await;
        let request = request();
        let mut pending = Box::pin(c.count_for(&slot, &request));
        let early = tokio::time::timeout(Duration::from_millis(50), pending.as_mut()).await;
        assert!(early.is_err(), "blocked while the permit is held");
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        drop(held);
        let got = pending.await;
        assert_eq!(got.tokens, 10);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn count_without_a_slot_is_the_heuristic() {
        let got = counter().count(&request()).await;
        assert_eq!(got, HeuristicCounter::new().estimate(&request()));
        assert!(format!("{:?}", counter()).contains("ExactCounter"));
    }

    #[tokio::test]
    async fn the_state_table_is_bounded() {
        let c = counter();
        for n in 0..(MAX_TRACKED + 10) {
            c.record(format!("k{n}"), Some(SlotState::Disabled));
        }
        let len = c
            .states
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entries
            .len();
        assert_eq!(len, MAX_TRACKED);
        // the oldest ten were evicted, and the newest is kept (L-3)
        assert!(c.usable("k0"), "k0 was the oldest and is gone");
        assert!(
            !c.usable(&format!("k{}", MAX_TRACKED + 9)),
            "the newest stays"
        );
        c.record("k20".to_owned(), None);
        assert!(c.usable("k20"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_failing_slot_keeps_its_cool_down_when_the_table_is_full() {
        let c = counter();
        // a full table of long-lived disabled slots, then a slot whose count fails
        for n in 0..MAX_TRACKED {
            c.record(format!("k{n}"), Some(SlotState::Disabled));
        }
        let until = Instant::now() + ERROR_COOLDOWN;
        c.record("failing".to_owned(), Some(SlotState::CoolingDown(until)));
        assert!(!c.usable("failing"), "the new state was kept, not dropped");
        assert!(c.usable("k0"), "the oldest entry made room");
        tokio::time::advance(ERROR_COOLDOWN + Duration::from_secs(1)).await;
        assert!(c.usable("failing"));
    }
}
