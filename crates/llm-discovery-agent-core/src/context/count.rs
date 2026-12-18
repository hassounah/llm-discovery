//! The heuristic token counter, its calibration and the panic guard around a custom counter (D37, D90, D109).

use futures_util::FutureExt as _;
use llm_discovery_client::{AiMessage, ChatRequest, ContentPart, Message, ToolOutput};

use super::{TokenCounter, TokenEstimate};
use crate::ids::BoxFuture;
use crate::pool::ModelSlot;

/// The smallest learned prose ratio, in characters per token.
const MIN_PROSE_RATIO: f64 = 2.0;
/// The largest learned prose ratio, in characters per token.
const MAX_PROSE_RATIO: f64 = 6.0;
/// The share of a new sample that enters the moving average.
const EWMA_WEIGHT: f64 = 0.3;

/// Tokens each message adds for its framing.
pub(super) const MESSAGE_OVERHEAD: f64 = 4.0;
/// A whitespace-free run of this many base64-alphabet characters is base64-like.
const BASE64_MIN_RUN: usize = 32;
/// Characters per token of a base64-like run.
const BASE64_CHARS_PER_TOKEN: f64 = 1.5;
/// Characters per token of code or JSON.
const CODE_CHARS_PER_TOKEN: f64 = 3.0;
/// The share of `{}[]();=<>` among non-space characters at which text counts as code.
const CODE_SYMBOL_SHARE: f64 = 0.1;

/// How a run of text is counted.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Auto,
    Code,
}

/// Counts tokens by content class: prose at 4 characters per token, code or JSON at 3, base64-like runs at
/// 1.5, every non-ASCII scalar as one token, 4 per message and a fixed cost per media part, then a padding
/// factor (D109).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{ChatRequest, HeuristicCounter, Message, TokenCounter};
///
/// # async fn demo() {
/// let counter = HeuristicCounter::new();
/// let estimate = counter.count(&ChatRequest::new(vec![Message::human("hello world")])).await;
/// assert!(!estimate.exact && estimate.tokens > 0);
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeuristicCounter {
    prose_chars_per_token: f64,
    media_tokens: u64,
    padding: f64,
}

impl HeuristicCounter {
    /// A counter with the defaults: 4 characters per prose token, 768 tokens per media part, padding 1.15.
    #[must_use]
    pub fn new() -> Self {
        Self {
            prose_chars_per_token: 4.0,
            media_tokens: 768,
            padding: 1.15,
        }
    }

    /// Sets the prose ratio (calibration learns it per slot, clamped to 2.0 to 6.0).
    #[must_use]
    pub fn with_prose_ratio(mut self, chars_per_token: f64) -> Self {
        // NaN and infinities keep the current ratio; a number outside the range is clamped
        if chars_per_token.is_finite() {
            self.prose_chars_per_token = chars_per_token.clamp(2.0, 6.0);
        }
        self
    }

    /// Sets the tokens counted per media part.
    #[must_use]
    pub fn with_media_tokens(mut self, tokens: u64) -> Self {
        self.media_tokens = tokens;
        self
    }

    /// Sets the padding factor. A factor below 1.0 would undercount, so it is raised to 1.0; NaN and infinities
    /// keep the current factor.
    #[must_use]
    pub fn with_padding(mut self, padding: f64) -> Self {
        if padding.is_finite() {
            self.padding = padding.max(1.0);
        }
        self
    }

    /// The padded estimate for `request`.
    #[must_use]
    pub fn estimate(&self, request: &ChatRequest) -> TokenEstimate {
        let mut tokens = 0.0;
        for message in &request.messages {
            tokens += self.message_tokens(message);
        }
        for tool in &request.tools {
            tokens += self.text_tokens(&tool.name, Class::Auto)
                + self.text_tokens(&tool.description, Class::Auto)
                + self.text_tokens(&tool.parameters.to_string(), Class::Code);
        }
        TokenEstimate::new(pad(tokens, self.padding), false)
    }

    /// What `request` holds, for calibration (M4): the prose share of its unpadded estimate and whether it has
    /// media. The prose share is found by counting at two ratios, because only prose tokens move with the ratio.
    #[must_use]
    pub(crate) fn shape(&self, request: &ChatRequest) -> Shape {
        let raw = |ratio: f64| {
            let mut counter = *self;
            counter.prose_chars_per_token = ratio;
            request
                .messages
                .iter()
                .map(|m| counter.message_tokens(m))
                .sum::<f64>()
        };
        let total = raw(self.prose_chars_per_token);
        // prose characters P: raw(2) - raw(6) = P * (1/2 - 1/6)
        let prose_chars = (raw(MIN_PROSE_RATIO) - raw(MAX_PROSE_RATIO)) * 3.0;
        let prose_tokens = prose_chars / self.prose_chars_per_token;
        let has_media = request.messages.iter().any(|m| match m {
            Message::System(m) => m.content.iter().any(is_media),
            Message::Human(m) => m.content.iter().any(is_media),
            _ => false,
        });
        Shape {
            prose_share: if total > 0.0 {
                (prose_tokens / total).clamp(0.0, 1.0)
            } else {
                0.0
            },
            has_media,
        }
    }

    /// The padded estimate of one message, so a stage can keep a running total and borrow instead of cloning.
    #[must_use]
    pub(crate) fn message_estimate(&self, message: &Message) -> u64 {
        pad(self.message_tokens(message), self.padding)
    }

    fn message_tokens(&self, message: &Message) -> f64 {
        MESSAGE_OVERHEAD
            + match message {
                Message::System(m) => self.parts_tokens(&m.content),
                Message::Human(m) => self.parts_tokens(&m.content),
                Message::Ai(m) => self.ai_tokens(m),
                Message::Tool(m) => match &m.result {
                    ToolOutput::Text { text, .. } => self.text_tokens(text, Class::Auto),
                    ToolOutput::Json { value, .. } => {
                        self.text_tokens(&value.to_string(), Class::Code)
                    }
                    // a result kind this version does not know counts as its JSON text, never as nothing
                    other => self.text_tokens(
                        &serde_json::to_string(other).unwrap_or_default(),
                        Class::Code,
                    ),
                },
                _ => 0.0,
            }
    }

    /// Tokens of one text, padded; what a prompt section or a catalogue entry costs.
    #[must_use]
    pub(crate) fn text_estimate(&self, text: &str) -> u64 {
        pad(self.text_tokens(text, Class::Auto), self.padding)
    }

    fn ai_tokens(&self, message: &AiMessage) -> f64 {
        let mut tokens = self.text_tokens(&message.text, Class::Auto);
        if let Some(reasoning) = &message.reasoning {
            tokens += self.text_tokens(reasoning, Class::Auto);
        }
        for call in &message.tool_calls {
            tokens += self.text_tokens(&call.name, Class::Auto)
                + self.text_tokens(&call.arguments.to_string(), Class::Code);
        }
        tokens
    }

    fn parts_tokens(&self, parts: &[ContentPart]) -> f64 {
        parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text, .. } => self.text_tokens(text, Class::Auto),
                _ => self.media_tokens as f64,
            })
            .sum()
    }

    /// Tokens of one text value, before padding.
    fn text_tokens(&self, text: &str, class: Class) -> f64 {
        let non_ascii = text.chars().filter(|c| !c.is_ascii()).count() as f64;
        let mut base64_chars = 0_usize;
        let mut plain_chars = 0_usize;
        let mut symbols = 0_usize;
        let mut visible = 0_usize;
        for piece in text.split_inclusive(char::is_whitespace) {
            let word = piece.trim_end_matches(char::is_whitespace);
            let ascii_len = word.chars().filter(char::is_ascii).count();
            // Only ASCII whitespace is counted here; a non-ASCII one (U+00A0, U+3000) is a scalar already
            // counted in `non_ascii`.
            let trailing = piece[word.len()..].chars().filter(char::is_ascii).count();
            let base64_like = word.chars().count() >= BASE64_MIN_RUN
                && word
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '_' | '-'));
            if base64_like {
                base64_chars += ascii_len;
            } else {
                plain_chars += ascii_len;
                visible += ascii_len;
                symbols += word
                    .chars()
                    .filter(|c| {
                        matches!(c, '{' | '}' | '[' | ']' | '(' | ')' | ';' | '=' | '<' | '>')
                    })
                    .count();
            }
            plain_chars += trailing;
        }
        let code_like = class == Class::Code
            || (visible > 0 && symbols as f64 / visible as f64 >= CODE_SYMBOL_SHARE);
        let ratio = if code_like {
            CODE_CHARS_PER_TOKEN
        } else {
            self.prose_chars_per_token
        };
        non_ascii + plain_chars as f64 / ratio + base64_chars as f64 / BASE64_CHARS_PER_TOKEN
    }
}

impl Default for HeuristicCounter {
    fn default() -> Self {
        Self::new()
    }
}

fn is_media(part: &ContentPart) -> bool {
    !matches!(part, ContentPart::Text { .. })
}

pub(super) fn pad(tokens: f64, padding: f64) -> u64 {
    // Token counts are far below `u64::MAX`, so the cast cannot overflow.
    (tokens * padding).ceil().max(0.0) as u64
}

impl TokenCounter for HeuristicCounter {
    fn count<'a>(&'a self, request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
        Box::pin(std::future::ready(self.estimate(request)))
    }
}

/// The prose ratio learned for one slot from the server's reported `input_tokens` (D37).
///
/// A moving average clamped to 2.0-6.0 characters per token. A reply the silent-truncation guard flagged never
/// teaches it (D41): the server counted a prompt it had cut.
///
/// # Example
///
/// ```text
/// let mut calibration = Calibration::new();
/// calibration.learn(1000, 1500, 1.0, false, Shape::prose());
/// assert!(calibration.ratio() < 4.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Calibration {
    ratio: f64,
}

/// The share of a prompt estimate that must be prose for calibration to learn a higher ratio from it.
const MIN_PROSE_SHARE: f64 = 0.8;

/// What a prompt held, for calibration: how much of its unpadded estimate scales with the prose ratio, and
/// whether it had media parts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Shape {
    /// The share of the unpadded estimate that is prose (0.0 to 1.0).
    pub prose_share: f64,
    /// Whether any message has a part that is not text.
    pub has_media: bool,
}

impl Shape {
    /// All prose, no media.
    #[cfg(test)]
    pub(crate) fn prose() -> Self {
        Self {
            prose_share: 1.0,
            has_media: false,
        }
    }

    fn is_mostly_prose(&self) -> bool {
        !self.has_media && self.prose_share >= MIN_PROSE_SHARE
    }
}

impl Calibration {
    /// The starting point: 4 characters per token.
    pub(crate) fn new() -> Self {
        Self { ratio: 4.0 }
    }

    /// The learned prose ratio.
    pub(crate) fn ratio(&self) -> f64 {
        self.ratio
    }

    /// A counter that uses the learned ratio.
    pub(crate) fn counter(&self, media_tokens: u64, padding: f64) -> HeuristicCounter {
        HeuristicCounter::new()
            .with_prose_ratio(self.ratio)
            .with_media_tokens(media_tokens)
            .with_padding(padding)
    }

    /// Learns from one reply. `estimated` is the padded estimate made with the current ratio, `reported` the
    /// server's `input_tokens`, `padding` the factor inside `estimated`, `shape` what the prompt held. Returns
    /// whether it learned.
    ///
    /// The whole prompt is treated as prose, so the learned ratio is the one that would have made the estimate
    /// match. That is sound only when the estimate is mostly prose: media, framing and non-ASCII text do not scale
    /// with the ratio, so from a prompt with media, or with under 80% prose, the ratio may only move down (more
    /// tokens per character is the cautious direction).
    pub(crate) fn learn(
        &mut self,
        estimated: u64,
        reported: u64,
        padding: f64,
        flagged: bool,
        shape: Shape,
    ) -> bool {
        if flagged || estimated == 0 || reported == 0 || !(padding.is_finite() && padding > 0.0) {
            return false;
        }
        let unpadded = estimated as f64 / padding;
        let sample = self.ratio * unpadded / reported as f64;
        if !sample.is_finite() {
            return false;
        }
        if !shape.is_mostly_prose() && sample >= self.ratio {
            return false;
        }
        let blended = (1.0 - EWMA_WEIGHT) * self.ratio + EWMA_WEIGHT * sample;
        self.ratio = blended.clamp(MIN_PROSE_RATIO, MAX_PROSE_RATIO);
        true
    }
}

impl Default for Calibration {
    fn default() -> Self {
        Self::new()
    }
}

/// Counts with `counter`, and with `fallback` when the counter panics (D90, SH3). The panic payload is
/// dropped, never logged; the second value says whether the fallback answered.
pub(crate) async fn count_with_fallback(
    counter: &dyn TokenCounter,
    slot: &ModelSlot,
    request: &ChatRequest,
    fallback: &HeuristicCounter,
) -> (TokenEstimate, bool) {
    let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        counter.count_for(slot, request)
    }));
    let answered = match attempt {
        Ok(future) => std::panic::AssertUnwindSafe(future)
            .catch_unwind()
            .await
            .ok(),
        Err(_) => None,
    };
    match answered {
        Some(estimate) => (estimate, false),
        None => (fallback.estimate(request), true),
    }
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::{ToolCall, ToolSpec};

    use super::*;

    fn raw(c: &HeuristicCounter, request: &ChatRequest) -> f64 {
        c.estimate(request).tokens as f64
    }

    fn unpadded() -> HeuristicCounter {
        HeuristicCounter::new().with_padding(1.0)
    }

    fn one(text: &str) -> ChatRequest {
        ChatRequest::new(vec![Message::human(text)])
    }

    #[test]
    fn prose_counts_four_characters_per_token_plus_message_overhead() {
        let text = "abcd ".repeat(40); // 200 ASCII characters of prose
        assert_eq!(raw(&unpadded(), &one(&text)), 200.0 / 4.0 + 4.0);
    }

    #[test]
    fn code_and_json_count_three_characters_per_token() {
        let json = r#"{"a":[1,2,3],"b":{"c":"d"}}"#.repeat(10);
        let n = json.chars().count() as f64;
        assert_eq!(raw(&unpadded(), &one(&json)), (n / 3.0).ceil() + 4.0);
        let tool = ChatRequest::new(Vec::new()).tool(ToolSpec::new(
            "t",
            "",
            serde_json::json!({"type": "object"}),
        ));
        let expected =
            1.0 / 4.0 + 0.0 + serde_json::json!({"type": "object"}).to_string().len() as f64 / 3.0;
        assert_eq!(raw(&unpadded(), &tool), expected.ceil());
    }

    #[test]
    fn base64_like_runs_count_one_and_a_half_characters_per_token() {
        let blob = "A".repeat(300);
        assert_eq!(raw(&unpadded(), &one(&blob)), 300.0 / 1.5 + 4.0);
        let short = "A".repeat(31);
        assert!((raw(&unpadded(), &one(&short)) - (31.0 / 4.0_f64).ceil() - 4.0).abs() <= 1.0);
        let with_space = format!("{} {}", "A".repeat(20), "B".repeat(20));
        assert_eq!(
            raw(&unpadded(), &one(&with_space)),
            (41.0_f64 / 4.0).ceil() + 4.0
        );
    }

    #[test]
    fn every_non_ascii_scalar_counts_as_one_token() {
        let cjk = "\u{4e16}".repeat(100);
        assert_eq!(raw(&unpadded(), &one(&cjk)), 100.0 + 4.0);
        let mixed = "\u{e9}\u{e9}";
        assert_eq!(raw(&unpadded(), &one(mixed)), 2.0 + 4.0);
    }

    #[test]
    fn media_parts_and_messages_add_fixed_costs() {
        let image = ContentPart::image_url(
            llm_discovery_client::Url::parse("http://example.com/a.png").unwrap(),
        );
        let request = ChatRequest::new(vec![Message::human_parts(vec![image])]);
        assert_eq!(raw(&unpadded(), &request), 768.0 + 4.0);
        assert_eq!(raw(&unpadded().with_media_tokens(10), &request), 10.0 + 4.0);
        let three = ChatRequest::new(vec![
            Message::human(""),
            Message::ai(""),
            Message::system(""),
        ]);
        assert_eq!(raw(&unpadded(), &three), 12.0);
    }

    #[test]
    fn padding_multiplies_by_one_point_one_five() {
        let request = one(&"abcd ".repeat(40));
        assert_eq!(
            HeuristicCounter::new().estimate(&request).tokens,
            ((50.0_f64 + 4.0) * 1.15).ceil() as u64
        );
        assert!(!HeuristicCounter::new().estimate(&request).exact);
    }

    #[test]
    fn tool_calls_and_results_are_counted() {
        let call = ToolCall::new("1", "weather", serde_json::json!({"city": "Oslo"}));
        let ai = Message::Ai(AiMessage::new("").with_tool_call(call.clone()));
        let result = Message::tool(&call, ToolOutput::json(serde_json::json!({"t": 3})));
        let with = raw(&unpadded(), &ChatRequest::new(vec![ai, result]));
        let without = raw(
            &unpadded(),
            &ChatRequest::new(vec![Message::ai(""), Message::human("")]),
        );
        assert!(with > without);
        // the exact count: two messages (8), the name (7 chars of prose, 1.75), the arguments as code
        // ({"city":"Oslo"} is 16 characters at 3 per token) and the result as code ({"t":3} is 7)
        let expected: f64 = 8.0 + 7.0 / 4.0 + 16.0 / 3.0 + 7.0 / 3.0;
        assert_eq!(with, expected.ceil());
    }

    #[test]
    fn code_like_prose_counts_at_the_code_rate() {
        // more than 10% of the visible characters are {}[]();=<>
        let code = "fn a(){b(c);d=e[0];}".repeat(10);
        let n = code.chars().count() as f64;
        assert_eq!(raw(&unpadded(), &one(&code)), (n / 3.0).ceil() + 4.0);
        // the same length of plain prose counts at 4
        let prose = "abcd ".repeat(40);
        assert_eq!(raw(&unpadded(), &one(&prose)), 200.0 / 4.0 + 4.0);
    }

    #[test]
    fn a_run_of_exactly_thirty_two_base64_characters_counts_as_base64() {
        let run = "A".repeat(32);
        assert_eq!(raw(&unpadded(), &one(&run)), (32.0_f64 / 1.5 + 4.0).ceil());
        let short = "A".repeat(31);
        assert_eq!(
            raw(&unpadded(), &one(&short)),
            (31.0_f64 / 4.0).ceil() + 4.0
        );
    }

    #[test]
    fn nan_and_negative_settings_cannot_make_the_count_zero() {
        let request = one(&"abcd ".repeat(40));
        let base = HeuristicCounter::new().estimate(&request).tokens;
        let nan = HeuristicCounter::new()
            .with_prose_ratio(f64::NAN)
            .with_padding(f64::NAN)
            .estimate(&request)
            .tokens;
        assert_eq!(nan, base, "NaN keeps the defaults");
        let negative = HeuristicCounter::new()
            .with_prose_ratio(-3.0)
            .with_padding(-2.0)
            .estimate(&request)
            .tokens;
        assert!(negative > 0, "a negative padding is raised to 1.0");
        let unit = unpadded().with_prose_ratio(-3.0).estimate(&request).tokens;
        assert_eq!(
            unit,
            100 + 4,
            "a negative ratio is clamped to the floor of 2"
        );
    }

    #[test]
    fn prose_ratio_is_clamped() {
        let text = "abcd ".repeat(40);
        let wide = HeuristicCounter::new()
            .with_padding(1.0)
            .with_prose_ratio(100.0);
        let capped = HeuristicCounter::new()
            .with_padding(1.0)
            .with_prose_ratio(6.0);
        assert_eq!(raw(&wide, &one(&text)), raw(&capped, &one(&text)));
        let narrow = HeuristicCounter::new()
            .with_padding(1.0)
            .with_prose_ratio(0.1);
        let floor = HeuristicCounter::new()
            .with_padding(1.0)
            .with_prose_ratio(2.0);
        assert_eq!(raw(&narrow, &one(&text)), raw(&floor, &one(&text)));
    }

    #[tokio::test]
    async fn the_counter_trait_matches_estimate() {
        let counter = HeuristicCounter::new();
        let request = one("hello there");
        assert_eq!(counter.count(&request).await, counter.estimate(&request));
        let shared: std::sync::Arc<dyn TokenCounter> = std::sync::Arc::new(counter);
        assert_eq!(shared.count(&request).await, counter.estimate(&request));
    }
}

#[cfg(test)]
mod calibration_tests {
    use llm_discovery_client::{ChatRequest, Message, ToolOutput};

    use super::*;
    use crate::testing::mock_slot;

    struct Panics {
        in_call: bool,
    }

    impl TokenCounter for Panics {
        fn count<'a>(&'a self, _request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
            if self.in_call {
                panic!("boom in count");
            }
            Box::pin(async { panic!("boom in the future") })
        }
    }

    struct Fixed(u64);

    impl TokenCounter for Fixed {
        fn count<'a>(&'a self, _request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
            Box::pin(std::future::ready(TokenEstimate::new(self.0, true)))
        }
    }

    #[test]
    fn calibration_moves_toward_the_reported_count_and_stays_in_range() {
        let mut c = Calibration::new();
        assert_eq!(c.ratio(), 4.0);
        // the server counted 1.5x the estimate: fewer characters per token
        assert!(c.learn(1000, 1500, 1.0, false, Shape::prose()));
        assert!(c.ratio() < 4.0 && c.ratio() > 2.0, "{}", c.ratio());
        for _ in 0..50 {
            c.learn(1000, 100_000, 1.0, false, Shape::prose());
        }
        assert_eq!(c.ratio(), 2.0, "clamped at the floor");
        let mut c = Calibration::new();
        for _ in 0..50 {
            c.learn(1000, 10, 1.0, false, Shape::prose());
        }
        assert_eq!(c.ratio(), 6.0, "clamped at the ceiling");
    }

    #[test]
    fn calibration_ignores_a_flagged_reply_and_empty_numbers() {
        let mut c = Calibration::new();
        let prose = Shape::prose();
        assert!(
            !c.learn(1000, 100, 1.0, true, prose),
            "a truncated prompt teaches nothing"
        );
        assert!(!c.learn(0, 100, 1.0, false, prose));
        assert!(!c.learn(1000, 0, 1.0, false, prose));
        assert!(!c.learn(1000, 100, 0.0, false, prose));
        assert!(!c.learn(1000, 100, f64::NAN, false, prose));
        assert_eq!(c, Calibration::new());
    }

    #[test]
    fn a_mixed_prompt_can_only_lower_the_ratio() {
        // an image and a short text: estimated about 780, reported 300 (the image costs less than assumed)
        let image = ContentPart::image_url(
            llm_discovery_client::Url::parse("http://example.com/a.png").unwrap(),
        );
        let request = ChatRequest::new(vec![Message::human_parts(vec![
            ContentPart::text("describe this"),
            image,
        ])]);
        let counter = HeuristicCounter::new();
        let shape = counter.shape(&request);
        assert!(shape.has_media);
        let estimated = counter.estimate(&request).tokens;
        let mut c = Calibration::new();
        assert!(
            !c.learn(estimated, 300, 1.15, false, shape),
            "an upward move from media is refused"
        );
        assert_eq!(c.ratio(), 4.0);
        // the server counted more than estimated: moving down is the cautious direction and is allowed
        assert!(c.learn(estimated, estimated * 3, 1.15, false, shape));
        assert!(c.ratio() < 4.0);
        // under 80% prose is mixed too
        let json = ChatRequest::new(vec![
            Message::human("hi"),
            Message::human(r#"{"a":[1,2,3],"b":{"c":"d"}}"#.repeat(40)),
        ]);
        let shape = counter.shape(&json);
        assert!(!shape.has_media && shape.prose_share < 0.8, "{shape:?}");
        let mut c = Calibration::new();
        assert!(!c.learn(counter.estimate(&json).tokens, 10, 1.15, false, shape));
        let prose = ChatRequest::new(vec![Message::human("plain words here ".repeat(100))]);
        let shape = counter.shape(&prose);
        assert!(shape.prose_share >= 0.8, "{shape:?}");
        assert!(c.learn(counter.estimate(&prose).tokens, 10, 1.15, false, shape));
    }

    #[test]
    fn padding_is_taken_out_before_learning() {
        let mut padded = Calibration::new();
        let mut plain = Calibration::new();
        padded.learn(1150, 1000, 1.15, false, Shape::prose());
        plain.learn(1000, 1000, 1.0, false, Shape::prose());
        assert!((padded.ratio() - plain.ratio()).abs() < 1e-9);
        assert_eq!(plain.ratio(), 4.0, "an exact estimate changes nothing");
    }

    #[test]
    fn a_learned_ratio_changes_the_prose_count() {
        let request = ChatRequest::new(vec![Message::human("abcd ".repeat(100))]);
        let learned = Calibration { ratio: 2.0 };
        let before = Calibration::new()
            .counter(768, 1.0)
            .estimate(&request)
            .tokens;
        let after = learned.counter(768, 1.0).estimate(&request).tokens;
        assert!(after > before);
        assert_eq!(Calibration::default(), Calibration::new());
    }

    #[tokio::test]
    async fn a_panicking_counter_gives_the_heuristic_count() {
        let slot = mock_slot();
        let request = ChatRequest::new(vec![Message::human("hello there friend")]);
        let fallback = HeuristicCounter::new();
        for in_call in [true, false] {
            let (estimate, fell_back) =
                count_with_fallback(&Panics { in_call }, &slot, &request, &fallback).await;
            assert!(fell_back);
            assert_eq!(estimate, fallback.estimate(&request));
        }
        let (estimate, fell_back) =
            count_with_fallback(&Fixed(77), &slot, &request, &fallback).await;
        assert_eq!((estimate.tokens, fell_back), (77, false));
    }

    #[test]
    fn non_text_results_and_non_ascii_whitespace_are_counted_once() {
        let counter = HeuristicCounter::new().with_padding(1.0);
        let json = ToolOutput::json(serde_json::json!({"a": 1, "b": [1, 2, 3]}));
        let call = llm_discovery_client::ToolCall::new("1", "t", serde_json::json!({}));
        let request = ChatRequest::new(vec![Message::tool(&call, json)]);
        assert!(counter.estimate(&request).tokens > 4);
        // "a" + U+3000 + "b": two ASCII letters and one non-ASCII scalar
        let wide = ChatRequest::new(vec![Message::human("a\u{3000}b")]);
        let plain = ChatRequest::new(vec![Message::human("a b")]);
        let n = counter.estimate(&wide).tokens;
        assert!(n <= counter.estimate(&plain).tokens + 1, "{n}");
        // the non-ASCII space alone is one token, not one per byte
        let only = ChatRequest::new(vec![Message::human("\u{3000}")]);
        assert_eq!(counter.estimate(&only).tokens, 4 + 1);
    }
}
