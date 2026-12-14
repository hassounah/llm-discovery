//! The heuristic token counter (D37, D109).

use llm_discovery_client::{AiMessage, ChatRequest, ContentPart, Message, ToolOutput};

use super::{TokenCounter, TokenEstimate};
use crate::ids::BoxFuture;

/// Tokens each message adds for its framing.
const MESSAGE_OVERHEAD: f64 = 4.0;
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
        self.prose_chars_per_token = chars_per_token.clamp(2.0, 6.0);
        self
    }

    /// Sets the tokens counted per media part.
    #[must_use]
    pub fn with_media_tokens(mut self, tokens: u64) -> Self {
        self.media_tokens = tokens;
        self
    }

    /// Sets the padding factor.
    #[must_use]
    pub fn with_padding(mut self, padding: f64) -> Self {
        self.padding = padding;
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
                    _ => 0.0,
                },
                _ => 0.0,
            }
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
            let trailing = piece.len() - word.len();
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

fn pad(tokens: f64, padding: f64) -> u64 {
    // Token counts are far below `u64::MAX`, so the cast cannot overflow.
    (tokens * padding).ceil().max(0.0) as u64
}

impl TokenCounter for HeuristicCounter {
    fn count<'a>(&'a self, request: &'a ChatRequest) -> BoxFuture<'a, TokenEstimate> {
        Box::pin(std::future::ready(self.estimate(request)))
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
