//! Replays the core's scan fixtures and this crate's chat fixtures on a `wiremock` server (plan step 2.4, T7).
//!
//! - **Scan fixtures** live in the core crate: `../llm-discovery/tests/fixtures/<provider>/<label>/manifest.json`.
//!   Each entry is one request the scan makes and the reply to give.
//! - **Chat fixtures** are this crate's own: `tests/fixtures/<provider>/chat/replies.json` (see `SYNTHETIC.md`
//!   beside them). All of them are synthetic.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::Value;
use wiremock::matchers::{body_json, header, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

/// One recorded request and its reply.
#[derive(Debug, Deserialize)]
pub struct Entry {
    pub method: String,
    pub path: String,
    #[serde(default)]
    pub req_body: Option<String>,
    pub status: u16,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub body: String,
}

/// A core scan fixture.
#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub expected_provider: String,
    pub expected_confidence: String,
    pub entries: Vec<Entry>,
}

fn core_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../llm-discovery/tests/fixtures")
}

/// The core's manifest for `provider` and `label`.
pub fn manifest(provider: &str, label: &str) -> Manifest {
    let file = core_root().join(provider).join(label).join("manifest.json");
    let text = std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
}

/// The `Authorization` value a gated server wants.
pub fn bearer(key: &str) -> String {
    format!("Bearer {key}")
}

/// Mounts every entry of `manifest`. With `key`, only a request carrying `Authorization: Bearer <key>`
/// gets these replies (they take priority over an ungated copy of the same path).
pub async fn mount_manifest(server: &MockServer, manifest: &Manifest, key: Option<&str>) {
    for entry in &manifest.entries {
        let mut mock = Mock::given(method(entry.method.as_str())).and(path(entry.path.as_str()));
        if let Some(body) = &entry.req_body
            && let Ok(json) = serde_json::from_str::<Value>(body)
        {
            mock = mock.and(body_json(json));
        }
        let mut priority = 5;
        if let Some(key) = key {
            mock = mock.and(header("authorization", bearer(key).as_str()));
            priority = 1;
        }
        let mime = entry
            .headers
            .get("content-type")
            .map_or("text/plain", String::as_str);
        let mut reply = ResponseTemplate::new(entry.status).set_body_raw(entry.body.clone(), mime);
        for (name, value) in &entry.headers {
            if !name.eq_ignore_ascii_case("content-type")
                && !name.eq_ignore_ascii_case("content-length")
            {
                reply = reply.insert_header(name.as_str(), value.as_str());
            }
        }
        mock.respond_with(reply)
            .with_priority(priority)
            .mount(server)
            .await;
    }
}

/// This crate's chat fixture for one provider.
#[derive(Debug, Clone)]
pub struct Replies {
    pub native: bool,
    pub json: Arc<Value>,
}

impl Replies {
    /// Loads `tests/fixtures/<provider>/chat/replies.json`.
    pub fn load(provider: &str) -> Self {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(provider)
            .join("chat/replies.json");
        let text =
            std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let json: Value =
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        assert_eq!(
            json["synthetic"],
            Value::Bool(true),
            "{provider}: fixtures say what they are"
        );
        Self {
            native: provider == "ollama",
            json: Arc::new(json),
        }
    }

    /// A string field of the fixture.
    pub fn text(&self, field: &str) -> &str {
        self.json[field]
            .as_str()
            .unwrap_or_else(|| panic!("replies.json has no string `{field}`"))
    }

    /// The path the chat call must take.
    pub fn chat_path(&self) -> &'static str {
        if self.native {
            "/api/chat"
        } else {
            "/v1/chat/completions"
        }
    }

    /// The path the embedding call must take.
    pub fn embed_path(&self) -> &'static str {
        if self.native {
            "/api/embed"
        } else {
            "/v1/embeddings"
        }
    }
}

/// Chooses the chat reply from the request: a stream, the answer after a tool result, a tool call, or a
/// plain reply.
struct ChatRoute(Replies);

impl Respond for ChatRoute {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
        let json = &self.0.json;
        let tool_result = body["messages"]
            .as_array()
            .is_some_and(|m| m.iter().any(|m| m["role"] == "tool"));
        if body["stream"] == Value::Bool(true) {
            let chunks = json["stream"].as_array().expect("stream chunks");
            return if self.0.native {
                let lines: String = chunks.iter().map(|c| format!("{c}\n")).collect();
                ResponseTemplate::new(200).set_body_raw(lines, "application/x-ndjson")
            } else {
                let mut sse: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
                sse.push_str("data: [DONE]\n\n");
                ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
            };
        }
        let reply = if tool_result {
            &json["tool_final"]
        } else if body.get("tools").is_some() {
            &json["tool_call_reply"]
        } else {
            &json["chat"]
        };
        ResponseTemplate::new(200).set_body_raw(reply.to_string(), "application/json")
    }
}

/// Mounts the chat and embedding routes. With `key`, only a request carrying that bearer is served.
pub async fn mount_chat(server: &MockServer, replies: &Replies, key: Option<&str>) {
    let mut chat = Mock::given(method("POST")).and(path(replies.chat_path()));
    let mut embed = Mock::given(method("POST")).and(path(replies.embed_path()));
    let mut priority = 5;
    if let Some(key) = key {
        chat = chat.and(header("authorization", bearer(key).as_str()));
        embed = embed.and(header("authorization", bearer(key).as_str()));
        priority = 1;
    }
    chat.respond_with(ChatRoute(replies.clone()))
        .with_priority(priority)
        .mount(server)
        .await;
    embed
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(replies.json["embed"].to_string(), "application/json"),
        )
        .with_priority(priority)
        .mount(server)
        .await;
}

/// Answers `401` on the chat and embedding routes for a request the gated mocks did not match.
pub async fn mount_unauthorized(server: &MockServer, replies: &Replies) {
    for route in [replies.chat_path(), replies.embed_path()] {
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(401).set_body_raw(
                r#"{"error":{"message":"unauthorized"}}"#,
                "application/json",
            ))
            .with_priority(5)
            .mount(server)
            .await;
    }
}
