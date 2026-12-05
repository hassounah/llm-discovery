//! The fixture manifest schema (TRD 7.2): plain serde types.

use serde::{Deserialize, Serialize};

/// The selected response headers. Nothing else is recorded, and no request headers are stored.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Headers {
    /// The `Server` header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server: Option<String>,
    /// The `Content-Type` header.
    #[serde(
        default,
        rename = "content-type",
        skip_serializing_if = "Option::is_none"
    )]
    pub content_type: Option<String>,
    /// The `WWW-Authenticate` header.
    #[serde(
        default,
        rename = "www-authenticate",
        skip_serializing_if = "Option::is_none"
    )]
    pub www_authenticate: Option<String>,
}

/// One recorded request and its response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    /// `GET` or `POST`.
    pub method: String,
    /// The request path.
    pub path: String,
    /// The request body, for POST requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub req_body: Option<String>,
    /// The response status.
    pub status: u16,
    /// The selected response headers.
    pub headers: Headers,
    /// The scrubbed response body, at most 64 KiB.
    pub body: String,
}

/// A fixture set: the recorded entries plus what the disambiguation matrix must find.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// The provider id the matrix must identify.
    pub expected_provider: String,
    /// The confidence the matrix must report (`Confirmed`, `Probable`, ...).
    pub expected_confidence: String,
    /// True for hand-written fixtures, false for recordings of a real server.
    pub synthetic: bool,
    /// When the recording was made, RFC 3339 UTC.
    pub recorded_at: String,
    /// The recorded requests.
    pub entries: Vec<Entry>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_round_trips_with_hyphenated_header_names() {
        let manifest = Manifest {
            expected_provider: "ollama".into(),
            expected_confidence: "Probable".into(),
            synthetic: false,
            recorded_at: "2026-12-05T10:00:00Z".into(),
            entries: vec![Entry {
                method: "GET".into(),
                path: "/".into(),
                req_body: None,
                status: 401,
                headers: Headers {
                    server: None,
                    content_type: Some("text/plain".into()),
                    www_authenticate: Some("Bearer".into()),
                },
                body: "no".into(),
            }],
        };
        let text = serde_json::to_string(&manifest).unwrap();
        assert!(text.contains("\"content-type\""), "{text}");
        assert!(text.contains("\"www-authenticate\""), "{text}");
        assert!(!text.contains("req_body"), "{text}");
        assert_eq!(serde_json::from_str::<Manifest>(&text).unwrap(), manifest);
    }
}
