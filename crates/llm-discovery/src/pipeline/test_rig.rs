//! A fake-transport rig shared by the Identify, Enrich and probe tests.

use std::net::IpAddr;
use std::sync::Arc;

use serde_json::{Value, json};

use super::identify::{Env, Target};
use super::stage::HostCtx;
use crate::cancel::CancelToken;
use crate::credentials::HintKind;
use crate::model::Source;
use crate::options::ScanOptions;
use crate::provider::Providers;
use crate::target::HostRef;
use crate::test_support::fake_transport::{Canned, FakeTransport, RouteBuilder};

/// The address every rig endpoint lives at.
pub(crate) const HOST: &str = "10.0.0.5";

/// A transport, a registry, options and a cancel token.
pub(crate) struct Rig {
    pub(crate) ft: FakeTransport,
    pub(crate) providers: Providers,
    pub(crate) options: ScanOptions,
    pub(crate) cancel: CancelToken,
}

impl Rig {
    /// The built-in providers and the standard options. Unrouted paths on a routed port answer
    /// 404, as a real server does.
    pub(crate) fn new() -> Self {
        Self {
            ft: FakeTransport::new().with_404_for_unrouted_paths(),
            providers: Providers::builtin(),
            options: ScanOptions::standard(),
            cancel: CancelToken::new(),
        }
    }

    pub(crate) fn env(&self) -> Env<'_> {
        Env {
            transport: &self.ft,
            providers: &self.providers,
            options: &self.options,
            cancel: &self.cancel,
            global_http: None,
        }
    }

    pub(crate) fn host_ctx(&self) -> Arc<HostCtx> {
        Arc::new(HostCtx::new(self.options.per_host_concurrency))
    }

    /// Answers a GET of `path` on `port` with `canned`.
    pub(crate) fn get(&self, port: u16, path: &str, canned: Canned) -> &Self {
        self.ft
            .route(RouteBuilder::get(HOST, port, path).respond(canned));
        self
    }

    /// Answers a GET of `path` on `port` with 200 and `body`.
    pub(crate) fn json(&self, port: u16, path: &str, body: Value) -> &Self {
        self.get(port, path, Canned::json(200, body))
    }

    /// An Ollama server on `port`, with one model.
    pub(crate) fn ollama(&self, port: u16) -> &Self {
        self.get(port, "/", Canned::text(200, "Ollama is running"));
        self.json(port, "/api/version", json!({"version": "0.5.1"}));
        self.json(
            port,
            "/api/tags",
            json!({"models": [{"name": "llama3.2:latest", "size": 2_019_393_189_u64,
                "details": {"quantization_level": "Q4_K_M", "parameter_size": "3.2B",
                            "family": "llama", "format": "gguf"}}]}),
        )
    }
}

/// The ids of the requests the transport saw, as `METHOD path`.
pub(crate) fn seen(ft: &FakeTransport) -> Vec<String> {
    ft.requests()
        .iter()
        .map(|r| format!("{:?} {}", r.method, r.path))
        .collect()
}

/// A target at [`HOST`]:`port` found by the sweep.
pub(crate) fn target(port: u16) -> Target {
    Target {
        host: HostRef {
            ip: HOST
                .parse::<IpAddr>()
                .unwrap_or(IpAddr::from([10, 0, 0, 5])),
            hostname: None,
        },
        port,
        pin: Vec::new(),
        scheme: None,
        provider_hint: None,
        hint_kind: HintKind::None,
        source: Source::Target,
        in_scope: true,
        out_of_target: false,
    }
}
