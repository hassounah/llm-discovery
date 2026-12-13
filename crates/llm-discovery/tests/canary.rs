//! The canary test (plan step 2.5, review Sec H2).
//!
//! Unique secrets are run through the credential flows (authenticated, rejected, a refused
//! redirect, a port guess and a Basic credential) while a capturing subscriber records every log
//! line and span at every level, for the whole process. Afterwards neither the secrets nor their
//! `Basic` base64 forms may appear in that capture, in the JSON of any result, or in any error or
//! option formatted with `{}` or `{:?}`.
//!
//! This is its own test binary because the capturing subscriber is the process-wide default,
//! installed once before anything runs.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::time::Instant;

use llm_discovery::{
    Credential, Credentials, ProbeError, ProviderId, Providers, ScanOptions, probe_with,
};
use support::logcap::capture_global;
use support::{
    Behaviour, RawServer, Responder, answer, authorization, gated_routes, has_bearer, head_path,
    ollama_routes, redirect, unauthorized,
};

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64(input: &[u8]) -> String {
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(B64[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A fresh value on every call. It takes no literal argument: CodeQL's hard-coded-credential rule
/// traces a literal through `format!` into the credential.
fn unique() -> String {
    let r = RandomState::new().hash_one((Instant::now(), std::process::id()));
    format!("canary-{r:016x}")
}

fn options(creds: Credentials) -> ScanOptions {
    ScanOptions::builder().credentials(creds).build().unwrap()
}

fn on(id: ProviderId, server: &RawServer) -> Providers {
    Providers::builtin()
        .set_ports(id, [server.addr.port()])
        .unwrap()
}

fn url(server: &RawServer) -> String {
    format!("127.0.0.1:{}", server.addr.port())
}

/// Everything a run printed or serialized, to search afterwards.
#[derive(Default)]
struct Output(String);

impl Output {
    fn record(&mut self, result: &Result<llm_discovery::ProbeReport, ProbeError>) {
        match result {
            Ok(report) => {
                self.0.push_str(&serde_json::to_string(report).unwrap());
                self.0.push_str(&format!("\n{report:?}\n"));
                for w in &report.warnings {
                    self.0.push_str(&format!("{w:?}\n"));
                }
            }
            Err(e) => self.0.push_str(&format!("{e} {e:?}\n")),
        }
    }
}

#[tokio::test]
async fn no_credential_reaches_a_log_a_result_an_error_or_a_debug_print() {
    let captured = capture_global();
    let global = unique();
    let provider = unique();
    let password = unique();
    let user = "canary-user";
    let basic = base64(format!("{user}:{password}").as_bytes());
    let mut out = Output::default();

    // Authenticated: a server that gates everything and accepts the global key.
    let routes = ollama_routes();
    let ok = RawServer::start(Behaviour::Respond(Responder::new(gated_routes(
        &global,
        &[],
        routes.clone(),
    ))))
    .await;
    let creds = Credentials::bearer(global.clone());
    let opts = options(creds.clone());
    let result = probe_with(&url(&ok), &on(ProviderId::OLLAMA, &ok), &opts).await;
    assert!(result.is_ok(), "{result:?}");
    out.record(&result);
    let authenticated_port = ok.addr.port();

    // Rejected: the same kind of server, with a key it does not accept.
    let strict = RawServer::start(Behaviour::Respond(Responder::new(gated_routes(
        "not-the-key",
        &[],
        routes.clone(),
    ))))
    .await;
    let result = probe_with(&url(&strict), &on(ProviderId::OLLAMA, &strict), &opts).await;
    assert!(matches!(
        result,
        Err(ProbeError::CredentialsRejected { .. })
    ));
    out.record(&result);

    // A refused redirect: the authenticated model list answers 302.
    let g = global.clone();
    let r = routes.clone();
    let bouncing = RawServer::start(Behaviour::Respond(Responder::new(move |head: &str| {
        let path = head_path(head);
        if !has_bearer(head, &g) {
            return unauthorized();
        }
        if path == "/api/tags" {
            return redirect("/moved");
        }
        answer(&r, &path)
    })))
    .await;
    let result = probe_with(&url(&bouncing), &on(ProviderId::OLLAMA, &bouncing), &opts).await;
    assert!(bouncing.requests().iter().all(|h| head_path(h) != "/moved"));
    out.record(&result);

    // A port guess: an impostor on the LiteLLM port, offered a global and a provider key.
    let impostor = RawServer::start(Behaviour::Static(unauthorized())).await;
    let both = Credentials::bearer(global.clone())
        .for_provider(ProviderId::LITELLM, Credential::bearer(provider.clone()));
    let result = probe_with(
        &url(&impostor),
        &on(ProviderId::LITELLM, &impostor),
        &options(both.clone()),
    )
    .await;
    out.record(&result);
    for head in impostor.requests() {
        assert_ne!(
            authorization(&head).as_deref(),
            Some(format!("Bearer {provider}").as_str()),
            "the provider key reached an impostor"
        );
    }

    // A Basic credential, accepted.
    let want = format!("Basic {basic}");
    let r = routes.clone();
    let basic_server = RawServer::start(Behaviour::Respond(Responder::new(move |head: &str| {
        if authorization(head).as_deref() == Some(want.as_str()) {
            answer(&r, &head_path(head))
        } else {
            unauthorized()
        }
    })))
    .await;
    let with_basic = Credentials::new().global(Credential::basic(user, password.clone()));
    let result = probe_with(
        &url(&basic_server),
        &on(ProviderId::OLLAMA, &basic_server),
        &options(with_basic.clone()),
    )
    .await;
    assert!(result.is_ok(), "{result:?}");
    out.record(&result);

    // Debug output of everything that holds a secret.
    for text in [
        format!("{creds:?}"),
        format!("{both:?}"),
        format!("{with_basic:?}"),
        format!("{opts:?}"),
        format!("{:?}", Credential::bearer(global.clone())),
        format!("{:?}", Credential::basic(user, password.clone())),
    ] {
        out.0.push_str(&text);
    }

    let log = captured.text();
    assert!(
        log.contains("credential presented:"),
        "the audit line was captured: {log}"
    );
    let needles = [
        ("global key", global.clone()),
        ("provider key", provider.clone()),
        ("basic password", password.clone()),
        ("basic credential", basic.clone()),
        ("base64(global)", base64(global.as_bytes())),
        ("base64(provider)", base64(provider.as_bytes())),
        ("base64(password)", base64(password.as_bytes())),
    ];
    for (label, needle) in &needles {
        assert!(
            !log.contains(needle.as_str()),
            "needle `{label}` found in the captured log"
        );
        assert!(
            !out.0.contains(needle.as_str()),
            "needle `{label}` found in a result"
        );
    }

    // The audit line says the tier and the outcome, once per endpoint, in the fixed format.
    let line = |port: u16| -> Vec<String> {
        log.lines()
            .filter(|l| l.contains("credential presented:") && l.contains(&format!(":{port}")))
            .map(str::to_owned)
            .collect()
    };
    let lines = line(authenticated_port);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].contains("credential presented: tier=global plaintext=true outcome=authenticated"),
        "{}",
        lines[0]
    );
    assert!(lines[0].starts_with("WARN "), "{}", lines[0]);
}
