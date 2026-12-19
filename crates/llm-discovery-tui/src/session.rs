//! The hint cache and the clipboard as the app uses them (plan 4.4, TRD 3.7).
//!
//! At start the cache is opened and its entries become cached rows. When Hints is on they are also
//! offered to the scan as `cached_hints`, which never receive a credential; if the sweep also finds
//! the same endpoint open, the sweep's result (with the normal credential rules) is used. After a
//! scan the endpoints it confirmed are merged into the cache and saved.

use std::io::stdout;
use std::net::IpAddr;
use std::time::Instant;

use llm_discovery::{
    Capability, Credentials, DiscoveredEndpoint, Hint, ProviderId, Providers, ScanOptions, Target,
    Targets,
};
use serde_json::json;
use tokio::sync::mpsc;

use crate::app::{App, CachedInfo, CopyPayload, EndpointView};
use crate::cache::{self, Cache, CacheEntry, MAX_ID_BYTES, MAX_MODEL_IDS, Notice};
use crate::chat::{ChatBackend, DisabledBackend};
use crate::cli::Cli;
use crate::clipboard::{self, System, Toast};
use crate::clock::Clock;
use crate::event_loop::{Hooks, ScanHandle};
use crate::forwarder;
use crate::msg::Envelope;
use crate::startup;
use crate::view;

/// The words for a cache notice. The cache is off, or part of it was ignored, and the scan goes on.
#[must_use]
pub fn notice_text(notice: &Notice) -> String {
    match notice {
        Notice::NoDirectory => "hint cache off: no cache directory (no home directory)".to_owned(),
        Notice::UnsafeDirectory(why) => format!("hint cache off: the directory is unsafe: {why}"),
        Notice::UnsafeFile(why) => format!("hint cache ignored: {why}"),
        Notice::Ignored(why) => format!("hint cache ignored: {why}"),
    }
}

/// Opens the cache and shows what it holds as cached rows. Does nothing with `--no-cache`.
///
/// Returns the notice to show when the cache could not be used or was partly ignored.
pub fn setup(app: &mut App, cli: &Cli, clock: &dyn Clock) -> Option<String> {
    app.now_unix = clock.now_unix();
    if cli.no_cache {
        return None;
    }
    let notice = match cache::default_dir() {
        None => Some(Notice::NoDirectory),
        Some(dir) => match Cache::open(&dir) {
            Err(notice) => Some(notice),
            Ok(cache) => {
                let loaded = cache.load(app.now_unix);
                app.cache_path = Some(cache.path().display().to_string());
                app.cache = Some(cache);
                load_rows(app, &loaded.entries);
                app.cached_entries = loaded.entries;
                loaded.notice
            }
        },
    };
    notice.as_ref().map(notice_text)
}

/// Adds a cached row for each entry whose origin is an address. A name cannot be a row key before
/// it is resolved, so a hint by name is still offered to the scan but is not shown until it answers.
pub fn load_rows(app: &mut App, entries: &[CacheEntry]) {
    let rechecked = app.rechecks_cached();
    for entry in entries {
        if let Some((key, view)) = cached_view(entry, rechecked) {
            app.endpoints.entry(key).or_insert(view);
        }
    }
    app.dirty = true;
}

/// The row for one cache entry, with its key. `None` when the origin is not an address.
fn cached_view(entry: &CacheEntry, rechecked: bool) -> Option<((IpAddr, u16), EndpointView)> {
    let origin = entry.hint.origin();
    let ip = origin
        .host_str()?
        .trim_matches(['[', ']'])
        .parse::<IpAddr>()
        .ok()?
        .to_canonical();
    let port = origin.port_or_known_default()?;
    let mut value = json!({
        "base_url": origin.as_str().trim_end_matches('/'),
        "host": {"ip": ip.to_string()},
        "port": port,
        "identification": {"confidence": "unidentified"},
        "auth": "unknown",
        "tls": {"kind": if origin.scheme() == "https" { "unverified" } else { "none" }},
        "source": "hint",
    });
    if let Some(id) = entry.hint.provider() {
        value["provider"] = json!(id.as_str());
        if let Some(def) = Providers::builtin().enabled().find(|d| d.id() == id) {
            value["provider_name"] = json!(def.display_name());
        }
    }
    let endpoint: DiscoveredEndpoint = serde_json::from_value(value).ok()?;
    let mut view = EndpointView::new(endpoint);
    view.cached = Some(CachedInfo {
        last_seen_unix: entry.last_seen_unix,
        rechecked,
    });
    Some(((ip, port), view))
}

/// The hints to offer the scan: the cache's entries, and only when Hints is on (OI-21). Without
/// Hints the library would ignore them and warn; the rows are shown either way.
#[must_use]
pub fn cached_hints(app: &App) -> Vec<Hint> {
    if !app.capabilities.contains(Capability::Hints) {
        return Vec::new();
    }
    app.cached_entries.iter().map(|e| e.hint.clone()).collect()
}

/// The entries for what this scan confirmed: every endpoint it identified, with the models it
/// served. Cached rows it did not confirm are not here; [`cache::merge`] keeps them.
#[must_use]
pub fn confirmed_entries(app: &App, now_unix: u64) -> Vec<CacheEntry> {
    let models = app.models.models();
    app.endpoints
        .values()
        .filter(|v| v.cached.is_none())
        .filter_map(|v| {
            let provider = v.endpoint.provider.clone()?;
            let hint = Hint::new(v.endpoint.base_url.clone())
                .ok()?
                .with_provider(provider);
            let model_ids = models
                .iter()
                .filter(|m| {
                    (m.endpoint.host.ip, m.endpoint.port) == (v.endpoint.host.ip, v.endpoint.port)
                })
                .map(|m| m.id().to_owned())
                .filter(|id| !id.is_empty() && id.len() <= MAX_ID_BYTES)
                .take(MAX_MODEL_IDS)
                .collect();
            Some(CacheEntry {
                hint,
                last_seen_unix: now_unix,
                model_ids,
            })
        })
        .collect()
}

/// The credentials from the environment. A provider's own `LLM_DISCOVERY_TOKEN_<ID>` also opts that
/// provider in to receiving its key on a port-guessed endpoint (a server that answers 401 on every
/// path, so only its port suggests what it is). The library's default stays strict; this is the
/// TUI's decision. The key still goes only to in-scope servers that ask for authentication.
fn env_credentials() -> Credentials {
    let vars = crate::utf8_vars(std::env::vars_os());
    let ids = Providers::builtin()
        .enabled()
        .map(|def| def.id().clone())
        .collect::<Vec<_>>();
    startup::token_providers(&vars, ids)
        .into_iter()
        .fold(Credentials::from_env(), |creds, id| {
            creds.allow_provider_key_on_port_guess(id)
        })
}

/// The scan options the starter uses: the capabilities and providers on screen, the cached hints,
/// and the credentials from the environment.
///
/// # Errors
///
/// The library's message when the options do not validate.
pub fn scan_options(app: &App, cli: &Cli) -> Result<ScanOptions, String> {
    let mut builder = ScanOptions::builder()
        .capabilities(app.capabilities)
        .cached_hints(cached_hints(app))
        .credentials(env_credentials())
        .allow_public_targets(app.allow_public)
        .accept_invalid_certs(cli.insecure)
        .raise_fd_limit(!cli.no_raise_fd_limit);
    if let Some(path) = &cli.ca_file {
        builder = builder.ca_file(path);
    }
    builder.build().map_err(|e| e.to_string())
}

/// The providers a scan looks for: those ticked in the providers panel.
///
/// # Errors
///
/// The library's message when none can be selected.
pub fn scan_providers(app: &App) -> Result<Providers, String> {
    let ids: Vec<ProviderId> = app.enabled_providers();
    let mut providers = Providers::only(ids).map_err(|e| e.to_string())?;
    for (id, port) in &app.extra_ports {
        providers = providers
            .add_ports(id.clone(), [*port])
            .map_err(|e| e.to_string())?;
    }
    Ok(providers)
}

/// Why a scan could not be started: the library's stable code and its message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartError {
    /// The `ScanError::code()` string, or `options` or `target` for what is checked here.
    pub code: String,
    /// The message to show.
    pub message: String,
}

impl StartError {
    fn new(code: &str, message: impl ToString) -> Self {
        Self {
            code: code.to_owned(),
            message: message.to_string(),
        }
    }
}

/// Opens the library's event stream for what is on screen. No targets means this machine's
/// networks. Must run inside the tokio runtime.
///
/// # Errors
///
/// A [`StartError`] for bad options, providers or targets, or a client that cannot be built.
pub fn open_stream(app: &App, cli: &Cli) -> Result<llm_discovery::ScanStream, StartError> {
    let options = scan_options(app, cli).map_err(|m| StartError::new("options", m))?;
    let providers = scan_providers(app).map_err(|m| StartError::new("options", m))?;
    let text = app.targets_text.trim();
    let targets = if text.is_empty() {
        Targets::from(Target::local())
    } else {
        Targets::parse(text).map_err(|e| StartError::new("target", e))?
    };
    llm_discovery::scan_stream_with(&providers, targets, &options)
        .map_err(|e| StartError::new(e.code(), e))
}

/// Starts a scan from what is on screen: builds the options and providers, starts the library's
/// stream, and spawns the forwarder that feeds `tx`. No targets means this machine's networks.
///
/// Must run inside the tokio runtime.
///
/// # Errors
///
/// The code and message to show as the scan's failure: bad options, targets or providers.
pub fn start_scan(
    app: &App,
    cli: &Cli,
    tx: mpsc::Sender<Envelope>,
    generation: u64,
) -> Result<ScanHandle, StartError> {
    let stream = open_stream(app, cli)?;
    let token = stream.cancel_token();
    tokio::spawn(forwarder::forward(stream, tx, forwarder::TICK, generation));
    Ok(ScanHandle {
        cancel: Box::new(move || token.cancel()),
    })
}

/// The real hooks: the system clipboard, the terminal for OSC 52, and the cache.
pub struct Session<C: Clock> {
    clipboard: System,
    clock: C,
    chat: Box<dyn ChatBackend>,
}

impl<C: Clock> Session<C> {
    /// Hooks that tell time with `clock`. Chat is refused until [`Session::with_chat`] says otherwise.
    pub fn new(clock: C) -> Self {
        Self {
            clipboard: System::default(),
            clock,
            chat: Box::new(DisabledBackend),
        }
    }

    /// The same hooks, with `backend` answering chat turns (`main` passes the agent backend).
    #[must_use]
    #[allow(dead_code)] // Used by main.rs only with the `chat` feature.
    pub fn with_chat(mut self, backend: Box<dyn ChatBackend>) -> Self {
        self.chat = backend;
        self
    }
}

impl<C: Clock> Hooks for Session<C> {
    fn chat(&self) -> &dyn ChatBackend {
        self.chat.as_ref()
    }

    fn copy(&mut self, app: &App, payload: &CopyPayload) -> Toast {
        let label = view::render_safe(&payload.label);
        let size = view::bytes_label(u64::try_from(payload.json.len()).unwrap_or(u64::MAX));
        let (_, toast) = clipboard::copy(
            &payload.json,
            &label,
            &size,
            &mut self.clipboard,
            &mut stdout(),
            app.cache.as_ref(),
        );
        toast
    }

    fn scan_ended(&mut self, app: &mut App) {
        app.now_unix = self.clock.now_unix();
        app.mark_cached_not_found();
        let Some(cache) = app.cache.clone() else {
            return;
        };
        let confirmed = confirmed_entries(app, app.now_unix);
        if confirmed.is_empty() {
            return;
        }
        let merged = cache::merge(app.cached_entries.clone(), confirmed, app.now_unix);
        match cache.save(&merged) {
            Ok(()) => app.cached_entries = merged,
            Err(e) => {
                let toast = Toast {
                    text: format!("hint cache not saved: {e}"),
                    sticky: false,
                };
                app.set_toast(&toast, Instant::now());
            }
        }
    }
}

#[cfg(test)]
mod tests;
