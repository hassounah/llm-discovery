use std::fs;
use std::time::Instant;

use clap::Parser;
use llm_discovery::{Capabilities, Capability, DiscoveredModel, ScanEvent};
use serde_json::{Value, json};

use super::*;
use crate::app::SelectionKey;
use crate::chat::{ChatBackend, Conversation, FailedConversation, TurnRequest};
use crate::clock::FixedClock;
use crate::msg::{AppMsg, Envelope};

const NOW: u64 = 1_800_000_000;
const DAY: u64 = 86_400;
const GEN: u64 = 1;

fn cli(args: &[&str]) -> Cli {
    Cli::try_parse_from(std::iter::once("llm-discovery-tui").chain(args.iter().copied()))
        .expect("arguments")
}

fn hint(origin: &str, provider: Option<&str>) -> Hint {
    let mut value = json!({"origin": origin});
    if let Some(p) = provider {
        value["provider"] = json!(p);
    }
    serde_json::from_value(value).expect("hint")
}

fn entry(origin: &str, provider: Option<&str>, age_days: u64) -> CacheEntry {
    CacheEntry {
        hint: hint(origin, provider),
        last_seen_unix: NOW - age_days * DAY,
        model_ids: vec!["llama3".to_owned()],
    }
}

fn endpoint_json(ip: &str, port: u16, provider: &str) -> Value {
    json!({
        "base_url": format!("http://{ip}:{port}"), "host": {"ip": ip}, "port": port,
        "provider": provider, "provider_name": "Ollama", "version": "0.13.1",
        "identification": {"confidence": "confirmed"},
        "auth": "not_required", "tls": {"kind": "none"}, "source": "target"
    })
}

fn feed(app: &mut App, events: &[Value]) {
    for e in events {
        let ev: ScanEvent = serde_json::from_value(e.clone()).expect("event");
        app.on_msg(Envelope {
            generation: GEN,
            msg: AppMsg::Event(Box::new(ev)),
        });
    }
}

fn started(caps: &[&str]) -> Value {
    json!({"event": "started", "scan_id": "s1", "targets": ["10.0.0.0/24"], "hosts": 254,
        "ports": [11434], "capabilities": caps, "permits": {"connect": 4, "http": 2}})
}

fn finished() -> Value {
    json!({"event": "finished", "scan_id": "s1", "duration_ms": 5, "hosts": 254,
        "ports_probed": 11, "ports_open": 3, "endpoints": 1, "endpoints_auth_required": 0,
        "endpoints_tls_failed": 0, "models": 1, "warnings": 0, "cancelled": false,
        "deadline_exceeded": false, "permits": {"connect": 4, "http": 2}})
}

fn model_found(ep: &Value, id: &str) -> Value {
    json!({"event": "model_found", "model": {"schema_version": 1, "endpoint": ep,
        "card": {"id": id, "load_state": "unknown", "enriched": false}}})
}

/// An app that has run a scan which found one Ollama server with one model.
fn scanned() -> App {
    let mut app = App::new(100, 30);
    app.scan_started(GEN);
    let ep = endpoint_json("10.0.0.5", 11434, "ollama");
    feed(
        &mut app,
        &[
            started(&["hints", "port_sweep", "identify"]),
            json!({"event": "provider_identified", "endpoint": ep}),
            model_found(&ep, "llama3:8b"),
            finished(),
        ],
    );
    app
}

fn app_with_cache(dir: &std::path::Path) -> App {
    let mut app = App::new(100, 30);
    app.cache = Some(Cache::open(dir).expect("cache"));
    app
}

// ---- cached rows -----------------------------------------------------------------------------

#[test]
fn an_entry_with_an_address_becomes_a_cached_row() {
    let entries = [
        entry("http://10.0.0.5:11434", Some("ollama"), 3),
        entry("http://[fd00::7]:8080", None, 1),
        entry("https://10.0.0.9", Some("vllm"), 2),
    ];
    let mut app = App::new(100, 30);
    app.capabilities = Capabilities::STANDARD.with(Capability::Hints);
    load_rows(&mut app, &entries);
    assert_eq!(app.endpoints.len(), 3);
    let v = app
        .endpoints
        .get(&("10.0.0.5".parse().unwrap(), 11434))
        .expect("row");
    assert_eq!(
        v.endpoint.provider.as_ref().map(ProviderId::as_str),
        Some("ollama")
    );
    assert_eq!(v.endpoint.provider_name.as_deref(), Some("Ollama"));
    assert_eq!(
        v.cached,
        Some(CachedInfo {
            last_seen_unix: NOW - 3 * DAY,
            rechecked: true
        })
    );
    assert!(!v.not_found);
    // An IPv6 literal and an https default port work too.
    assert!(
        app.endpoints
            .contains_key(&("fd00::7".parse().unwrap(), 8080))
    );
    assert!(
        app.endpoints
            .contains_key(&("10.0.0.9".parse().unwrap(), 443))
    );
}

#[test]
fn an_entry_with_a_name_is_not_a_row_but_is_still_a_hint() {
    let entries = [entry("http://box.lan:11434", Some("ollama"), 1)];
    let mut app = App::new(100, 30);
    app.capabilities = Capabilities::STANDARD.with(Capability::Hints);
    app.cached_entries = entries.to_vec();
    load_rows(&mut app, &entries);
    assert!(app.endpoints.is_empty());
    assert_eq!(cached_hints(&app).len(), 1);
}

#[test]
fn cached_rows_say_whether_the_scan_will_recheck_them() {
    let entries = [entry("http://10.0.0.5:11434", None, 1)];
    let mut app = App::new(100, 30);
    app.capabilities = Capabilities::STANDARD.without(Capability::Hints);
    load_rows(&mut app, &entries);
    assert!(
        app.endpoints
            .values()
            .all(|v| v.cached.is_some_and(|c| !c.rechecked))
    );
    // Starting a scan with Hints on updates the rows.
    app.capabilities = Capabilities::STANDARD.with(Capability::Hints);
    app.scan_started(GEN);
    assert!(
        app.endpoints
            .values()
            .all(|v| v.cached.is_some_and(|c| c.rechecked))
    );
}

#[test]
fn cached_hints_are_offered_only_when_hints_is_on() {
    let mut app = App::new(100, 30);
    app.cached_entries = vec![entry("http://10.0.0.5:11434", Some("ollama"), 1)];
    app.capabilities = Capabilities::STANDARD.without(Capability::Hints);
    assert!(cached_hints(&app).is_empty(), "OI-21: not without Hints");
    app.capabilities = Capabilities::STANDARD.with(Capability::Hints);
    assert_eq!(cached_hints(&app).len(), 1);
}

#[test]
fn the_scan_options_carry_the_cached_hints_and_the_flags() {
    let mut app = App::new(100, 30);
    app.cached_entries = vec![entry("http://10.0.0.5:11434", Some("ollama"), 1)];
    app.capabilities = Capabilities::STANDARD.with(Capability::Hints);
    app.allow_public = true;
    let options = scan_options(&app, &cli(&["--insecure"])).expect("options");
    assert_eq!(options.cached_hints().len(), 1);
    assert!(
        options.hints().is_empty(),
        "a cached entry is never an explicit hint"
    );
    assert!(options.accept_invalid_certs());
    assert!(options.allow_public_targets());
    assert!(options.raise_fd_limit());
    let off = scan_options(&app, &cli(&["--no-raise-fd-limit"])).expect("options");
    assert!(!off.raise_fd_limit());
}

#[test]
fn the_providers_of_a_scan_are_the_ticked_ones() {
    let mut app = App::new(100, 30);
    let first = app.providers.first().expect("provider").id.clone();
    app.select_providers(std::slice::from_ref(&first));
    let providers = scan_providers(&app).expect("providers");
    let ids: Vec<_> = providers.enabled().map(|d| d.id().clone()).collect();
    assert_eq!(ids, [first]);
}

// ---- setup -----------------------------------------------------------------------------------

#[test]
fn no_cache_leaves_the_app_without_a_cache_and_reads_the_clock() {
    let mut app = App::new(100, 30);
    let notice = setup(&mut app, &cli(&["--no-cache"]), &FixedClock(NOW));
    assert_eq!(notice, None);
    assert!(app.cache.is_none() && app.cache_path.is_none());
    assert!(app.endpoints.is_empty());
    assert_eq!(app.now_unix, NOW);
}

#[test]
fn notices_read_as_sentences_that_name_the_consequence() {
    for (notice, starts) in [
        (Notice::NoDirectory, "hint cache off"),
        (Notice::UnsafeDirectory("x".into()), "hint cache off"),
        (Notice::UnsafeFile("x".into()), "hint cache ignored"),
        (Notice::Ignored("x".into()), "hint cache ignored"),
    ] {
        assert!(notice_text(&notice).starts_with(starts), "{notice:?}");
    }
}

// ---- remembering a scan ----------------------------------------------------------------------

#[test]
fn what_a_scan_confirmed_becomes_entries_with_its_models() {
    let app = scanned();
    let entries = confirmed_entries(&app, NOW);
    assert_eq!(entries.len(), 1);
    let e = entries.first().expect("entry");
    assert_eq!(e.hint.origin().as_str(), "http://10.0.0.5:11434/");
    assert_eq!(e.hint.provider().map(ProviderId::as_str), Some("ollama"));
    assert_eq!(e.last_seen_unix, NOW);
    assert_eq!(e.model_ids, ["llama3:8b"]);
}

#[test]
fn an_unidentified_endpoint_and_a_cached_row_are_not_confirmed() {
    let mut app = scanned();
    let mut other = endpoint_json("10.0.0.6", 8080, "ollama");
    other.as_object_mut().expect("object").remove("provider");
    feed(
        &mut app,
        &[json!({"event": "provider_identified", "endpoint": other})],
    );
    load_rows(
        &mut app,
        &[entry("http://10.0.0.7:11434", Some("ollama"), 1)],
    );
    let entries = confirmed_entries(&app, NOW);
    assert_eq!(entries.len(), 1, "only the identified, confirmed one");
}

#[test]
fn a_finished_scan_is_merged_into_the_cache_and_saved() {
    let dir = tempfile::tempdir().expect("dir");
    let mut app = scanned();
    app.cache = Some(Cache::open(&dir.path().join("c")).expect("cache"));
    app.cached_entries = vec![
        entry("http://10.0.0.8:3000", Some("vllm"), 5),
        // Older than the retention period: dropped by the merge.
        entry("http://10.0.0.9:3000", Some("vllm"), 40),
    ];
    let mut session = Session::new(FixedClock(NOW));
    session.scan_ended(&mut app);

    let cache = app.cache.clone().expect("cache");
    let loaded = cache.load(NOW);
    assert_eq!(loaded.notice, None);
    let origins: Vec<&str> = loaded
        .entries
        .iter()
        .map(|e| e.hint.origin().as_str())
        .collect();
    assert_eq!(origins, ["http://10.0.0.5:11434/", "http://10.0.0.8:3000/"]);
    assert_eq!(app.cached_entries, loaded.entries);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(cache.path())
            .expect("file")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }
}

#[test]
fn the_saved_file_has_no_credential_in_it() {
    let dir = tempfile::tempdir().expect("dir");
    let mut app = scanned();
    app.cache = Some(Cache::open(&dir.path().join("c")).expect("cache"));
    Session::new(FixedClock(NOW)).scan_ended(&mut app);
    let text = fs::read_to_string(app.cache.expect("cache").path()).expect("file");
    for word in ["token", "bearer", "authorization", "secret", "password"] {
        assert!(
            !text.to_ascii_lowercase().contains(word),
            "{word} in {text}"
        );
    }
}

#[test]
fn a_scan_that_confirmed_nothing_leaves_the_cache_alone() {
    let dir = tempfile::tempdir().expect("dir");
    let mut app = app_with_cache(&dir.path().join("c"));
    app.cached_entries = vec![entry("http://10.0.0.8:3000", Some("vllm"), 5)];
    app.scan_started(GEN);
    feed(&mut app, &[started(&["hints", "identify"]), finished()]);
    Session::new(FixedClock(NOW)).scan_ended(&mut app);
    let cache = app.cache.expect("cache");
    assert!(!cache.path().exists(), "nothing was written");
}

#[test]
fn a_scan_with_hints_on_marks_the_cached_rows_it_did_not_find() {
    let mut app = App::new(100, 30);
    load_rows(&mut app, &[entry("http://10.0.0.8:3000", Some("vllm"), 5)]);
    app.scan_started(GEN);
    feed(&mut app, &[started(&["hints", "identify"]), finished()]);
    Session::new(FixedClock(NOW)).scan_ended(&mut app);
    assert!(app.endpoints.values().all(|v| v.not_found));

    // Without Hints the rows were never looked at, so nothing is "not found".
    let mut app = App::new(100, 30);
    load_rows(&mut app, &[entry("http://10.0.0.8:3000", Some("vllm"), 5)]);
    app.scan_started(GEN);
    feed(
        &mut app,
        &[started(&["port_sweep", "identify"]), finished()],
    );
    Session::new(FixedClock(NOW)).scan_ended(&mut app);
    assert!(app.endpoints.values().all(|v| !v.not_found));
}

#[test]
fn a_cached_row_the_scan_confirms_is_replaced_by_the_real_endpoint() {
    let mut app = App::new(100, 30);
    load_rows(
        &mut app,
        &[entry("http://10.0.0.5:11434", Some("ollama"), 5)],
    );
    app.scan_started(GEN);
    let ep = endpoint_json("10.0.0.5", 11434, "ollama");
    feed(
        &mut app,
        &[
            started(&["hints", "identify"]),
            json!({"event": "provider_identified", "endpoint": ep}),
            finished(),
        ],
    );
    assert!(app.endpoints.values().all(|v| v.cached.is_none()));
    Session::new(FixedClock(NOW)).scan_ended(&mut app);
    assert!(app.endpoints.values().all(|v| !v.not_found));
}

// ---- the copy key ----------------------------------------------------------------------------

fn select(app: &mut App, key: SelectionKey) {
    app.selection = Some(key);
}

#[test]
fn copy_gives_a_models_json_and_an_endpoints_json() {
    let mut app = scanned();
    select(
        &mut app,
        SelectionKey::Model("http://10.0.0.5:11434".to_owned(), "llama3:8b".to_owned()),
    );
    let model = app.copy_payload().expect("payload");
    assert_eq!(model.label, "llama3:8b");
    let parsed: Value = serde_json::from_str(&model.json).expect("json");
    assert_eq!(parsed["card"]["id"], "llama3:8b");
    assert!(model.json.contains('\n'), "pretty");

    select(
        &mut app,
        SelectionKey::Endpoint("http://10.0.0.5:11434".to_owned()),
    );
    let endpoint = app.copy_payload().expect("payload");
    assert_eq!(endpoint.label, "http://10.0.0.5:11434");
    let parsed: Value = serde_json::from_str(&endpoint.json).expect("json");
    assert_eq!(parsed["provider"], "ollama");
}

#[test]
fn copy_refuses_a_cached_row_and_an_empty_selection() {
    let mut app = App::new(100, 30);
    assert_eq!(app.copy_payload(), Err(view::COPY_NOTHING));
    load_rows(
        &mut app,
        &[entry("http://10.0.0.5:11434", Some("ollama"), 1)],
    );
    select(
        &mut app,
        SelectionKey::Endpoint("http://10.0.0.5:11434".to_owned()),
    );
    assert_eq!(app.copy_payload(), Err("confirm with a scan first"));
    select(
        &mut app,
        SelectionKey::Endpoint("http://10.9.9.9:1".to_owned()),
    );
    assert_eq!(app.copy_payload(), Err(view::COPY_NOTHING));
}

#[test]
fn the_copy_key_asks_the_loop_to_copy() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    use crate::app::Effect;
    let mut app = scanned();
    let effect = app.on_key(&KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE));
    assert_eq!(effect, Effect::Copy);
}

#[test]
fn a_toast_goes_after_its_lifetime_unless_it_is_sticky() {
    let mut app = App::new(100, 30);
    let now = Instant::now();
    app.set_toast(
        &Toast {
            text: "Copied x (2 B) to clipboard".to_owned(),
            sticky: false,
        },
        now,
    );
    assert_eq!(app.status.as_deref(), Some("Copied x (2 B) to clipboard"));
    app.expire_toast(now + crate::app::TOAST_LIFETIME / 2);
    assert!(app.status.is_some());
    app.expire_toast(now + crate::app::TOAST_LIFETIME);
    assert!(app.status.is_none());

    app.set_toast(
        &Toast {
            text: "Clipboard unavailable; wrote /x".to_owned(),
            sticky: true,
        },
        now,
    );
    app.expire_toast(now + crate::app::TOAST_LIFETIME * 100);
    assert!(app.status.is_some(), "a sticky toast stays");
}

#[test]
fn all_three_copy_toasts_reach_the_footer() {
    use crate::clipboard::{Clipboard, copy};
    use crate::style::{ColorMode, Styles};
    use crate::test_render::render;

    struct Down;
    impl Clipboard for Down {
        fn set_text(&mut self, _: &str) -> Result<(), String> {
            Err("no display".to_owned())
        }
    }
    struct Up;
    impl Clipboard for Up {
        fn set_text(&mut self, _: &str) -> Result<(), String> {
            Ok(())
        }
    }
    struct Closed;
    impl std::io::Write for Closed {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let dir = tempfile::tempdir().expect("dir");
    let cache = Cache::open(&dir.path().join("c")).expect("cache");
    let path = cache.path().with_file_name(cache::COPIED);
    let cases = [
        (
            copy("{}", "llama3", "2 B", &mut Up, &mut Vec::new(), None).1,
            "Copied llama3 (2 B) to clipboard".to_owned(),
        ),
        (
            copy("{}", "llama3", "2 B", &mut Down, &mut Vec::new(), None).1,
            "Sent via OSC 52 (terminal may ignore it)".to_owned(),
        ),
        (
            copy("{}", "llama3", "2 B", &mut Down, &mut Closed, Some(&cache)).1,
            format!("Clipboard unavailable; wrote {}", path.display()),
        ),
    ];
    for (toast, want) in cases {
        assert_eq!(toast.text, want);
        let mut app = App::new(200, 30);
        app.set_toast(&toast, Instant::now());
        let screen = render(&app, &Styles::new(ColorMode::Plain), 200, 30);
        assert!(screen.contains(&want), "{want}\n{screen}");
    }
}

#[test]
fn the_help_modal_shows_where_the_cache_lives() {
    use crate::app::{InputMode, Modal};
    use crate::style::{ColorMode, Styles};
    use crate::test_render::render;

    let mut app = App::new(140, 40);
    // Short and fixed, so the line does not wrap on any platform.
    app.cache_path = Some("/c/last-scan.json".to_owned());
    app.mode = InputMode::Modal(Modal::Help);
    let screen = render(&app, &Styles::new(ColorMode::Plain), 140, 40);
    assert!(screen.contains("Hint cache: "), "{screen}");
    assert!(screen.contains("last-scan.json"), "{screen}");
}

#[test]
fn a_toast_with_control_characters_is_shown_safely() {
    let mut app = App::new(100, 30);
    app.set_toast(
        &Toast {
            text: "Copied \u{1b}[2J (2 B) to clipboard".to_owned(),
            sticky: false,
        },
        Instant::now(),
    );
    let shown = app.status.expect("status");
    assert!(!shown.contains('\u{1b}'), "{shown:?}");
}

#[test]
fn a_session_refuses_chat_until_given_a_backend_and_then_uses_it() {
    struct Refuses;

    impl ChatBackend for Refuses {
        fn open(&self, _: &DiscoveredModel, _: Option<String>) -> Box<dyn Conversation> {
            Box::new(FailedConversation::new("custom backend"))
        }
    }

    let model = DiscoveredModel::at("http://127.0.0.1:11434", "m").expect("model");
    let session = Session::new(FixedClock(NOW));
    let err = session
        .chat()
        .open(&model, None)
        .start(TurnRequest::Send("hi".into()))
        .unwrap_err();
    assert!(err.contains("not built in"), "{err}");
    let session = session.with_chat(Box::new(Refuses));
    assert_eq!(
        session
            .chat()
            .open(&model, None)
            .start(TurnRequest::Send("hi".into()))
            .unwrap_err(),
        "custom backend"
    );
}
