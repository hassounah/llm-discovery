//! The results pane matrix (plan 4.3, UX H-1): states, rows, sizes, colour, injection and
//! selection stability. Scans are fed through the same `Envelope` path the forwarder uses.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use llm_discovery::ScanEvent;
use ratatui::style::Color;
use serde_json::{Value, json};

use crate::app::{App, CachedInfo, EndpointView, Focus, InputMode, SelectionKey};
use crate::msg::{AppMsg, Envelope};
use crate::style::{ColorMode, Styles};
use crate::test_render::{colors_used, render, render_with_styles};

const SIZES: [(u16, u16); 4] = [(100, 30), (99, 30), (80, 24), (80, 23)];
const GEN: u64 = 1;

/// The text of the results pane alone, with wrapped lines joined by a space. Works for the wide
/// layout (a left panel before `││`) and the narrow one.
fn pane(screen: &str) -> String {
    let words: Vec<&str> = screen
        .lines()
        .skip(1)
        .filter_map(|l| {
            let part = l.split_once("││").map_or(l, |(_, right)| right);
            let part = part.trim_matches('│').trim();
            (!part.is_empty() && !part.starts_with(['┌', '└'])).then_some(part)
        })
        .collect();
    words
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn plain() -> Styles {
    Styles::new(ColorMode::Plain)
}

pub(crate) fn colour() -> Styles {
    Styles::new(ColorMode::Color)
}

pub(crate) fn code(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

pub(crate) fn endpoint(ip: &str, port: u16, extra: &Value) -> Value {
    let mut base = json!({
        "base_url": format!("http://{ip}:{port}"), "host": {"ip": ip}, "port": port,
        "provider": "ollama", "provider_name": "Ollama", "version": "0.13.1",
        "identification": {"confidence": "confirmed"},
        "auth": "not_required", "tls": {"kind": "none"}, "source": "target"
    });
    for (k, v) in extra.as_object().expect("object") {
        base[k] = v.clone();
    }
    base
}

pub(crate) fn model(ep: &Value, id: &str, card: &Value) -> Value {
    let mut c = json!({"id": id, "load_state": "unknown", "enriched": false});
    for (k, v) in card.as_object().expect("object") {
        c[k] = v.clone();
    }
    json!({"schema_version": 1, "endpoint": ep, "card": c})
}

pub(crate) fn started(caps: &[&str]) -> Value {
    json!({"event": "started", "scan_id": "s1", "targets": ["192.168.1.0/24"], "hosts": 254,
        "ports": [11434], "capabilities": caps, "permits": {"connect": 4, "http": 2}})
}

pub(crate) fn finished(hosts: u64, alive: Option<u64>, cancelled: bool) -> Value {
    let mut v = json!({"event": "finished", "scan_id": "s1", "duration_ms": 5, "hosts": hosts,
        "ports_probed": 11, "ports_open": 3, "endpoints": 0, "endpoints_auth_required": 0,
        "endpoints_tls_failed": 0, "models": 0, "warnings": 0, "cancelled": cancelled,
        "deadline_exceeded": false, "permits": {"connect": 4, "http": 2}});
    if let Some(n) = alive {
        v["hosts_alive"] = json!(n);
    }
    v
}

fn sweep_stats(timed_out: u64) -> Value {
    json!({"event": "stage_complete", "stage": "port_sweep", "stats": {
        "items_in": 11, "items_out": 3, "timed_out": timed_out, "retested": 0, "recovered": 0,
        "requests": 0, "retries": 0, "errors": 0, "emfile": 0, "deadline_hits": 0,
        "budget_exhausted": 0, "suppressed": 0}})
}

pub(crate) fn feed(app: &mut App, events: &[Value]) {
    for e in events {
        let ev: ScanEvent = serde_json::from_value(e.clone()).expect("event");
        let msg = match ev {
            ScanEvent::Progress(p) => AppMsg::Progress(p),
            other => AppMsg::Event(Box::new(other)),
        };
        app.on_msg(Envelope {
            generation: GEN,
            msg,
        });
    }
}

pub(crate) fn fresh(w: u16, h: u16) -> App {
    let mut app = App::new(w, h);
    app.scan_started(GEN);
    app
}

/// Two Ollama models (one enriched), an SGLang server that wants a key, and an open port.
pub(crate) fn found(w: u16, h: u16) -> App {
    let mut app = fresh(w, h);
    let ollama = endpoint("192.168.1.20", 11434, &json!({}));
    let sglang = endpoint(
        "192.168.1.21",
        30000,
        &json!({"provider": "sglang", "provider_name": "SGLang", "version": null,
            "auth": "required"}),
    );
    feed(
        &mut app,
        &[
            started(&["port_sweep", "identify", "enrich"]),
            json!({"event": "provider_identified", "endpoint": ollama}),
            json!({"event": "provider_identified", "endpoint": sglang}),
            json!({"event": "model_found", "model": model(&ollama, "llama3.2:latest", &json!({
                "served_context_length": 4096, "trained_context_length": 131_072,
                "quantization": "Q4_K_M", "parameter_size": "3.2B", "load_state": "loaded",
                "features": ["chat", "tools"], "enriched": true}))}),
            json!({"event": "model_found", "model": model(&ollama, "qwen2.5-coder:32b-instruct-q4_K_M-with-a-very-long-suffix-that-needs-shortening", &json!({}))}),
            sweep_stats(1),
            finished(254, Some(3), false),
        ],
    );
    app
}

fn empty_done(w: u16, h: u16, caps: &[&str], cancelled: bool) -> App {
    let mut app = fresh(w, h);
    feed(
        &mut app,
        &[
            started(caps),
            sweep_stats(4),
            finished(254, Some(3), cancelled),
        ],
    );
    app
}

fn snapshot(name: &str, text: &str) {
    insta::assert_snapshot!(name.to_owned(), text);
}

#[test]
fn state_matrix_at_every_size() {
    for (w, h) in SIZES {
        let mut idle = App::new(w, h);
        idle.scope =
            Some("Press s to scan 192.168.1.0/24 (254 hosts) and loopback 127.0.0.1, ::1".into());
        snapshot(&format!("idle_{w}x{h}"), &render(&idle, &plain(), w, h));

        let mut running = fresh(w, h);
        feed(
            &mut running,
            &[
                started(&["port_sweep", "identify"]),
                json!({"event": "progress", "stage": "port_sweep", "done": 100, "total": 254}),
                json!({"event": "progress", "stage": "identify", "done": 1}),
            ],
        );
        snapshot(
            &format!("running_{w}x{h}"),
            &render(&running, &plain(), w, h),
        );

        snapshot(
            &format!("done_{w}x{h}"),
            &render(&found(w, h), &plain(), w, h),
        );
        snapshot(
            &format!("done_empty_{w}x{h}"),
            &render(
                &empty_done(w, h, &["port_sweep", "identify"], false),
                &plain(),
                w,
                h,
            ),
        );
        snapshot(
            &format!("cancelled_{w}x{h}"),
            &render(
                &empty_done(w, h, &["port_sweep", "identify"], true),
                &plain(),
                w,
                h,
            ),
        );

        let mut failed = fresh(w, h);
        feed(
            &mut failed,
            &[
                json!({"event": "finished", "scan_id": "s1", "duration_ms": 1, "hosts": 0,
                "ports_probed": 0, "ports_open": 0, "endpoints": 0, "endpoints_auth_required": 0,
                "endpoints_tls_failed": 0, "models": 0, "warnings": 0, "cancelled": false,
                "deadline_exceeded": false, "permits": {"connect": 1, "http": 1},
                "error": {"code": "no_hosts", "message": "the targets resolved to no hosts"}}),
            ],
        );
        snapshot(&format!("failed_{w}x{h}"), &render(&failed, &plain(), w, h));
    }
}

#[test]
fn the_empty_state_is_verbatim_and_names_the_stages_that_were_off() {
    let app = empty_done(100, 30, &["port_sweep", "identify"], false);
    let text = render(&app, &plain(), 100, 30);
    let flat = pane(&text);
    for needle in [
        "No LLM servers found. 254 hosts, 3 reachable, 11 ports checked, 4 ports timed out.",
        "Stages off: Hints, HostAlive, Enrich.",
        "Try: add a target, press 3 for All, check the server binds 0.0.0.0 (LM Studio binds 127.0.0.1 unless 'Serve on Local Network' is on; Ollama needs OLLAMA_HOST=0.0.0.0)",
    ] {
        assert!(flat.contains(needle), "{needle}\n{text}");
    }
}

#[test]
fn failed_state_shows_the_error_code_and_message() {
    let mut app = fresh(100, 30);
    feed(
        &mut app,
        &[
            json!({"event": "finished", "scan_id": "s1", "duration_ms": 1, "hosts": 0,
            "ports_probed": 0, "ports_open": 0, "endpoints": 0, "endpoints_auth_required": 0,
            "endpoints_tls_failed": 0, "models": 0, "warnings": 0, "cancelled": false,
            "deadline_exceeded": false, "permits": {"connect": 1, "http": 1},
            "error": {"code": "no_hosts", "message": "the targets resolved to no hosts"}}),
        ],
    );
    let text = render(&app, &plain(), 100, 30);
    assert!(
        text.contains("error[no_hosts]: the targets resolved to no hosts"),
        "{text}"
    );
}

#[test]
fn zero_model_rows_carry_the_four_hint_texts() {
    let mut app = fresh(100, 30);
    let cases = [
        ("10.0.0.1", json!({"auth": "required"})),
        (
            "10.0.0.2",
            json!({"tls": {"kind": "failed", "reason": "bad cert"}}),
        ),
        ("10.0.0.3", json!({"auth": "rejected"})),
        (
            "10.0.0.4",
            json!({"auth": "required", "provider": "lm_studio", "provider_name": "LM Studio",
                "identification": {"confidence": "port_guess"}}),
        ),
    ];
    let mut events = vec![started(&["port_sweep", "identify"])];
    for (ip, extra) in &cases {
        events.push(json!({"event": "provider_identified", "endpoint": endpoint(ip, 1234, extra)}));
    }
    events.push(finished(4, None, false));
    feed(&mut app, &events);
    let text = render(&app, &plain(), 120, 40);
    for needle in [
        "requires API key",
        "set LLM_DISCOVERY_TOKEN_OLLAMA and press s",
        "TLS certificate rejected",
        "use --ca-file PATH (or --insecure)",
        "credentials rejected",
        "probably LM Studio (auth required)",
    ] {
        assert!(pane(&text).contains(needle), "{needle}\n{text}");
    }
    snapshot("zero_model_rows_120x40", &text);
}

#[test]
fn open_ports_are_labelled_when_identify_is_off_and_hidden_when_it_is_on() {
    let open = json!({"event": "port_open", "open": {"host": {"ip": "192.168.1.30"}, "port": 8080, "rtt_ms": 3}});
    let mut off = fresh(100, 30);
    feed(
        &mut off,
        &[
            started(&["port_sweep"]),
            open.clone(),
            finished(254, None, false),
        ],
    );
    let text = render(&off, &plain(), 100, 30);
    assert!(
        pane(&text)
            .contains("192.168.1.30:8080 port open, not identified (Identify is off) (3 ms)"),
        "{text}"
    );
    assert!(!text.contains("No LLM servers found"), "{text}");
    snapshot("open_port_identify_off_100x30", &text);

    let mut on = fresh(100, 30);
    feed(
        &mut on,
        &[
            started(&["port_sweep", "identify"]),
            open,
            finished(254, None, false),
        ],
    );
    assert!(!render(&on, &plain(), 100, 30).contains("not identified"));
}

#[test]
fn cached_rows_state_whether_hints_will_recheck_them() {
    for (hints, name) in [(true, "hints_on"), (false, "hints_off")] {
        let mut app = found(100, 30);
        app.now_unix = 3 * 86_400;
        let key = *app.endpoints.keys().next().expect("endpoint");
        let view = app.endpoints.get_mut(&key).expect("view");
        view.cached = Some(CachedInfo {
            last_seen_unix: 0,
            rechecked: hints,
        });
        let text = render(&app, &plain(), 120, 30);
        let want = if hints {
            "(cached, unconfirmed · last seen 3 days ago · no credentials sent)"
        } else {
            "(cached, unconfirmed · last seen 3 days ago · no credentials sent · not re-checked, press 3 to include Hints)"
        };
        assert!(pane(&text).contains(want), "{text}");
        snapshot(&format!("cached_{name}_120x30"), &text);
    }
    let mut app = found(120, 30);
    let key = *app.endpoints.keys().next().expect("endpoint");
    app.endpoints.get_mut(&key).expect("view").not_found = true;
    let text = render(&app, &plain(), 120, 30);
    assert!(pane(&text).contains("(not found this scan)"), "{text}");
    snapshot("not_found_120x30", &text);
}

#[test]
fn groups_collapse_and_expand_and_show_the_model_count() {
    let mut app = found(100, 30);
    app.focus = Focus::Results;
    let expanded = render(&app, &plain(), 100, 30);
    assert!(
        expanded.contains("[-] Ollama 0.13.1 · http://192.168.1.20:11434 · 2 models"),
        "{expanded}"
    );
    assert!(expanded.contains("llama3.2:latest"));
    snapshot("group_expanded_100x30", &expanded);

    app.on_key(&code(KeyCode::Down));
    assert!(
        matches!(&app.selection, Some(SelectionKey::Endpoint(o)) if o == "http://192.168.1.20:11434")
    );
    app.on_key(&code(KeyCode::Left));
    let collapsed = render(&app, &plain(), 100, 30);
    assert!(collapsed.contains("[+] Ollama"), "{collapsed}");
    assert!(!collapsed.contains("llama3.2:latest"), "{collapsed}");
    snapshot("group_collapsed_100x30", &collapsed);

    app.on_key(&code(KeyCode::Right));
    assert!(render(&app, &plain(), 100, 30).contains("llama3.2:latest"));
    app.on_key(&code(KeyCode::Enter));
    assert!(!render(&app, &plain(), 100, 30).contains("llama3.2:latest"));
    app.on_key(&code(KeyCode::Enter));
    assert!(render(&app, &plain(), 100, 30).contains("llama3.2:latest"));
}

#[test]
fn collapsing_from_a_card_moves_the_selection_to_the_header() {
    let mut app = found(100, 30);
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::Down));
    app.on_key(&code(KeyCode::Down));
    assert!(matches!(app.selection, Some(SelectionKey::Model(..))));
    // Enter on a card does not fold: it opens the chat, and Ctrl-D on the empty input closes it again.
    app.on_key(&code(KeyCode::Enter));
    assert!(matches!(app.mode, InputMode::Chat));
    app.on_key(&KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL));
    assert!(matches!(app.mode, InputMode::Normal));
    assert!(matches!(app.selection, Some(SelectionKey::Model(..))));
    app.on_key(&code(KeyCode::Left));
    assert!(
        matches!(&app.selection, Some(SelectionKey::Endpoint(o)) if o == "http://192.168.1.20:11434")
    );
}

#[test]
fn cards_are_two_lines_with_the_id_middle_ellipsized() {
    let app = found(80, 24);
    let text = render(&app, &plain(), 80, 24);
    assert!(text.contains("qwen2.5-coder:32b-instruct-"), "{text}");
    assert!(text.contains("shortening") && text.contains('…'), "{text}");
    assert!(
        text.contains("ctx 4096/131072 · Q4_K_M · 3.2B · loaded · chat,tools"),
        "{text}"
    );
    assert!(text.contains("no details"), "{text}");
}

#[test]
fn long_urls_wrap_and_are_never_truncated() {
    let host = "a-rather-long-hostname-for-a-gpu-box.some-department.example-corporation.internal";
    let url = format!("http://{host}:11434");
    let mut app = fresh(80, 24);
    let ep = endpoint("192.168.1.40", 11434, &json!({"base_url": url}));
    feed(
        &mut app,
        &[
            started(&["port_sweep", "identify"]),
            json!({"event": "provider_identified", "endpoint": ep}),
            finished(1, None, false),
        ],
    );
    let text = render(&app, &plain(), 80, 24);
    // Strip the left panel and borders, then join the wrapped pieces.
    let joined: String = text
        .lines()
        .map(|l| l.trim_matches('│').trim())
        .collect::<Vec<_>>()
        .join("");
    assert!(joined.contains(host), "{text}");
    for line in text.lines() {
        assert!(line.chars().count() <= 80, "{line}");
    }
}

#[test]
fn the_selection_marker_and_focus_marker_survive_no_color() {
    let mut app = found(100, 30);
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::Down));
    let styled = render_with_styles(&app, &plain(), 100, 30);
    assert!(styled.contains("{bold+reverse|> [-] Ollama"), "{styled}");
    assert!(styled.contains("{bold|[*] Results}"), "{styled}");
    assert!(!styled.contains("Cyan") && !styled.contains("Red") && !styled.contains("Yellow"));
    let coloured = render_with_styles(&app, &colour(), 100, 30);
    assert!(coloured.contains("> [-] Ollama"), "{coloured}");
    snapshot("selection_no_color_100x30", &styled);
}

#[test]
fn no_color_uses_no_colours_and_normal_renders_stay_in_ansi_16() {
    let ansi16 = [
        Color::Black,
        Color::Red,
        Color::Green,
        Color::Yellow,
        Color::Blue,
        Color::Magenta,
        Color::Cyan,
        Color::Gray,
        Color::DarkGray,
        Color::LightRed,
        Color::LightGreen,
        Color::LightYellow,
        Color::LightBlue,
        Color::LightMagenta,
        Color::LightCyan,
        Color::White,
    ];
    let mut failed = fresh(100, 30);
    failed.scan_failed("start", "boom");
    let apps = [
        found(100, 30),
        empty_done(100, 30, &["port_sweep"], false),
        failed,
        App::new(100, 30),
    ];
    for app in &apps {
        for (w, h) in SIZES {
            let used = colors_used(app, &plain(), w, h);
            assert!(used.is_empty(), "NO_COLOR drew {used:?}");
            for c in colors_used(app, &colour(), w, h) {
                assert!(ansi16.contains(&c), "{c:?} is not ANSI-16");
            }
        }
    }
    // Each state really does use colour when it is allowed.
    assert!(!colors_used(&found(100, 30), &colour(), 100, 30).is_empty());
}

#[test]
fn server_text_is_stripped_in_every_non_id_field() {
    let evil = "\u{1b}[31mX\u{202e}Y\u{2028}Z\u{9b}W";
    let ep = endpoint(
        "192.168.1.50",
        11434,
        &json!({"provider_name": format!("Evil{evil}"), "version": format!("1{evil}")}),
    );
    let mut app = fresh(120, 40);
    feed(
        &mut app,
        &[
            started(&["port_sweep", "identify", "enrich"]),
            json!({"event": "provider_identified", "endpoint": ep}),
            json!({"event": "model_found", "model": model(&ep, "m1", &json!({
                "quantization": format!("Q4{evil}"), "family": format!("fam{evil}"),
                "features": [format!("feat{evil}")]}))}),
            finished(1, None, false),
        ],
    );
    let text = render(&app, &plain(), 120, 40);
    assert!(text.contains("Evil"), "{text}");
    for bad in ['\u{1b}', '\u{202e}', '\u{2028}', '\u{9b}'] {
        assert!(!text.contains(bad), "{bad:?} reached the screen:\n{text}");
    }
}

#[test]
fn selection_follows_its_item_when_streaming_re_sorts_the_list() {
    let mut app = fresh(100, 30);
    let b = endpoint("192.168.1.80", 11434, &json!({}));
    feed(
        &mut app,
        &[
            started(&["port_sweep", "identify"]),
            json!({"event": "provider_identified", "endpoint": b}),
            json!({"event": "model_found", "model": model(&b, "target-model", &json!({}))}),
        ],
    );
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::Down));
    app.on_key(&code(KeyCode::Down));
    let want = SelectionKey::Model("http://192.168.1.80:11434".into(), "target-model".into());
    assert_eq!(app.selection.as_ref(), Some(&want));

    // Two endpoints with lower addresses arrive and sort ahead of it.
    for ip in ["192.168.1.10", "192.168.1.11"] {
        let a = endpoint(ip, 11434, &json!({}));
        feed(
            &mut app,
            &[
                json!({"event": "provider_identified", "endpoint": a}),
                json!({"event": "model_found", "model": model(&a, "other", &json!({}))}),
            ],
        );
    }
    assert_eq!(app.selection.as_ref(), Some(&want));
    let text = render(&app, &plain(), 100, 30);
    let marked: Vec<&str> = text.lines().filter(|l| l.contains("> ")).collect();
    assert_eq!(marked.len(), 1, "{text}");
    assert!(marked[0].contains("target-model"), "{text}");
}

#[test]
fn the_selection_is_scrolled_into_view() {
    let mut app = fresh(80, 24);
    let mut events = vec![started(&["port_sweep", "identify"])];
    let ep = endpoint("192.168.1.90", 11434, &json!({}));
    events.push(json!({"event": "provider_identified", "endpoint": ep}));
    for i in 0..30 {
        events.push(json!({"event": "model_found", "model": model(&ep, &format!("model-{i:02}"), &json!({}))}));
    }
    feed(&mut app, &events);
    app.focus = Focus::Results;
    app.on_key(&code(KeyCode::End));
    let text = render(&app, &plain(), 80, 24);
    assert!(text.contains("> ") && text.contains("model-29"), "{text}");
    app.on_key(&code(KeyCode::Home));
    let text = render(&app, &plain(), 80, 24);
    assert!(text.contains("[-] Ollama"), "{text}");
    for _ in 0..3 {
        app.on_key(&code(KeyCode::PageDown));
    }
    assert!(render(&app, &plain(), 80, 24).contains("> "));
}

#[test]
fn the_filter_keeps_matching_groups_and_models() {
    let mut app = found(100, 30);
    app.filter = Some("LLAMA3".into());
    // The left panel also lists provider names, so look at the results pane alone.
    let text = pane(&render(&app, &plain(), 100, 30));
    assert!(text.contains("llama3.2:latest"), "{text}");
    assert!(!text.contains("qwen2.5"), "{text}");
    assert!(!text.contains("SGLang"), "{text}");
    app.filter = Some("sglang".into());
    let text = pane(&render(&app, &plain(), 100, 30));
    assert!(text.contains("SGLang"), "{text}");
    assert!(!text.contains("llama3.2"), "{text}");
    // The header matching keeps every model of its endpoint.
    app.filter = Some("ollama".into());
    let text = pane(&render(&app, &plain(), 100, 30));
    assert!(
        text.contains("llama3.2:latest") && text.contains("qwen2.5"),
        "{text}"
    );
}

#[test]
fn modals_and_the_narrow_overlay_snapshot() {
    let mut app = found(100, 30);
    app.cache_path = Some("/home/u/.cache/llm-discovery/hints.json".into());
    app.on_key(&KeyEvent::new(KeyCode::Char('?'), KeyModifiers::NONE));
    let help = render(&app, &plain(), 100, 30);
    assert!(
        help.contains("Hint cache: /home/u/.cache/llm-discovery/hints.json"),
        "{help}"
    );
    assert!(help.contains("Scope: private, loopback"), "{help}");
    snapshot("help_modal_100x30", &help);
    snapshot("help_modal_80x24", &render(&app, &plain(), 80, 24));

    let mut warned = found(100, 30);
    feed(
        &mut warned,
        &[json!({"event": "warning", "kind": "icmp_unavailable", "reason": "no raw socket"})],
    );
    warned.on_key(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE));
    snapshot("warnings_modal_100x30", &render(&warned, &plain(), 100, 30));

    let mut narrow = found(90, 30);
    narrow.on_key(&KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE));
    snapshot("narrow_overlay_90x30", &render(&narrow, &plain(), 90, 30));
}

#[test]
fn colour_snapshots_for_each_state() {
    let mut failed = fresh(100, 30);
    failed.scan_failed("start", "boom");
    let states = [
        ("idle", App::new(100, 30)),
        ("done", found(100, 30)),
        (
            "done_empty",
            empty_done(100, 30, &["port_sweep", "identify"], false),
        ),
        ("failed", failed),
    ];
    for (name, app) in &states {
        snapshot(
            &format!("colour_{name}_100x30"),
            &render_with_styles(app, &colour(), 100, 30),
        );
    }
}

#[test]
fn a_new_scan_clears_the_results_but_keeps_cached_endpoints() {
    let mut app = found(100, 30);
    let key = *app.endpoints.keys().next().expect("endpoint");
    app.endpoints.get_mut(&key).expect("view").cached = Some(CachedInfo {
        last_seen_unix: 0,
        rechecked: true,
    });
    app.selection = Some(SelectionKey::Endpoint("x".into()));
    app.scan_started(2);
    assert_eq!(app.endpoints.len(), 1);
    assert!(app.endpoints.values().all(|v| v.cached.is_some()));
    assert!(app.selection.is_none() && app.open_ports.is_empty());
    let _ = EndpointView::new;
}
