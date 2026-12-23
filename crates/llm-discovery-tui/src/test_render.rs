//! Renders an [`App`] into text for snapshot tests.
//!
//! [`render`] gives the characters only. [`render_with_styles`] also annotates every run of cells
//! that is not drawn in the default style, as `{style|text}`, so a test can prove that state is
//! not conveyed by colour alone.

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier, Style};

use crate::app::App;
use crate::style::Styles;
use crate::ui;

fn draw(app: &App, styles: &Styles, width: u16, height: u16) -> Buffer {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("test terminal");
    terminal
        .draw(|frame| ui::draw(frame, app, styles))
        .expect("draw");
    // what the loop does after a draw that worked
    app.note_frame_shown(app.now);
    terminal.backend().buffer().clone()
}

/// Every foreground and background colour other than `Reset` that the screen uses.
pub fn colors_used(app: &App, styles: &Styles, width: u16, height: u16) -> Vec<Color> {
    let buf = draw(app, styles, width, height);
    let mut used = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let style = buf[(x, y)].style();
            for color in [style.fg, style.bg].into_iter().flatten() {
                if color != Color::Reset && !used.contains(&color) {
                    used.push(color);
                }
            }
        }
    }
    used
}

/// The screen as text, trailing spaces trimmed.
pub fn render(app: &App, styles: &Styles, width: u16, height: u16) -> String {
    let buf = draw(app, styles, width, height);
    let mut out = Vec::new();
    for y in 0..height {
        let line: String = (0..width)
            .map(|x| buf[(x, y)].symbol().to_owned())
            .collect();
        out.push(line.trim_end().to_owned());
    }
    out.join("\n")
}

fn describe(style: Style) -> String {
    let mut parts = Vec::new();
    if let Some(fg) = style.fg.filter(|c| *c != Color::Reset) {
        parts.push(format!("{fg}"));
    }
    for (flag, name) in [
        (Modifier::BOLD, "bold"),
        (Modifier::REVERSED, "reverse"),
        (Modifier::DIM, "dim"),
        (Modifier::UNDERLINED, "underline"),
    ] {
        if style.add_modifier.contains(flag) {
            parts.push(name.to_owned());
        }
    }
    parts.join("+")
}

/// The screen with style annotations: `{bold+reverse|text}` around styled runs.
pub fn render_with_styles(app: &App, styles: &Styles, width: u16, height: u16) -> String {
    let buf = draw(app, styles, width, height);
    let mut lines = Vec::new();
    for y in 0..height {
        let mut line = String::new();
        let mut run: Option<(String, String)> = None;
        for x in 0..width {
            let cell = &buf[(x, y)];
            let label = describe(cell.style());
            match &mut run {
                Some((l, text)) if *l == label => text.push_str(cell.symbol()),
                _ => {
                    flush(&mut line, run.take());
                    run = Some((label, cell.symbol().to_owned()));
                }
            }
        }
        flush(&mut line, run.take());
        lines.push(line.trim_end().to_owned());
    }
    lines.join("\n")
}

fn flush(line: &mut String, run: Option<(String, String)>) {
    match run {
        Some((label, text)) if label.is_empty() => line.push_str(&text),
        Some((label, text)) => {
            // Annotate the visible text only; trailing blanks stay outside the braces.
            let trimmed = text.trim_end();
            if trimmed.is_empty() {
                line.push_str(&text);
            } else {
                line.push_str(&format!("{{{label}|{trimmed}}}"));
                line.push_str(&text[trimmed.len()..]);
            }
        }
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    use super::*;
    use crate::style::ColorMode;

    fn key(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
    }

    fn plain() -> Styles {
        Styles::new(ColorMode::Plain)
    }

    #[test]
    fn wide_layout_shows_the_left_panel_and_results() {
        let app = App::new(100, 30);
        let text = render(&app, &plain(), 100, 30);
        for needle in [
            "Providers",
            "Targets",
            "Mode",
            "Results",
            "Press s to scan",
            "q quit",
        ] {
            assert!(text.contains(needle), "{needle}\n{text}");
        }
        assert!(text.contains("(local)"), "{text}");
    }

    #[test]
    fn narrow_layout_hides_the_left_panel_until_the_overlay_opens() {
        let mut app = App::new(90, 30);
        let closed = render(&app, &plain(), 90, 30);
        assert!(!closed.contains("Providers"), "{closed}");
        app.on_key(&key('p'));
        let open = render(&app, &plain(), 90, 30);
        assert!(open.contains("Providers"), "{open}");
    }

    #[test]
    fn too_small_shows_only_the_notice() {
        let app = App::new(79, 24);
        let text = render(&app, &plain(), 79, 24);
        assert!(text.contains("terminal too small (need 80x24)"), "{text}");
        assert!(!text.contains("Results"), "{text}");
    }

    #[test]
    fn focus_is_marked_without_colour() {
        let app = App::new(100, 30);
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("[*] Results"), "{text}");
        assert!(!text.contains("[*] Providers"), "{text}");
    }

    #[test]
    fn the_help_modal_lists_the_keys() {
        let mut app = App::new(100, 30);
        app.on_key(&key('?'));
        let text = render(&app, &plain(), 100, 30);
        for needle in ["Help", "Start scan", "Ctrl-C", "Esc to close"] {
            assert!(text.contains(needle), "{needle}\n{text}");
        }
    }

    #[test]
    fn warnings_modal_says_when_there_are_none() {
        let mut app = App::new(100, 30);
        app.on_key(&key('w'));
        assert!(render(&app, &plain(), 100, 30).contains("No warnings."));
    }

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn app_with_many_warnings(count: usize, dropped: u64) -> App {
        let mut app = App::new(100, 30);
        for i in 0..count {
            let json = format!(
                r#"{{"kind":"dns_failed","name":"host-{i:03}.example","reason":"no such host"}}"#
            );
            app.warnings
                .push(serde_json::from_str(&json).expect("warning"));
        }
        app.warnings_dropped = dropped;
        app
    }

    /// PR #18 review M5 follow-up: the library reports a panicked stage task as an `endpoint_error`
    /// warning whose URL is `llm-discovery-internal://<stage>/` when no host is known. It is shown
    /// as plain text, next to ordinary warnings, and survives the JSON round trip that headless
    /// mode uses.
    #[test]
    fn an_internal_error_warning_with_a_non_http_url_renders_and_serializes() {
        let json = r#"{"kind":"endpoint_error","url":"llm-discovery-internal://portsweep","stage":"port_sweep","message":"internal error"}"#;
        let mut app = app_with_many_warnings(1, 0);
        app.warnings
            .push(serde_json::from_str(json).expect("internal warning"));
        app.on_key(&key('w'));
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("warning[endpoint_error]"), "{text}");
        assert!(text.contains("internal error"), "{text}");
        assert!(text.contains("host-000.example"), "{text}");
        let back = serde_json::to_value(app.warnings.last().expect("warning")).expect("json");
        assert_eq!(back["url"], "llm-discovery-internal://portsweep");
        assert_eq!(back["kind"], "endpoint_error");
    }

    /// PR #18 review M9: the warnings past the first screenful, and the "not kept" line, can be
    /// reached.
    #[test]
    fn the_warnings_modal_scrolls_to_the_dropped_line() {
        let mut app = app_with_many_warnings(60, 7);
        app.on_key(&key('w'));
        let top = render(&app, &plain(), 100, 30);
        assert!(top.contains("host-000.example"), "{top}");
        assert!(!top.contains("host-059.example"), "{top}");
        assert!(!top.contains("7 more warnings were not kept"), "{top}");

        app.on_key(&press(KeyCode::End));
        let bottom = render(&app, &plain(), 100, 30);
        assert!(bottom.contains("host-059.example"), "{bottom}");
        assert!(bottom.contains("7 more warnings were not kept"), "{bottom}");
        assert!(!bottom.contains("host-000.example"), "{bottom}");

        app.on_key(&press(KeyCode::Home));
        assert!(render(&app, &plain(), 100, 30).contains("host-000.example"));
    }

    #[test]
    fn page_and_line_keys_move_the_warnings_window() {
        let mut app = app_with_many_warnings(60, 0);
        app.on_key(&key('w'));
        render(&app, &plain(), 100, 30);
        app.on_key(&press(KeyCode::Down));
        let one = render(&app, &plain(), 100, 30);
        assert!(!one.contains("host-000.example"), "{one}");
        assert!(one.contains("host-001.example"), "{one}");
        app.on_key(&press(KeyCode::PageDown));
        let page = render(&app, &plain(), 100, 30);
        assert!(!page.contains("host-005.example"), "{page}");
        assert!(page.contains("host-006.example"), "{page}");
        app.on_key(&press(KeyCode::PageUp));
        app.on_key(&press(KeyCode::Up));
        assert!(render(&app, &plain(), 100, 30).contains("host-000.example"));
    }

    #[test]
    fn the_modal_footer_and_help_mention_scrolling() {
        let mut app = App::new(100, 30);
        app.on_key(&key('?'));
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("PgUp/PgDn Home/End scroll"), "{text}");
        assert!(text.contains("Warnings / help window"), "{text}");
    }

    #[test]
    fn a_short_warnings_list_does_not_scroll() {
        let mut app = app_with_many_warnings(3, 0);
        app.on_key(&key('w'));
        render(&app, &plain(), 100, 30);
        assert_eq!(app.modal_limit.get(), 0);
        app.on_key(&press(KeyCode::End));
        assert!(render(&app, &plain(), 100, 30).contains("host-000.example"));
    }

    #[test]
    fn style_annotations_show_emphasis_even_with_colours_off() {
        let app = App::new(100, 30);
        let plain_text = render_with_styles(&app, &plain(), 100, 30);
        assert!(plain_text.contains("{bold|llm-discovery}"), "{plain_text}");
        assert!(plain_text.contains("{bold|[*] Results}"), "{plain_text}");
        assert!(!plain_text.contains("Cyan"), "{plain_text}");
        let colour = render_with_styles(&app, &Styles::new(ColorMode::Color), 100, 30);
        assert!(colour.contains("{Cyan+bold|[*] Results}"), "{colour}");
    }

    #[test]
    fn server_text_cannot_inject_escapes_or_line_breaks() {
        let mut app = App::new(100, 30);
        app.scan_failed("start", "boom\u{1b}[2J\u{2028}x");
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("error[start]: boom[2Jx"), "{text}");
        assert!(!text.contains('\u{1b}') && !text.contains('\u{2028}'));
    }

    fn configured(args: &[&str], env: &[(&str, &str)], w: u16, h: u16) -> App {
        use crate::cli::Cli;
        use crate::startup::configure;
        use clap::Parser;
        let cli =
            Cli::try_parse_from(std::iter::once("llm-discovery-tui").chain(args.iter().copied()))
                .expect("cli");
        let vars = env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        let mut app = App::new(w, h);
        configure(&mut app, &cli, &vars).expect("configure");
        app
    }

    #[test]
    fn banners_match_the_spec_text() {
        let app = configured(
            &["--insecure", "10.0.0.0/24"],
            &[
                ("LLM_DISCOVERY_TOKEN", "t"),
                ("LLM_DISCOVERY_TOKEN_OLLAMA", "k"),
                ("LLM_DISCOVERY_TOKEN_VLLM", "k"),
            ],
            100,
            30,
        );
        let text = render(&app, &plain(), 100, 30);
        let header = text.lines().next().expect("header");
        assert!(header.contains("[INSECURE TLS]"), "{header}");
        assert!(header.contains("[TOKEN: global+2 providers]"), "{header}");
        let app = configured(&[], &[("LLM_DISCOVERY_TOKEN", "t")], 100, 30);
        let header = render(&app, &plain(), 100, 30);
        assert!(
            header
                .lines()
                .next()
                .is_some_and(|l| l.contains("[TOKEN: global]")),
            "{header}"
        );
        let none = render(
            &configured(&["10.0.0.0/24"], &[], 100, 30),
            &plain(),
            100,
            30,
        );
        assert!(
            !none.contains("[TOKEN") && !none.contains("[INSECURE"),
            "{none}"
        );
    }

    #[test]
    fn banners_are_plain_text_and_stay_visible_without_colour() {
        let app = configured(&["--insecure", "10.0.0.0/24"], &[], 100, 30);
        let annotated = render_with_styles(&app, &plain(), 100, 30);
        assert!(annotated.contains("{bold|[INSECURE TLS]}"), "{annotated}");
    }

    /// Sec M4: only a per-provider token, no explicit targets.
    #[test]
    fn a_provider_token_without_targets_shows_the_scope_and_the_credentials_warning() {
        let app = configured(&["--scan"], &[("LLM_DISCOVERY_TOKEN_OLLAMA", "k")], 100, 30);
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("Press s to scan"), "{text}");
        assert!(
            text.contains("credentials will be offered to servers in this scope"),
            "{text}"
        );
        let with_targets = configured(
            &["10.0.0.0/24"],
            &[("LLM_DISCOVERY_TOKEN_OLLAMA", "k")],
            100,
            30,
        );
        assert!(!render(&with_targets, &plain(), 100, 30).contains("credentials will be offered"));
    }

    #[test]
    fn the_idle_screen_shows_the_scope_for_the_targets() {
        let app = configured(&["192.168.1.0/24"], &[], 100, 30);
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("Press s to scan 254 hosts"), "{text}");
        assert!(text.contains("192.168.1.0/24"), "also in the Targets panel");
    }

    #[test]
    fn target_errors_and_their_suggestions_are_rendered() {
        let mut app = App::new(100, 30);
        app.on_key(&key('e'));
        for c in "10.0.0.0/33".chars() {
            app.on_key(&key(c));
        }
        app.on_key(&KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("invalid targets"), "{text}");
        assert!(text.contains("10.0.0.0/33"), "{text}");
        // The suggestion the library computes is part of the message.
        let message = llm_discovery::Targets::parse("10.0.0.0/33")
            .expect_err("bad")
            .to_string();
        if let Some(at) = message.find("(did you mean") {
            let suggestion = &message[at..];
            assert!(
                text.replace('\n', " ")
                    .contains(suggestion.split(')').next().unwrap_or(""))
                    || text.contains("did you mean"),
                "{text}"
            );
        }
    }

    #[test]
    fn enrich_without_identify_is_shown_inline() {
        let mut app = App::new(100, 30);
        app.on_key(&key('3'));
        app.focus = crate::app::Focus::Mode;
        for _ in 0..3 {
            app.on_key(&key('j'));
        }
        app.on_key(&key(' '));
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("[ ] Identify"), "{text}");
        assert!(text.contains("[x] Enrich"), "{text}");
        let error = app.capability_error().expect("error");
        let first_words = error
            .split_whitespace()
            .take(3)
            .collect::<Vec<_>>()
            .join(" ");
        assert!(text.contains(&first_words), "{first_words}\n{text}");
    }

    #[test]
    fn the_left_panel_lists_providers_with_checkboxes_and_a_cursor_marker() {
        let mut app = App::new(100, 30);
        app.focus = crate::app::Focus::Providers;
        app.on_key(&key('n'));
        app.on_key(&key('j'));
        app.on_key(&key(' '));
        let text = render(&app, &plain(), 100, 30);
        assert!(text.contains("[*] Providers"), "{text}");
        assert!(
            text.contains("  [ ] Ollama") || text.contains("[ ] Ollama"),
            "{text}"
        );
        assert!(
            text.contains("> [x]"),
            "the cursor row is marked with >\n{text}"
        );
        let annotated = render_with_styles(&app, &plain(), 100, 30);
        assert!(annotated.contains("bold+reverse|> [x]"), "{annotated}");
    }

    #[test]
    fn a_long_provider_list_scrolls_to_keep_the_cursor_visible() {
        let mut app = App::new(100, 24);
        app.focus = crate::app::Focus::Providers;
        app.on_key(&KeyEvent::new(KeyCode::End, KeyModifiers::NONE));
        let text = render(&app, &plain(), 100, 24);
        assert!(text.contains(">"), "{text}");
        let last = app.providers.last().expect("providers").name.clone();
        assert!(text.contains(&last), "{last}\n{text}");
    }

    #[test]
    fn the_narrow_overlay_shows_the_same_panels() {
        let mut app = App::new(90, 30);
        app.on_key(&key('p'));
        let text = render(&app, &plain(), 90, 30);
        for needle in [
            "Providers",
            "Targets",
            "Mode",
            "[ ] Hints",
            "Preset: Standard",
        ] {
            assert!(text.contains(needle), "{needle}\n{text}");
        }
    }

    #[test]
    fn editing_shows_the_prompt_and_the_text() {
        let mut app = App::new(100, 30);
        app.on_key(&key('e'));
        for c in "gpu1".chars() {
            app.on_key(&key(c));
        }
        let text = render(&app, &plain(), 100, 30);
        assert!(
            text.contains("Targets (Enter to commit, Esc to cancel): gpu1"),
            "{text}"
        );
    }
}
