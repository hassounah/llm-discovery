//! The `/dirs` modal (0009, TRD 3.8): the allowed folders, the staged edits and the lines that guide the apply.
//!
//! This module draws; it holds no state. The app builds a [`DirsView`] from the modal's state each frame and
//! `ui/modals.rs` puts the returned lines in the modal's window (title, scroll and the "approval waiting"
//! title over a prompt come from there). Every text comes from `chat::copy`.

use ratatui::style::Style;
use ratatui::text::{Line, Span};

use crate::chat::ask::{AncestorGrant, DirChange, DirRow, DirStatus, GrantAction};
use crate::chat::copy;
use crate::style::Styles;
use crate::view::render_safe;

/// Below this many columns a row drops its lifetime, keeping the mode, the tags and the staged edit.
const NARROW: usize = 50;
/// The marker of the selected row, and the same width of blank for the others.
const MARK: &str = "> ";
const NO_MARK: &str = "  ";
/// The indent of a row's continuation lines.
const INDENT: &str = "    ";

/// What the modal shows. Every field is cheap to build from the modal's state.
#[derive(Debug, Clone, Copy)]
pub struct DirsView<'a> {
    /// One row per canonical folder.
    pub rows: &'a [DirRow],
    /// The rows are the cached ones; the load has not come back yet.
    pub loading: bool,
    /// The staged edit of each row, by index; a shorter slice means no edit for the rest.
    pub staged: &'a [Option<DirChange>],
    /// The selected row.
    pub selected: usize,
    /// Why the saved folders cannot change this run, when the store is read-only.
    pub read_only: Option<&'a str>,
    /// Why the working folder cannot be allowed whole, in `WideRefusal::describe` words.
    pub cwd_refusal: Option<&'a str>,
    /// Why file tools are off for the open chat, when they are.
    pub tools_off: Option<&'a str>,
    /// The grants the staged edits would also remove, after the first `s` found some.
    pub also_removed: &'a [AncestorGrant],
    /// Esc was pressed with edits staged: the discard question is open.
    pub confirm_discard: bool,
    /// A job is applying the edits.
    pub applying: bool,
    /// The note after the last apply.
    pub note: Option<&'a str>,
}

/// The lines of the modal, and where the selected row starts so the window can keep it in view.
#[derive(Debug, Clone)]
pub struct Rendered {
    /// Every line, wrapped to the width.
    pub lines: Vec<Line<'static>>,
    /// The first line of the selected row, when there is one.
    pub selected_at: Option<usize>,
    /// The key footer, pinned to the window's border so it never scrolls away with a long list. `None` when
    /// the list is empty, where `d`, `m` and `s` do nothing (G3, UX M4).
    pub footer: Option<&'static str>,
}

/// The columns `text` takes on screen: a fullwidth or CJK character takes two, a combining mark none. Every row
/// here is measured and cut by this, never by characters, so the mode, the tags and a staged edit cannot be
/// pushed past the edge by a wide path (G3, security L3; the same class ID23 fixed for the prompt).
fn cols(text: &str) -> usize {
    Span::raw(text).width()
}

/// `word` cut into pieces of at most `width` columns, each holding whole grapheme clusters. A cluster wider than
/// the row still gets a row of its own.
fn split_cols(word: &str, width: usize) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut piece = String::new();
    for grapheme in Span::raw(word).styled_graphemes(Style::default()) {
        let before = piece.len();
        piece.push_str(grapheme.symbol);
        if cols(&piece) > width && before > 0 {
            let cluster = piece.split_off(before);
            pieces.push(std::mem::replace(&mut piece, cluster));
        }
    }
    pieces.push(piece);
    pieces
}

/// `text` wrapped to rows of at most `width` columns, at spaces where possible; a word wider than a row is
/// continued on the next rows.
fn wrap_cols(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows: Vec<String> = Vec::new();
    let mut current = String::new();
    for word in text.split(' ') {
        if !current.is_empty() && cols(&current) + 1 + cols(word) <= width {
            current.push(' ');
            current.push_str(word);
            continue;
        }
        if !current.is_empty() {
            rows.push(std::mem::take(&mut current));
        }
        if cols(word) > width {
            let mut pieces = split_cols(word, width);
            current = pieces.pop().unwrap_or_default();
            rows.extend(pieces);
        } else {
            current = word.to_owned();
        }
    }
    if !current.is_empty() || rows.is_empty() {
        rows.push(current);
    }
    rows
}

fn wrapped(text: &str, width: usize, style: Style) -> Vec<Line<'static>> {
    wrap_cols(text, width)
        .into_iter()
        .map(|row| Line::styled(row, style))
        .collect()
}

/// The text after a row's path: the mode, the lifetime unless the window is narrow, the status tags (or
/// "checking…") and the staged edit.
fn detail(row: &DirRow, staged: Option<DirChange>, loading: bool, narrow: bool) -> String {
    let mut parts = vec![copy::mode(row.mode).to_owned()];
    if !narrow {
        parts.push(copy::lifetime(row.lifetime).to_owned());
    }
    if loading {
        parts.push(copy::DIRS_CHECKING.to_owned());
    } else {
        parts.extend(
            row.status
                .iter()
                .map(|s: &DirStatus| format!("[{}]", copy::status_tag(*s))),
        );
    }
    let mut text = parts.join(" · ");
    if let Some(change) = staged {
        text.push(' ');
        text.push_str(match change {
            DirChange::Remove => copy::STAGED_REMOVE,
            DirChange::SetMode(GrantAction::Read) => copy::STAGED_READ_ONLY,
            DirChange::SetMode(GrantAction::Write) => copy::STAGED_WRITE,
        });
    }
    text
}

/// One row: on one line when it fits, otherwise the path wrapped and the detail on its own line.
fn row_lines(
    row: &DirRow,
    staged: Option<DirChange>,
    selected: bool,
    loading: bool,
    width: usize,
    styles: &Styles,
) -> Vec<Line<'static>> {
    let mark = if selected { MARK } else { NO_MARK };
    let text = detail(row, staged, loading, width < NARROW);
    let path = row.path.as_str();
    let one = format!("{mark}{path}  {text}");
    let rows: Vec<String> = if cols(&one) <= width {
        vec![one]
    } else {
        // the detail goes on its own line, so a long path never hides the mode, the tags or the staged edit
        let room = width.saturating_sub(cols(mark)).max(1);
        let mut out: Vec<String> = wrap_cols(path, room)
            .into_iter()
            .enumerate()
            .map(|(i, part)| format!("{}{part}", if i == 0 { mark } else { NO_MARK }))
            .collect();
        let inner = width.saturating_sub(cols(INDENT)).max(1);
        out.extend(
            wrap_cols(&text, inner)
                .into_iter()
                .map(|part| format!("{INDENT}{part}")),
        );
        out
    };
    let style = if selected {
        styles.selected()
    } else {
        Style::default()
    };
    rows.into_iter().map(|r| Line::styled(r, style)).collect()
}

/// The lines of the `/dirs` modal at `width` columns.
#[must_use]
pub fn lines(view: &DirsView<'_>, styles: &Styles, width: usize) -> Rendered {
    let width = width.max(1);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut selected_at = None;

    if let Some(reason) = view.tools_off {
        let text = format!("{}: {}", copy::DIRS_TOOLS_OFF, render_safe(reason));
        out.extend(wrapped(&text, width, styles.warn()));
    }
    if let Some(reason) = view.read_only {
        out.extend(wrapped(
            &copy::read_only_header(&render_safe(reason)),
            width,
            styles.warn(),
        ));
    }
    if !out.is_empty() {
        out.push(Line::raw(""));
    }

    if view.rows.is_empty() {
        out.extend(wrapped(copy::DIRS_NO_FOLDERS, width, Style::default()));
        if let Some(why) = view.cwd_refusal {
            out.extend(wrapped(
                &copy::cwd_refusal_line(&render_safe(why)),
                width,
                styles.dim(),
            ));
        }
    }
    for (i, row) in view.rows.iter().enumerate() {
        let selected = i == view.selected;
        if selected {
            selected_at = Some(out.len());
        }
        let staged = view.staged.get(i).copied().flatten();
        out.extend(row_lines(
            row,
            staged,
            selected,
            view.loading,
            width,
            styles,
        ));
    }

    // What each tag on screen means, once each, below the rows (G3, UX M3).
    if !view.loading {
        let mut seen: Vec<DirStatus> = Vec::new();
        for status in view.rows.iter().flat_map(|r| r.status.iter().copied()) {
            if !seen.contains(&status) {
                seen.push(status);
            }
        }
        let writes = view.rows.iter().any(|r| r.mode == GrantAction::Write);
        if !seen.is_empty() || writes {
            out.push(Line::raw(""));
        }
        for status in seen {
            let legend = format!(
                "[{}] {}",
                copy::status_tag(status),
                copy::tag_meaning(status)
            );
            out.extend(wrapped(&legend, width, styles.dim()));
        }
        // What read+write lets the model do, once, when a row has it (D437).
        if writes {
            out.extend(wrapped(copy::MODE_WRITE_MEANS, width, styles.dim()));
        }
    }

    let mut guidance: Vec<Line<'static>> = Vec::new();
    if view.confirm_discard {
        guidance.extend(wrapped(copy::DIRS_DISCARD, width, styles.warn()));
    }
    if !view.also_removed.is_empty() {
        for grant in view.also_removed {
            guidance.extend(wrapped(&copy::also_removed(grant), width, styles.warn()));
        }
        // the consequences are shown where they are about to happen, not on every screen of the list
        guidance.extend(wrapped(
            copy::DIRS_PREVIEW_CONSEQUENCES,
            width,
            Style::default(),
        ));
        guidance.extend(wrapped(copy::PREVIEW_AGAIN, width, Style::default()));
    }
    if view.applying {
        guidance.extend(wrapped(copy::APPLYING_NOTE, width, styles.dim()));
    }
    if let Some(note) = view.note {
        guidance.extend(wrapped(&render_safe(note), width, Style::default()));
    }
    if !guidance.is_empty() {
        out.push(Line::raw(""));
        out.extend(guidance);
    }
    Rendered {
        lines: out,
        selected_at,
        footer: (!view.rows.is_empty()).then_some(copy::DIRS_KEYS_FOOTER),
    }
}

#[cfg(test)]
mod tests {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::widgets::{Block, Paragraph};

    use super::*;
    use crate::chat::ask::DirLifetime;
    use crate::chat::task::SafeText;
    use crate::style::{ColorMode, Styles};

    fn plain() -> Styles {
        Styles::new(ColorMode::Plain)
    }

    fn row(path: &str, mode: GrantAction, lifetime: DirLifetime, status: &[DirStatus]) -> DirRow {
        DirRow {
            raw: std::path::PathBuf::from(path),
            path: SafeText::path(path),
            mode,
            lifetime,
            status: status.to_vec(),
        }
    }

    fn rows() -> Vec<DirRow> {
        vec![
            row("/home/u/src/app", GrantAction::Write, DirLifetime::Run, &[]),
            row(
                "/home/u/docs",
                GrantAction::Read,
                DirLifetime::Saved,
                &[DirStatus::ActiveAtNextStart],
            ),
            row(
                "/mnt/old",
                GrantAction::Read,
                DirLifetime::Saved,
                &[DirStatus::Missing, DirStatus::Changed],
            ),
            row(
                "/home/u/notes",
                GrantAction::Write,
                DirLifetime::Session,
                &[],
            ),
        ]
    }

    fn base<'a>(rows: &'a [DirRow], staged: &'a [Option<DirChange>]) -> DirsView<'a> {
        DirsView {
            rows,
            loading: false,
            staged,
            selected: 0,
            read_only: None,
            cwd_refusal: None,
            tools_off: None,
            also_removed: &[],
            confirm_discard: false,
            applying: false,
            note: None,
        }
    }

    /// The modal as the screen shows it: a bordered window of `w` x `h`, the rows cut at the window.
    fn screen(view: &DirsView<'_>, w: u16, h: u16) -> String {
        let width = usize::from(w.saturating_sub(2));
        let rendered = lines(view, &plain(), width);
        let lines = rendered.lines;
        let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("terminal");
        terminal
            .draw(|frame| {
                let mut block = Block::bordered().title(copy::DIRS_TITLE);
                if let Some(footer) = rendered.footer {
                    block = block.title_bottom(footer);
                }
                frame.render_widget(Paragraph::new(lines).block(block), frame.area());
            })
            .expect("draw");
        let buffer = terminal.backend().buffer().clone();
        (0..h)
            .map(|y| {
                (0..w)
                    .map(|x| buffer[(x, y)].symbol().to_owned())
                    .collect::<String>()
                    .trim_end()
                    .to_owned()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn texts(view: &DirsView<'_>, width: usize) -> Vec<String> {
        lines(view, &plain(), width)
            .lines
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    mod rows {
        use super::*;

        /// S11 (render half): the list with its modes, lifetimes and tags, staged edits marked.
        #[test]
        fn s11_the_list_with_staged_edits_80x24() {
            let rows = rows();
            let staged = [
                None,
                Some(DirChange::SetMode(GrantAction::Write)),
                Some(DirChange::Remove),
                Some(DirChange::SetMode(GrantAction::Read)),
            ];
            let mut view = base(&rows, &staged);
            view.selected = 1;
            insta::assert_snapshot!("s11_list_staged_80x24".to_owned(), screen(&view, 80, 24));
        }

        /// S11: the empty state, with the refusal sentence for a working folder that can never be allowed whole.
        #[test]
        fn s11_the_empty_state_names_the_working_folder_refusal() {
            let mut view = base(&[], &[]);
            view.cwd_refusal = Some("it is in the temporary folder");
            insta::assert_snapshot!("s11_empty_refusal_80x24".to_owned(), screen(&view, 80, 24));
            view.cwd_refusal = None;
            let plain = texts(&view, 78);
            assert_eq!(plain.join(" "), copy::DIRS_NO_FOLDERS);
            assert!(!plain.iter().any(|l| l.contains("working folder")));
            // with no folders the keys do nothing, so no key footer is offered (G3, UX M4)
            assert_eq!(lines(&view, &super::plain(), 78).footer, None);
        }

        /// S11: cached rows say "checking…" until the load comes back.
        #[test]
        fn s11_cached_rows_are_marked_checking() {
            let rows = rows();
            let mut view = base(&rows, &[]);
            view.loading = true;
            let text = texts(&view, 78).join("\n");
            assert_eq!(
                text.matches(copy::DIRS_CHECKING).count(),
                rows.len(),
                "{text}"
            );
            assert!(
                !text.contains("[missing]"),
                "tags wait for the load: {text}"
            );
            view.loading = false;
            assert!(!texts(&view, 78).join("\n").contains(copy::DIRS_CHECKING));
        }

        /// S11: a read-only store says so above the rows.
        #[test]
        fn s11_a_read_only_store_has_a_header() {
            let rows = rows();
            let mut view = base(&rows, &[]);
            view.read_only = Some("the file is locked by another process");
            view.tools_off = Some("this model does not report tool support");
            insta::assert_snapshot!("s11_read_only_80x24".to_owned(), screen(&view, 80, 24));
        }

        /// S11: the first `s` found a wider grant: it is named, with "s again".
        #[test]
        fn s11_the_preview_names_each_grant_and_asks_for_s_again() {
            let rows = rows();
            let staged = [None, None, Some(DirChange::Remove), None];
            let grants = [AncestorGrant {
                folder: SafeText::path("/home/u/src"),
                covers: SafeText::path("/home/u/src/app"),
                lifetime: DirLifetime::Session,
                action: GrantAction::Write,
            }];
            let mut view = base(&rows, &staged);
            view.also_removed = &grants;
            let text = texts(&view, 78);
            assert!(
                text.iter().any(|l| l.contains(
                    &copy::also_removed(&grants[0])[..40.min(copy::also_removed(&grants[0]).len())]
                )),
                "{text:?}"
            );
            assert!(text.iter().any(|l| l == copy::PREVIEW_AGAIN), "{text:?}");
            insta::assert_snapshot!("s11_preview_again_80x24".to_owned(), screen(&view, 80, 24));
            view.also_removed = &[];
            assert!(
                !texts(&view, 78).iter().any(|l| l == copy::PREVIEW_AGAIN),
                "an empty preview draws no second-s line"
            );
        }

        /// S11: the discard question, the applying note and the result note.
        #[test]
        fn s11_the_guidance_lines() {
            let rows = rows();
            let staged = [Some(DirChange::Remove)];
            let mut view = base(&rows, &staged);
            view.confirm_discard = true;
            assert!(texts(&view, 78).iter().any(|l| l == copy::DIRS_DISCARD));
            view.confirm_discard = false;
            view.applying = true;
            assert!(
                texts(&view, 78)
                    .iter()
                    .any(|l| l.starts_with("applying folder changes"))
            );
            view.applying = false;
            view.note = Some("removed /mnt/old");
            assert!(texts(&view, 78).iter().any(|l| l == "removed /mnt/old"));
        }

        /// S12: a narrow window drops the lifetime and wraps a long path; nothing is lost or cut off.
        #[test]
        fn s12_a_narrow_window_drops_the_lifetime_and_wraps_the_path() {
            let long = format!("/home/u/{}", "deeply/nested/".repeat(6));
            let rows = vec![
                row("/a", GrantAction::Write, DirLifetime::Run, &[]),
                row(
                    &long,
                    GrantAction::Read,
                    DirLifetime::Saved,
                    &[DirStatus::Missing],
                ),
            ];
            let staged = [None, Some(DirChange::Remove)];
            let view = base(&rows, &staged);
            let wide = texts(&view, 70);
            assert!(wide[0].contains("this run (--allow-dir)"), "{wide:?}");
            let narrow = texts(&view, 40);
            assert!(
                narrow.iter().all(|l| cols(l) <= 40),
                "a row is wider than the window: {narrow:?}"
            );
            assert!(
                !narrow.iter().any(|l| l.contains("this run")),
                "the lifetime stays: {narrow:?}"
            );
            let joined: String = narrow
                .iter()
                .filter(|l| l.starts_with("  ") && !l.starts_with("    "))
                .map(|l| l.trim().trim_start_matches("> "))
                .collect();
            assert!(joined.contains("deeply/nested/"), "{narrow:?}");
            assert!(narrow.iter().any(|l| l.contains(copy::STAGED_REMOVE)));
            insta::assert_snapshot!("s12_narrow_40x16".to_owned(), screen(&view, 40, 16));
        }

        /// G3 (security L3): a path of wide characters is measured in columns. A row that "fits" by character
        /// count but not by columns puts the detail on its own line, so the mode, the tags and the staged edit
        /// are always on screen, and no row is wider than the window.
        #[test]
        fn g3_a_wide_character_path_keeps_its_detail_on_screen() {
            let wide = format!("/home/u/{}", "漢字".repeat(10));
            let rows = vec![
                row(
                    &wide,
                    GrantAction::Write,
                    DirLifetime::Saved,
                    &[DirStatus::Missing],
                ),
                row("/home/u/ascii", GrantAction::Read, DirLifetime::Run, &[]),
            ];
            let staged = [Some(DirChange::Remove), None];
            let view = base(&rows, &staged);
            // the whole row is 76 characters, so a count of characters says it fits in 78; it is 96 columns
            assert!(
                format!(
                    "> {}  {}",
                    rows[0].path.as_str(),
                    detail(&rows[0], staged[0], false, false)
                )
                .chars()
                .count()
                    <= 78
            );
            let drawn = texts(&view, 78);
            assert!(
                drawn.iter().all(|l| Span::raw(l.as_str()).width() <= 78),
                "a row is wider than the window: {drawn:?}"
            );
            let joined = drawn.join("\n");
            for needle in [
                copy::mode(GrantAction::Write),
                "[missing]",
                copy::STAGED_REMOVE,
            ] {
                assert!(joined.contains(needle), "{needle} is cut: {joined}");
            }
            // the same path in a narrow window wraps by columns too
            let narrow = texts(&view, 30);
            assert!(
                narrow.iter().all(|l| Span::raw(l.as_str()).width() <= 30),
                "a row is wider than the window: {narrow:?}"
            );
            assert!(
                narrow.join("\n").contains(copy::STAGED_REMOVE),
                "{narrow:?}"
            );
            insta::assert_snapshot!("g3_wide_path_80x24".to_owned(), screen(&view, 80, 24));
        }

        /// G3 (UX M3): each tag on screen is explained once, and no tag means nothing is explained; the
        /// consequences of an apply show only in the preview.
        #[test]
        fn g3_the_tags_are_explained_and_the_consequences_wait_for_the_preview() {
            let rows = rows();
            let view = base(&rows, &[]);
            let text = texts(&view, 78).join("\n");
            for status in [
                DirStatus::Missing,
                DirStatus::Changed,
                DirStatus::ActiveAtNextStart,
            ] {
                // a long meaning wraps, so its row is found by its start: the tag and the meaning's first words
                let words: Vec<&str> = copy::tag_meaning(status).split(' ').take(3).collect();
                let start = format!("[{}] {}", copy::status_tag(status), words.join(" "));
                let found = text.lines().filter(|l| l.starts_with(&start)).count();
                assert_eq!(found, 1, "{start}: {text}");
            }
            assert!(
                !text.contains(copy::DIRS_PREVIEW_CONSEQUENCES),
                "not before the preview: {text}"
            );
            assert_eq!(
                lines(&view, &plain(), 78).footer,
                Some(copy::DIRS_KEYS_FOOTER)
            );
            let plain_rows = vec![row("/a", GrantAction::Write, DirLifetime::Run, &[])];
            let untagged = texts(&base(&plain_rows, &[]), 78).join("\n");
            assert!(!untagged.contains("] the folder"), "{untagged}");
            let grants = [AncestorGrant {
                folder: SafeText::path("/home/u/src"),
                covers: SafeText::path("/home/u/src/app"),
                lifetime: DirLifetime::Session,
                action: GrantAction::Write,
            }];
            let mut previewing = base(&rows, &[]);
            previewing.also_removed = &grants;
            assert!(
                texts(&previewing, 200)
                    .iter()
                    .any(|l| l == copy::DIRS_PREVIEW_CONSEQUENCES)
            );
        }

        /// S12: the selected row is marked, and its first line is reported for the scroll.
        #[test]
        fn s12_the_selected_row_is_marked_and_located() {
            let rows = rows();
            let mut view = base(&rows, &[]);
            view.selected = 2;
            view.read_only = Some("locked");
            let rendered = lines(&view, &plain(), 78);
            let at = rendered.selected_at.expect("a selected row");
            let line = rendered.lines[at].to_string();
            assert!(line.starts_with("> /mnt/old"), "{line}");
            assert_eq!(
                rendered
                    .lines
                    .iter()
                    .filter(|l| l.to_string().starts_with("> "))
                    .count(),
                1
            );
            view.selected = 9;
            assert_eq!(lines(&view, &plain(), 78).selected_at, None);
        }

        /// A reason from outside is drawn safe: no control character reaches the screen.
        #[test]
        fn s12_hidden_characters_in_a_reason_are_not_drawn() {
            let mut view = base(&[], &[]);
            view.read_only = Some("bad\u{1b}[2J\nreason");
            let text = texts(&view, 78).join("\n");
            assert!(!text.contains('\u{1b}'), "{text:?}");
        }
    }
}
