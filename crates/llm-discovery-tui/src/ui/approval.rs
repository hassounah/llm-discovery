//! The approval prompt and its details viewer (0009, TRD 5.1).
//!
//! Everything here is built from [`AskView`], whose text is already safe to draw (D324), and from the
//! fixed words in `chat/copy.rs`. Model text appears only under its own header or after a label, and no
//! row of it starts with `[`, so it cannot pose as a key row.

use ratatui::Frame;
use ratatui::layout::{Position, Rect};
use ratatui::style::Style;
use ratatui::text::Line;
use ratatui::widgets::{Block, Clear, Paragraph};

use crate::chat::ask::{
    AskKind, AskView, GrantAction, ManageCase, Scope, SubjectRole, SubjectView,
};
use crate::chat::copy;
use crate::chat::task::SafeText;
use crate::style::Styles;
use crate::ui::modals::{display_width, wrap_rows};

/// The fewest rows a prompt gets, borders included. Below this the fallback is drawn (D339).
pub const MIN_ROWS: u16 = 7;

/// How a row is drawn. Colour only adds to the words: every kind is readable in Plain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Ordinary text.
    Plain,
    /// The headline.
    Head,
    /// A flag or a warning.
    Warn,
    /// A hint.
    Dim,
    /// A row of keys.
    Key,
}

/// One row of the prompt, before it is styled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    /// The text, already wrapped to the width it was built for.
    pub text: String,
    /// How to draw it.
    pub kind: Kind,
}

fn row(text: impl Into<String>, kind: Kind) -> Row {
    Row {
        text: text.into(),
        kind,
    }
}

/// What the prompt's rows depend on besides the ask itself.
#[derive(Debug, Clone, Copy)]
pub struct Opts<'a> {
    /// The Always confirm is showing.
    pub confirm: bool,
    /// The approve keys would act now (armed and the gate open): the key rows are drawn plain, not dim.
    pub ready: bool,
    /// The quiet period is over: the title stops saying "keys ready in 1 s".
    pub armed: bool,
    /// Why saved folders cannot change this run, when the store is read-only (D331).
    pub read_only: Option<&'a str>,
    /// A tool returned text to the model this turn: a write prompt says so (D294).
    pub tainted: bool,
}

/// The prompt as it will be drawn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Built {
    /// The rows inside the borders.
    pub rows: Vec<Row>,
    /// The row of `[o/Enter]` (or the confirm's keys), where the real cursor goes.
    pub cursor_row: Option<usize>,
    /// The height of the prompt, borders included.
    pub height: u16,
    /// Only the fallback fits: the headline, the folder and the buttons to details and deny.
    pub fallback: bool,
}

/// `text` wrapped to `width` columns. A word longer than a row is cut across rows, so nothing is dropped.
fn wrapped(text: &str, width: usize) -> Vec<String> {
    text.replace('\t', "    ")
        .split('\n')
        .flat_map(|paragraph| {
            wrap_rows(paragraph, width, Style::default())
                .into_iter()
                .map(|line| line.to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `text` after `prefix`: the first row carries the prefix, the others a matching indent, so a row of
/// model text never starts with `[`.
fn hang(out: &mut Vec<Row>, prefix: &str, text: &str, width: usize, kind: Kind) {
    let indent = display_width(prefix);
    let room = width.saturating_sub(indent).max(1);
    for (i, piece) in wrapped(text, room).into_iter().enumerate() {
        let lead = if i == 0 {
            prefix.to_owned()
        } else {
            " ".repeat(indent)
        };
        out.push(row(format!("{lead}{piece}"), kind));
    }
}

/// Whether the text hid something when it was made safe: a flag set there, never a search for the marker.
fn hidden(text: &SafeText) -> bool {
    text.has_hidden()
}

/// Whether the arguments, the reason or any file text of `view` lost characters that draw as nothing. Names
/// and covers have their own flag; this one is the note for the rest, and it is part of the tail, so it is
/// never cut and the fit tests count it (ID33).
fn text_hidden(view: &AskView) -> bool {
    hidden(&view.arguments)
        || view.what.as_ref().is_some_and(hidden)
        || view.only_once_why.as_ref().is_some_and(hidden)
        || view
            .subjects
            .iter()
            .any(|s| s.untrusted.as_ref().is_some_and(hidden))
}

/// The headline: by the library's case for a delete or a move (D436), the generic one of the kind when the case
/// is not known, and by the subjects for every other tool.
fn headline(view: &AskView) -> &'static str {
    match (view.kind, view.case) {
        (AskKind::Delete, Some(ManageCase::DeleteFile)) => copy::HEAD_DELETE_FILE,
        (AskKind::Delete, Some(ManageCase::DeleteFolder)) => copy::HEAD_DELETE_FOLDER,
        (AskKind::Delete, Some(ManageCase::DeleteLink)) => copy::HEAD_DELETE_LINK,
        (AskKind::Delete, _) => copy::HEAD_DELETE,
        (AskKind::Move, Some(ManageCase::MoveFile | ManageCase::MoveFileReplacing)) => {
            copy::HEAD_MOVE_FILE
        }
        (AskKind::Move, Some(ManageCase::MoveFolder)) => copy::HEAD_MOVE_FOLDER,
        (AskKind::Move, Some(ManageCase::MoveLink)) => copy::HEAD_MOVE_LINK,
        (AskKind::Move, Some(ManageCase::CaseOnly)) => copy::HEAD_RENAME_CASE,
        (AskKind::Move, _) => copy::HEAD_MOVE,
        (AskKind::Files, _) if view.subjects.is_empty() => copy::HEAD_OTHER,
        (AskKind::Files, _) if view.subjects.iter().any(|s| s.action == GrantAction::Write) => {
            copy::HEAD_WRITE
        }
        (AskKind::Files, _) => copy::HEAD_READ,
    }
}

/// The label of a subject's name row, by the part it plays.
fn name_label(role: SubjectRole) -> &'static str {
    match role {
        SubjectRole::Path => copy::PATH_LABEL,
        SubjectRole::From => copy::FROM_LABEL,
        SubjectRole::To => copy::TO_LABEL,
    }
}

/// The row of a subject's name.
fn name_row(out: &mut Vec<Row>, subject: &SubjectView, width: usize) {
    hang(
        out,
        name_label(subject.role),
        subject.label.as_str(),
        width,
        Kind::Plain,
    );
}

/// The flags of a subject, and any text that came from the model or a file under its own header.
fn flag_rows(out: &mut Vec<Row>, subject: &SubjectView, width: usize) {
    let covered_hidden = subject.covers.as_ref().is_some_and(hidden);
    if hidden(&subject.label) || covered_hidden {
        hang(out, "", copy::FLAG_HIDDEN_CHARS, width, Kind::Warn);
    }
    if subject.changed {
        hang(out, "", copy::FLAG_CHANGED, width, Kind::Warn);
    }
    if let Some(text) = &subject.untrusted {
        hang(out, "", copy::UNTRUSTED_HEADER, width, Kind::Dim);
        hang(out, "  ", text.as_str(), width, Kind::Plain);
    }
}

/// The row of the folder an approval of `subject` would cover. A move's row says which side it is (U-M4).
fn covers_rows(out: &mut Vec<Row>, subject: &SubjectView, width: usize) {
    let Some(covers) = &subject.covers else {
        return;
    };
    let side = match subject.role {
        SubjectRole::Path => "",
        SubjectRole::From => copy::COVERS_SIDE_FROM,
        SubjectRole::To => copy::COVERS_SIDE_TO,
    };
    let text = format!("{}{}{side}", covers.as_str(), copy::COVERS_TAIL);
    hang(out, copy::COVERS_LABEL, &text, width, Kind::Plain);
}

/// The rows of every subject. The other tools draw each subject whole, its name then its folder. A delete or a
/// move draws the names first (`from:`, then `to:`), then the `covers:` rows, so that each folder reads against
/// the side it belongs to (U-M4, D440).
fn subject_rows(out: &mut Vec<Row>, view: &AskView, width: usize) {
    if view.kind == AskKind::Files {
        for subject in &view.subjects {
            name_row(out, subject, width);
            covers_rows(out, subject, width);
            flag_rows(out, subject, width);
        }
        return;
    }
    for subject in &view.subjects {
        name_row(out, subject, width);
        flag_rows(out, subject, width);
    }
    for subject in &view.subjects {
        covers_rows(out, subject, width);
    }
}

/// The `what:` row of a delete or a move: the library's own summary, first in the body.
fn what_rows(out: &mut Vec<Row>, view: &AskView, width: usize) {
    if let Some(what) = &view.what {
        hang(out, copy::WHAT_LABEL, what.as_str(), width, Kind::Plain);
    }
}

/// The arguments, one wrapped row per line, each indented.
fn argument_rows(out: &mut Vec<Row>, view: &AskView, width: usize) {
    hang(out, "  ", view.arguments.as_str(), width, Kind::Plain);
}

/// Everything under the headline that the buttons do not hold: the subjects, then the arguments.
fn body_rows(view: &AskView, width: usize) -> Vec<Row> {
    let mut out = Vec::new();
    what_rows(&mut out, view, width);
    subject_rows(&mut out, view, width);
    if !view.arguments.is_empty() {
        hang(&mut out, "", copy::ARGUMENTS_HEADER, width, Kind::Dim);
        argument_rows(&mut out, view, width);
    }
    // The arguments were cut at the cap: the prompt says so, as a flag that is never cut itself (ID23).
    if view.over_cap {
        hang(&mut out, "", copy::OVER_CAP_NOTE, width, Kind::Warn);
    }
    out
}

/// What the key rows say for one scope.
fn scope_item(scope: Scope, read_only: Option<&str>) -> String {
    match scope {
        Scope::Once => format!("{} {}", copy::KEY_ONCE, Scope::Once.label()),
        Scope::Turn => format!("[t] {}", Scope::Turn.label()),
        Scope::Session => format!("[s] {}", Scope::Session.label()),
        Scope::Always if read_only.is_some() => {
            format!("[a] Always: {}", copy::ALWAYS_THIS_SESSION_ONLY)
        }
        Scope::Always => format!("[a] {}", Scope::Always.label()),
    }
}

/// `items` packed into rows of at most `width` columns, never splitting an item unless it is wider
/// than a row on its own.
fn pack(items: &[String], width: usize, kind: Kind) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut current = String::new();
    for item in items {
        let joined = if current.is_empty() {
            item.clone()
        } else {
            format!("{current}  {item}")
        };
        if display_width(&joined) <= width || current.is_empty() {
            current = joined;
            if display_width(&current) > width {
                rows.extend(wrapped(&current, width).into_iter().map(|t| row(t, kind)));
                current.clear();
            }
        } else {
            rows.push(row(std::mem::take(&mut current), kind));
            current.clone_from(item);
        }
    }
    if !current.is_empty() {
        rows.push(row(current, kind));
    }
    rows
}

/// The line under a delete: nothing goes to the trash.
fn delete_notice(out: &mut Vec<Row>, view: &AskView, width: usize) {
    if view.kind == AskKind::Delete {
        hang(out, "", copy::NO_TRASH, width, Kind::Plain);
    }
}

/// The line above the keys of a write or edit prompt that offers Turn, Session or Always: those answers also
/// cover a delete in the folder.
fn write_notice(out: &mut Vec<Row>, view: &AskView, width: usize) {
    if write_notice_applies(view) {
        hang(out, "", copy::WRITE_SCOPES_DELETE_NOTE, width, Kind::Warn);
    }
}

/// Whether `view` is a write or edit prompt that offers a scope wider than "This call".
fn write_notice_applies(view: &AskView) -> bool {
    view.kind == AskKind::Files
        && view.subjects.iter().any(|s| s.action == GrantAction::Write)
        && [Scope::Turn, Scope::Session, Scope::Always]
            .into_iter()
            .any(|s| view.offers(s))
}

/// Whether the prompt shows the write note at `inner_width` in `budget` rows. The note is optional: the Always
/// confirm carries the full disclosure at every size. The note is shown only when the subjects still fit with
/// its row counted in the worst-case tail; otherwise it is dropped, so it never pushes a prompt behind the
/// viewer (an 80x24 write ask with a folder would be gated by that one row). It is counted whenever it is shown.
fn show_write_note(view: &AskView, inner_width: u16, budget: u16) -> bool {
    write_notice_applies(view)
        && subjects_total(view, usize::from(inner_width).max(1), true) <= usize::from(budget)
}

/// Whether the write note applies to `view` but was dropped for lack of room, while Turn or Session (which
/// cover deletes) is offered. The footer then carries a short form of the disclosure.
#[must_use]
pub fn write_note_dropped(view: &AskView, inner_width: u16, budget: u16) -> bool {
    write_notice_applies(view)
        && !show_write_note(view, inner_width, budget)
        && (view.offers(Scope::Turn) || view.offers(Scope::Session))
}

/// The lines of a move that sit directly above the keys (U-M5). `[t]` covers more than the one move, and the
/// model's own arguments decide the two flags, so they may show when nothing is there (D430).
fn move_notices(out: &mut Vec<Row>, view: &AskView, width: usize) {
    if view.kind != AskKind::Move {
        return;
    }
    if view.offers(Scope::Turn) {
        hang(out, "", copy::TURN_MOVE_COVERS, width, Kind::Warn);
    }
    if view.create_dirs {
        hang(out, "", copy::CREATE_DIRS_NOTE, width, Kind::Plain);
    }
    if view.overwrite {
        hang(out, "", copy::OVERWRITE_WARN, width, Kind::Warn);
    }
}

/// Every delete and move notice, for the viewer: it shows what the prompt shows, and it is where the answer is
/// given when the prompt has no room (U-M5).
fn notice_rows(out: &mut Vec<Row>, view: &AskView, width: usize) {
    delete_notice(out, view, width);
    write_notice(out, view, width);
    move_notices(out, view, width);
}

/// The rows under the arguments: notes, then the key rows, or the Always confirm instead of them.
/// Returns the rows and the index of the row the real cursor sits on.
fn tail_rows(view: &AskView, opts: &Opts<'_>, width: usize, note: bool) -> (Vec<Row>, usize) {
    if opts.confirm {
        return confirm_rows(view, opts, width);
    }
    let mut out = Vec::new();
    if (opts.tainted || view.tainted)
        && view.subjects.iter().any(|s| s.action == GrantAction::Write)
    {
        hang(&mut out, "", copy::TAINT_LINE, width, Kind::Plain);
    }
    if text_hidden(view) {
        hang(&mut out, "", copy::FLAG_HIDDEN_TEXT, width, Kind::Warn);
    }
    delete_notice(&mut out, view, width);
    if let Some(why) = &view.only_once_why {
        hang(
            &mut out,
            copy::ONLY_ONCE_PREFIX,
            why.as_str(),
            width,
            Kind::Plain,
        );
    }
    if view.subjects.iter().any(|s| s.truncated) {
        hang(&mut out, "", copy::TRUNCATED_NOTE, width, Kind::Dim);
    }
    if note {
        write_notice(&mut out, view, width);
    }
    move_notices(&mut out, view, width);
    let cursor = out.len();
    let mut items: Vec<String> = view
        .offered()
        .into_iter()
        .map(|s| scope_item(s, opts.read_only))
        .collect();
    items.extend(copy::KEYS_TAIL.split("  ").map(str::to_owned));
    let kind = if opts.ready { Kind::Plain } else { Kind::Key };
    out.extend(pack(&items, width, kind));
    (out, cursor)
}

/// The Always confirm (D357): it names the entry it will write, the folder's mode and where it is kept.
fn confirm_rows(view: &AskView, opts: &Opts<'_>, width: usize) -> (Vec<Row>, usize) {
    let mut out = vec![row(copy::ALWAYS_CONFIRM_HEAD, Kind::Head)];
    for subject in &view.subjects {
        let anchor = subject.covers.as_ref().unwrap_or(&subject.label);
        let text = format!("{} ({})", anchor.as_str(), copy::mode(subject.action));
        hang(
            &mut out,
            copy::ALWAYS_ENTRY_LABEL,
            &text,
            width,
            Kind::Plain,
        );
        if hidden(anchor) {
            hang(&mut out, "", copy::FLAG_HIDDEN_CHARS, width, Kind::Warn);
        }
        if subject.untrusted.is_some() {
            hang(&mut out, "", copy::ALWAYS_UNTRUSTED, width, Kind::Warn);
        }
    }
    let saved = if opts.read_only.is_some() {
        copy::ALWAYS_THIS_SESSION_ONLY
    } else {
        copy::ALWAYS_SAVED
    };
    hang(&mut out, "", saved, width, Kind::Plain);
    hang(&mut out, "", copy::ALWAYS_ENTRY_LINE, width, Kind::Dim);
    let cursor = out.len();
    hang(&mut out, "", copy::ALWAYS_CONFIRM_KEYS, width, Kind::Key);
    (out, cursor)
}

/// The most rows the prompt can need under the buttons, for any state it can be in: the Always row with
/// its longer read-only words, and the taint line. The fit test uses it so that what it calls "fits"
/// still fits when those rows appear.
fn worst_tail(view: &AskView, width: usize, note: bool) -> usize {
    let opts = Opts {
        confirm: false,
        ready: true,
        armed: true,
        read_only: Some(""),
        tainted: true,
    };
    tail_rows(view, &opts, width, note).0.len()
}

/// Whether the arguments of `view` fit in the prompt at `inner_width`, borders included, within `budget`
/// rows once wrapped (D329, D359). It counts wrapped rows, never newlines: a 10 KiB string with no newline
/// is many rows. Pure, and used by both the render and the state.
#[must_use]
pub fn args_fit(view: &AskView, inner_width: u16, budget: u16) -> bool {
    // Arguments cut at the cap never fit: part of them is not in the ask at all (ID23).
    if view.over_cap {
        return false;
    }
    let width = usize::from(inner_width).max(1);
    let body = body_rows(view, width);
    // fail closed: a row wider than the pane (a measuring slip) gates the prompt, it is never cut unseen
    if too_wide(&body, width) {
        return false;
    }
    let note = show_write_note(view, inner_width, budget);
    let total = 1 + body.len() + worst_tail(view, width, note) + 2;
    total <= usize::from(budget)
}

/// Whether any of `rows` is drawn wider than `width` columns.
fn too_wide(rows: &[Row], width: usize) -> bool {
    rows.iter().any(|r| display_width(&r.text) > width)
}

/// Whether every row that says what the call touches (the path, the folder it covers, the flags and the text
/// from a file) is shown whole at `inner_width` within `budget` rows, a marker row for the cut arguments
/// included. A Normal ask is gated only by this, never by its arguments, so `fit` can never drop its folder
/// unseen (M4). Pure, and used by both the render and the state.
#[must_use]
pub fn subjects_fit(view: &AskView, inner_width: u16, budget: u16) -> bool {
    let width = usize::from(inner_width).max(1);
    let mut rows = Vec::new();
    what_rows(&mut rows, view, width);
    subject_rows(&mut rows, view, width);
    if too_wide(&rows, width) {
        return false;
    }
    let note = show_write_note(view, inner_width, budget);
    subjects_total(view, width, note) <= usize::from(budget)
}

/// The rows a prompt needs for its subjects alone: the headline, the subject rows, a marker row, the worst
/// tail (with the write note when `note`) and the borders.
fn subjects_total(view: &AskView, width: usize, note: bool) -> usize {
    let mut rows = Vec::new();
    what_rows(&mut rows, view, width);
    subject_rows(&mut rows, view, width);
    1 + rows.len() + 1 + worst_tail(view, width, note) + 2
}

/// The rows a prompt gets in a pane `inner_height` rows tall with `avail` rows free: half the pane, at least
/// [`MIN_ROWS`], never more than what is free. Borders included. Used by the render and by the state.
#[must_use]
pub fn budget(inner_height: u16, avail: u16) -> u16 {
    (inner_height / 2).max(MIN_ROWS).min(avail)
}

/// Whether the Always question fits the prompt whole at `inner_width` in a `budget` of rows, borders
/// included (ID12). Pure, and used by both the render and the state, so the question is never accepted with
/// a row of it cut. A budget below [`MIN_ROWS`] is the fallback, which has no room for it.
#[must_use]
pub fn confirm_fits(
    view: &AskView,
    read_only: Option<&str>,
    inner_width: u16,
    budget: u16,
) -> bool {
    if budget < MIN_ROWS {
        return false;
    }
    let opts = Opts {
        confirm: true,
        ready: false,
        armed: true,
        read_only,
        tainted: false,
    };
    let width = usize::from(inner_width).max(1);
    let rows = confirm_rows(view, &opts, width).0;
    !too_wide(&rows, width) && rows.len() + 2 <= usize::from(budget)
}

/// The rows the prompt shows in `inner_max` rows: the headline, as much of the body as fits, a marker
/// for the rest, and the key rows last. The cursor index is moved to match.
fn fit(
    head: Row,
    body: Vec<Row>,
    marker: impl Fn(usize) -> Row,
    tail: Vec<Row>,
    tail_cursor: usize,
    inner_max: usize,
) -> (Vec<Row>, Option<usize>) {
    // A flag ("the name has hidden characters", "the target changed") is never cut: it moves up under the
    // headline, ahead of the rows that may be hidden.
    let (flags, body): (Vec<Row>, Vec<Row>) = body.into_iter().partition(|r| r.kind == Kind::Warn);
    let room = inner_max.saturating_sub(1 + flags.len() + tail.len());
    let mut rows = vec![head];
    rows.extend(flags);
    if body.len() <= room {
        rows.extend(body);
    } else if room >= 2 {
        // The body comes first: the folder is read before the arguments, and a marker says what is cut.
        let keep = room - 1;
        let hidden_rows = body.len() - keep;
        rows.extend(body.into_iter().take(keep));
        rows.push(marker(hidden_rows));
    } else {
        // One row of room: the first row of the body, the folder, is worth more than a marker.
        rows.extend(body.into_iter().take(room));
    }
    let cursor = rows.len() + tail_cursor;
    rows.extend(tail);
    // A pane too small even for the buttons keeps the last rows, where the buttons are. A flag row is the last
    // thing to go: the headline and the body rows are dropped first, and a flag only when nothing else is left
    // above the buttons.
    let mut cursor = Some(cursor);
    let mut at = 0;
    while rows.len() > inner_max && at < cursor.unwrap_or(0) {
        if rows[at].kind == Kind::Warn {
            at += 1;
        } else {
            rows.remove(at);
            cursor = cursor.and_then(|c| c.checked_sub(1));
        }
    }
    if rows.len() > inner_max {
        let drop = rows.len() - inner_max;
        rows.drain(..drop);
        cursor = cursor.and_then(|c| c.checked_sub(drop));
    }
    (rows, cursor)
}

/// Builds the prompt for a pane `inner_height` rows tall, of which `avail` rows are free for it.
#[must_use]
pub fn build(
    view: &AskView,
    opts: &Opts<'_>,
    inner_width: u16,
    inner_height: u16,
    avail: u16,
) -> Built {
    let width = usize::from(inner_width).max(1);
    let head = row(
        if opts.confirm {
            copy::ALWAYS_CONFIRM_HEAD
        } else {
            headline(view)
        },
        Kind::Head,
    );
    let marker = |n: usize| row(copy::more_lines(n), Kind::Dim);
    if avail < MIN_ROWS {
        let mut body = Vec::new();
        if let Some(subject) = view.subjects.first() {
            hang(
                &mut body,
                copy::PATH_LABEL,
                subject.label.as_str(),
                width,
                Kind::Plain,
            );
            if hidden(&subject.label) {
                hang(&mut body, "", copy::FLAG_HIDDEN_CHARS, width, Kind::Warn);
            }
        }
        let tail = vec![row(copy::FALLBACK_KEYS, Kind::Key)];
        let inner_max = usize::from(avail.saturating_sub(2)).max(1);
        let (rows, cursor_row) = fit(head, body, marker, tail, 0, inner_max);
        let height = u16::try_from(rows.len() + 2).unwrap_or(u16::MAX).min(avail);
        return Built {
            rows,
            cursor_row,
            height,
            fallback: true,
        };
    }
    let rows_budget = budget(inner_height, avail);
    if opts.confirm && !confirm_fits(view, opts.read_only, inner_width, rows_budget) {
        // The question would be cut, and it is never shown cut (ID12): the prompt says so and points to the
        // viewer, where the same question is shown whole and can be answered.
        let mut tail = Vec::new();
        hang(
            &mut tail,
            "",
            copy::CONFIRM_NEEDS_VIEWER,
            width,
            Kind::Plain,
        );
        let cursor = tail.len();
        tail.push(row(copy::FALLBACK_KEYS, Kind::Key));
        let inner_max = usize::from(rows_budget.saturating_sub(2)).max(1);
        let (rows, cursor_row) = fit(head, Vec::new(), marker, tail, cursor, inner_max);
        let height = u16::try_from(rows.len() + 2).unwrap_or(u16::MAX);
        return Built {
            rows,
            cursor_row,
            height,
            fallback: false,
        };
    }
    let note = show_write_note(view, inner_width, rows_budget);
    let (tail, tail_cursor) = tail_rows(view, opts, width, note);
    // The confirm names the entry and nothing else: the arguments were already read to get here.
    let body = if opts.confirm {
        Vec::new()
    } else {
        body_rows(view, width)
    };
    let (head, tail, tail_cursor) = if opts.confirm {
        // The confirm's first row is its own headline.
        let mut tail = tail;
        let first = tail.remove(0);
        (first, tail, tail_cursor.saturating_sub(1))
    } else {
        (head, tail, tail_cursor)
    };
    let inner_max = usize::from(rows_budget.saturating_sub(2));
    let (rows, cursor_row) = fit(head, body, marker, tail, tail_cursor, inner_max);
    let height = u16::try_from(rows.len() + 2).unwrap_or(u16::MAX);
    Built {
        rows,
        cursor_row,
        height,
        fallback: false,
    }
}

/// Draws a built prompt into `area`. The real cursor goes on the key row when `cursor` is set, so a
/// screen reader follows the prompt (D335).
pub fn draw(
    frame: &mut Frame,
    area: Rect,
    view: &AskView,
    built: &Built,
    opts: &Opts<'_>,
    cursor: bool,
    styles: &Styles,
) {
    // a long tool name is cut, so the arming words beside it always show
    let tool: String = view
        .tool
        .as_str()
        .chars()
        .take(copy::TITLE_TOOL_MAX)
        .collect();
    let tool = if tool.chars().count() < view.tool.as_str().chars().count() {
        format!("{tool}…")
    } else {
        tool
    };
    let mut title = format!("{} · {tool}", copy::PROMPT_TITLE);
    if !opts.armed {
        title.push_str(" · ");
        title.push_str(copy::ARMING_TITLE);
    }
    let block = Block::bordered().title(Line::styled(title, styles.title(true)));
    let inner = block.inner(area);
    frame.render_widget(Clear, area);
    frame.render_widget(block, area);
    let lines: Vec<Line> = built
        .rows
        .iter()
        .map(|r| Line::styled(r.text.clone(), style_of(r.kind, styles)))
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
    if cursor
        && let Some(index) = built.cursor_row
        && let Ok(offset) = u16::try_from(index)
        && offset < inner.height
    {
        frame.set_cursor_position(Position::new(inner.x, inner.y + offset));
    }
}

fn style_of(kind: Kind, styles: &Styles) -> Style {
    match kind {
        Kind::Plain => Style::default(),
        Kind::Head => styles.title(true),
        Kind::Warn => styles.warn(),
        Kind::Dim | Kind::Key => styles.dim(),
    }
}

/// Every row of the details viewer, wrapped to `width`: each subject in full, then the arguments in full.
#[cfg(test)]
#[must_use]
pub fn viewer_rows(view: &AskView, width: usize) -> Vec<Row> {
    viewer_rows_with(view, width, None)
}

/// The viewer's rows, with the Always question first when `confirm` is set: the viewer is where it is shown
/// whole when the prompt has no room for it (ID12), so it is the first thing read, not the last.
#[must_use]
pub fn viewer_rows_with(view: &AskView, width: usize, opts: Option<&Opts<'_>>) -> Vec<Row> {
    let mut out = Vec::new();
    if let Some(opts) = opts.filter(|o| o.confirm) {
        out.extend(confirm_rows(view, opts, width).0);
        out.push(row("", Kind::Plain));
    }
    // The viewer shows everything the prompt shows: the taint line and the read-only words too (M5).
    if opts.is_some_and(|o| o.tainted || view.tainted)
        && view.subjects.iter().any(|s| s.action == GrantAction::Write)
    {
        hang(&mut out, "", copy::TAINT_LINE, width, Kind::Plain);
    }
    if opts.is_some_and(|o| o.read_only.is_some() && !o.confirm) && view.offers(Scope::Always) {
        let text = format!("Always: {}", copy::ALWAYS_THIS_SESSION_ONLY);
        hang(&mut out, "", &text, width, Kind::Plain);
    }
    if text_hidden(view) {
        hang(&mut out, "", copy::FLAG_HIDDEN_TEXT, width, Kind::Warn);
    }
    if let Some(why) = &view.only_once_why {
        hang(
            &mut out,
            copy::ONLY_ONCE_PREFIX,
            why.as_str(),
            width,
            Kind::Plain,
        );
    }
    notice_rows(&mut out, view, width);
    what_rows(&mut out, view, width);
    subject_rows(&mut out, view, width);
    if view.subjects.iter().any(|s| s.truncated) {
        hang(&mut out, "", copy::TRUNCATED_NOTE, width, Kind::Dim);
    }
    hang(&mut out, "", copy::ARGUMENTS_HEADER, width, Kind::Dim);
    if view.arguments.is_empty() {
        hang(&mut out, "", copy::NO_ARGUMENTS, width, Kind::Dim);
    } else {
        argument_rows(&mut out, view, width);
    }
    if view.over_cap {
        hang(&mut out, "", copy::OVER_CAP_NOTE, width, Kind::Warn);
    }
    out
}

/// How many rows at the top of the viewer are the Always question (with its blank row), or 0 when it is not
/// open. The viewer tells the state when the last of them was on screen (ID23 S28b).
#[must_use]
pub fn viewer_confirm_len(view: &AskView, opts: &Opts<'_>, width: usize) -> usize {
    if opts.confirm {
        confirm_rows(view, opts, width).0.len() + 1
    } else {
        0
    }
}

/// The viewer's rows as styled lines.
#[must_use]
pub fn viewer_lines(
    view: &AskView,
    width: usize,
    styles: &Styles,
    opts: Option<&Opts<'_>>,
) -> Vec<Line<'static>> {
    viewer_rows_with(view, width, opts)
        .into_iter()
        .map(|r| Line::styled(r.text, style_of(r.kind, styles)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ID33: a wrapped only-once reason is indented, so no row of it starts with `[`, which would read like a key.
    #[test]
    fn a_wrapped_only_once_reason_never_starts_a_row_with_a_bracket() {
        let mut view = crate::test_support::ask_view();
        view.only_once_why = Some(SafeText::line("aaaaaaaaaaaa [o] yes"));
        let rows = viewer_rows(&view, 30);
        assert!(rows.iter().any(|r| r.text.contains("[o] yes")), "{rows:?}");
        for r in &rows {
            assert!(!r.text.starts_with('['), "{:?}", r.text);
        }
    }

    /// The fail-closed check of `args_fit`, `subjects_fit` and `confirm_fits` on its own: a row drawn wider than
    /// the pane, by character count or by display width, is "too wide", so those checks return false.
    #[test]
    fn too_wide_sees_a_row_wider_than_the_pane_by_display_width() {
        let narrow = [row("abcd", Kind::Plain), row("", Kind::Plain)];
        assert!(!too_wide(&narrow, 4));
        let wide = [row("ab", Kind::Plain), row("abcde", Kind::Plain)];
        assert!(too_wide(&wide, 4));
        // four characters, eight columns
        let cjk = [row("漢漢漢漢", Kind::Plain)];
        assert!(too_wide(&cjk, 4));
        assert!(!too_wide(&cjk, 8));
    }
}
