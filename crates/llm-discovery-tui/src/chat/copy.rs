//! Every user-facing and model-facing text of the chat's file tools (0009, D344).
//!
//! Lane A calls these and never builds a sentence of its own. Some texts are final because tests compare
//! them by equality (the deny texts, TRD §3.3 and §3.5); the rest are drafts that B4's copy review settles.

#[cfg(feature = "chat")]
use llm_discovery_agent::fs_tools::WideRefusal;

use super::ApplyNote;
use super::RunEndOutcome;
use super::ask::{
    AllowedBy, AncestorGrant, DeniedBy, DirLifetime, DirStatus, GrantAction, OffReason, Scope,
    ToggleRefusal, ToolOutcome, ToolsState, ToolsToggle,
};
use super::task::SafeText;

// ---- Texts the model sees (final, compared by equality) ----

/// The reason the model gets when the user declines one call.
pub const DENY_DECLINED: &str = "The user declined this call. Do not repeat it. Continue without it, or ask the user what to do instead.";
/// The reason the model gets when the chat closed before an answer.
pub const DENY_CLOSED: &str = "The user closed the chat before answering. Do not repeat this call.";
/// The notice for a call the model repeated after a deny.
pub const MODEL_REPEAT: &str = "This call was already declined. Do not repeat it. Continue without it, or ask the user what to do instead.";
/// The notice when the turn's approval limit is reached.
pub const MODEL_LIMIT: &str =
    "Too many approvals were asked this turn. Stop requesting files and answer with what you have.";

// ---- Notes, flashes and footers ----

/// Shown when a turn is refused, or `s` is pressed, while a `/dirs` apply runs.
pub const APPLYING_NOTE: &str = "applying folder changes…; send again in a moment";
/// Added to the apply note when the reply had to be aborted.
pub const APPLY_RUN_SLOW: &str = "the reply did not stop in time and was ended";
/// `y` in a viewer that is shorter than the Always question: it can never be shown whole there.
pub const FLASH_TOO_TALL: &str =
    "Make the window taller to choose Always; o allows once, n denies.";
/// The flash after a deny. It never mentions Esc: Esc denies the prompt, it does not stop the reply.
pub const FLASH_DENIED_STOP: &str = "denied · x stops the reply";
/// The footer while a prompt is open.
pub const FOOTER_ASK: &str = "o approve · n deny · x deny and stop · v details · Alt-H help";
/// The lead of the footer when the write note was dropped for lack of room: the disclosure stays on screen.
pub const FOOTER_DELETE_LEAD: &str = "t/s/a also allow deletes here";
/// The same lead at a narrow width.
pub const FOOTER_DELETE_LEAD_SHORT: &str = "t/s/a: deletes too";

/// The footer while a prompt is open. When `lead` (the write note was dropped and Turn or Session is offered), it
/// opens with a short disclosure that deletes are covered too; the lead is first so a narrow row cuts the keys,
/// never the disclosure.
#[must_use]
pub fn footer_ask(width: usize, lead: bool) -> String {
    if !lead {
        return FOOTER_ASK.to_owned();
    }
    let short = FOOTER_DELETE_LEAD_SHORT;
    let forms = [
        format!("{FOOTER_DELETE_LEAD} · {FOOTER_ASK}"),
        format!("{short} · {FOOTER_ASK}"),
        format!("{short} · o approve · n deny · x deny and stop · v details"),
        format!("{short} · o approve · n deny"),
        format!("{short} · o approve"),
        short.to_owned(),
    ];
    forms
        .iter()
        .find(|f| f.chars().count() <= width)
        .unwrap_or(&forms[5])
        .clone()
}
/// The footer while the cut-arguments gate holds the approve keys, or the prompt is the fallback (G3, UX H1).
pub const FOOTER_ASK_GATED: &str = "v read details first · n deny · x deny and stop · Alt-H help";
/// The flash when an approve key is refused because the gate is closed (G3, UX H1).
pub const FLASH_READ_FIRST: &str =
    "Press v to read the details first; then o, t, s or a will work.";
/// The flash after `x`: the reply is already stopped (G3, UX M5).
pub const FLASH_DENY_STOPPED: &str = "denied · reply stopped";
/// The transcript note after `x` (G3, UX M5).
pub const NOTE_DENY_STOPPED: &str = "you stopped the reply (deny and stop)";
/// The footer of the details viewer when no prompt is open.
pub const VIEWER_FOOTER: &str = "n deny · x deny and stop · Esc back · the prompt is still waiting";
/// The viewer footer while the Always question is open (G3, UX H2): `n` goes back there, it does not deny.
pub const VIEWER_CONFIRM_FOOTER: &str =
    "y confirm Always · any other key goes back · x deny and stop";

/// The viewer footer of an open prompt, built from the scopes it offers (G3, UX H2). The long form names each
/// scope; a narrower border gets the short form, then the keys alone.
#[must_use]
pub fn viewer_footer(offered: &[Scope], width: usize) -> String {
    let keys = |long: bool| -> String {
        let mut parts: Vec<&str> = Vec::new();
        for (scope, long_text, short_text) in [
            (Scope::Once, "o this call", "o once"),
            (Scope::Turn, "t this turn", "t turn"),
            (Scope::Session, "s session", "s session"),
            (Scope::Always, "a always", "a always"),
        ] {
            if offered.contains(&scope) {
                parts.push(if long { long_text } else { short_text });
            }
        }
        parts.extend(if long {
            ["n deny", "x deny and stop", "Esc back"]
        } else {
            ["n deny", "x deny+stop", "Esc back"]
        });
        parts.join(" · ")
    };
    let letters: String = [
        (Scope::Once, 'o'),
        (Scope::Turn, 't'),
        (Scope::Session, 's'),
        (Scope::Always, 'a'),
    ]
    .iter()
    .filter(|(scope, _)| offered.contains(scope))
    .map(|(_, c)| format!("{c} "))
    .collect();
    [
        keys(true),
        keys(false),
        format!("{letters}· n deny · x stop · Esc"),
    ]
    .into_iter()
    .find(|text| text.chars().count() <= width)
    .unwrap_or_else(|| "n deny · Esc back".to_owned())
}
/// The hint for a key that does not answer the prompt.
pub const ASK_KEY_HINT: &str =
    "answer the approval first: o approve · n deny · v details · Alt-H help";
/// The notice added to the too-small screen while a prompt is open.
pub const TOO_SMALL_ASK: &str = "an approval is waiting: Esc denies it, Ctrl-C quits";
/// The title text until the prompt is armed.
pub const ARMING_TITLE: &str = "keys ready in 1 s";
/// The title of the prompt.
pub const PROMPT_TITLE: &str = "Approval needed";
/// The suffix of a modal title drawn over a prompt.
pub const MODAL_OVER_ASK: &str = "approval waiting";
/// The tool line suffix while its ask is open.
pub const WAITING_FOR_YOU: &str = "waiting for you";
/// Shown on the prompt when the flagged name has hidden or unusual characters.
pub const FLAG_HIDDEN_CHARS: &str = "! the name has hidden or unusual characters";
/// Shown on the prompt when the target changed since the ask.
pub const FLAG_CHANGED: &str = "! the target changed since the ask was made";
/// Shown on a write prompt after the model read file text this turn.
pub const TAINT_LINE: &str = "The model read file text this turn. Check this is what you asked.";
/// The header over text that came from the model or a file.
pub const UNTRUSTED_HEADER: &str = "from the model or a file:";
/// The header over the arguments.
pub const ARGUMENTS_HEADER: &str = "arguments (from the model):";
/// The label of the Once row's key.
pub const KEY_ONCE: &str = "[o/Enter]";
/// The deny and detail buttons.
pub const KEYS_TAIL: &str = "[n/Esc] Deny  [x] Deny and stop  [v] Details";
/// The note on the Always row when the store is read-only (D331).
pub const ALWAYS_THIS_SESSION_ONLY: &str =
    "this session only (saved folders cannot be changed this run)";
/// The Always confirm's last line (D357).
pub const ALWAYS_ENTRY_LINE: &str = "Like --allow-dir, this lets the model change, move and delete files here without asking, and also covers sub-folders that a session approval would ask about again.";
/// The Always confirm's footer.
pub const ALWAYS_CONFIRM_KEYS: &str = "Press y to confirm, any other key to go back.";
/// The Always confirm's first line.
pub const ALWAYS_CONFIRM_HEAD: &str = "Always allow this folder in every chat?";
/// The label of the entry the Always confirm will write.
pub const ALWAYS_ENTRY_LABEL: &str = "entry:  ";
/// The Always confirm's line about a saved entry.
pub const ALWAYS_SAVED: &str = "It is saved, and stays allowed after you close this app.";
/// The Always confirm's line when part of the ask came from the model or a file.
pub const ALWAYS_UNTRUSTED: &str =
    "Part of this request came from the model or a file. Check it before you save it.";

/// The headline of a prompt that reads.
pub const HEAD_READ: &str = "The model wants to read your files";
/// The headline of a prompt that writes.
pub const HEAD_WRITE: &str = "The model wants to change your files";
/// The headline when the ask names no folder or file.
pub const HEAD_OTHER: &str = "The model wants to use a file tool";
/// The label of a subject's name.
pub const PATH_LABEL: &str = "path:   ";
/// The label of the folder an approval would cover.
pub const COVERS_LABEL: &str = "covers: ";
/// What follows the covered folder.
pub const COVERS_TAIL: &str = " and everything below it";
/// The buttons of the fallback prompt, when the pane is too short for the whole prompt.
pub const FALLBACK_KEYS: &str = "[v] Details  [n] Deny";
/// The note on a "this call only" subject whose name was cut.
pub const TRUNCATED_NOTE: &str = "The name was cut by the tool, so only \"This call\" is offered.";
/// The viewer's note when the arguments were cut at the cap.
pub const OVER_CAP_NOTE: &str = "(the arguments were cut at 64 KiB; the rest is not shown)";
/// The viewer's note when the ask has no arguments.
pub const NO_ARGUMENTS: &str = "(no arguments)";
/// The viewer's title.
pub const VIEWER_TITLE: &str = "Approval details";
/// Drawn in place of the Always question when it does not fit the prompt whole (ID12).
pub const CONFIRM_NEEDS_VIEWER: &str =
    "This question needs more room than the prompt has. Press v to read it whole.";

/// What the only-once line starts with. A wrapped row of the reason is indented by its width, so it never
/// starts with `[`, which would read like a key.
pub const ONLY_ONCE_PREFIX: &str = "Only \"This call\": ";

// Delete and move prompts (0012, TRD 7.3). Frozen at P4.1 (UP-L2): a later change needs the lead's OK and a
// reason in the commit message. Each const loses its `expect` in the step named in its reason.

/// The headline of a delete whose case is unknown.
pub const HEAD_DELETE: &str = "The model wants to delete a file or folder";
/// The headline of a delete of a file.
pub const HEAD_DELETE_FILE: &str = "The model wants to delete a file";
/// The headline of a delete of a folder.
pub const HEAD_DELETE_FOLDER: &str = "The model wants to delete a folder";
/// The headline of a delete of a symbolic link.
pub const HEAD_DELETE_LINK: &str = "The model wants to delete a symbolic link";
/// The headline of a move whose case is unknown.
pub const HEAD_MOVE: &str = "The model wants to move a file or folder";
/// The headline of a move of a file.
pub const HEAD_MOVE_FILE: &str = "The model wants to move a file";
/// The headline of a move of a folder.
pub const HEAD_MOVE_FOLDER: &str = "The model wants to move a folder";
/// The headline of a move of a symbolic link.
pub const HEAD_MOVE_LINK: &str = "The model wants to move a symbolic link";
/// The headline of a rename that only changes the letter case.
pub const HEAD_RENAME_CASE: &str = "The model wants to change the letter case of a name";
/// The label of the `what:` row.
pub const WHAT_LABEL: &str = "what:   ";
/// The label of a move's source row.
pub const FROM_LABEL: &str = "from:   ";
/// The label of a move's destination row.
pub const TO_LABEL: &str = "to:     ";
/// The tag of a `covers:` row that belongs to the source.
pub const COVERS_SIDE_FROM: &str = " (from)";
/// The tag of a `covers:` row that belongs to the destination.
pub const COVERS_SIDE_TO: &str = " (to)";
/// The warning under a delete.
pub const NO_TRASH: &str = "Deleted items do not go to the trash.";
/// The warning above the keys of a move that offers "Rest of this turn".
pub const TURN_MOVE_COVERS: &str = "Rest of this turn also lets it change and replace files in the covered folders, but not delete them.";
/// The warning above the keys of a write or edit prompt that offers Turn, Session or Always.
pub const WRITE_SCOPES_DELETE_NOTE: &str =
    "Turn, session and always also let it delete files here.";
/// The warning of a move with `overwrite: true` in its arguments.
pub const OVERWRITE_WARN: &str =
    "! overwrite is on: if a file is already at \"to\", it is replaced";
/// The note of a move with `create_dirs: true` in its arguments.
pub const CREATE_DIRS_NOTE: &str = "Missing folders in \"to\" are created.";
/// The reason a delete is only offered once (shown after [`ONLY_ONCE_PREFIX`]).
pub const ONLY_ONCE_DELETE: &str = "a delete cannot be undone, so each one is asked.";
/// The reason a move of a folder or a link is only offered once.
pub const ONLY_ONCE_MOVE_FOLDER_OR_LINK: &str = "folders and links are asked one move at a time.";
/// The reason a move that replaces a file is only offered once.
pub const ONLY_ONCE_MOVE_REPLACING: &str = "a move that replaces a file is asked one at a time.";
/// What the status line says when only the file tools are preloaded (D433).
pub const TOOLS_ON_FS_ONLY: &str = "on, with file read, write and search. Delete and move load when the model asks, because this model's window is small.";
/// What read+write means in the legend of the folder list (D437).
pub const MODE_WRITE_MEANS: &str = "read+write: the model can change, move and delete files here without asking. Deletes skip the trash.";

/// The arguments, the reason or a file's text hold characters that draw as nothing (bidi controls, zero-width
/// or tag characters): they are left out of the drawing, so this is the only sign of them (ID33).
pub const FLAG_HIDDEN_TEXT: &str = "! the text has hidden characters that are not drawn";

/// The longest tool name the prompt's title shows, so the arming words always fit beside it.
pub const TITLE_TOOL_MAX: usize = 24;

/// The marker under cut arguments.
#[must_use]
pub fn more_lines(n: usize) -> String {
    if n == 1 {
        "… 1 more line · v to read all".to_owned()
    } else {
        format!("… {n} more lines · v to read all")
    }
}

/// The viewer's position, as "line N of M".
#[must_use]
pub fn line_of(n: usize, total: usize) -> String {
    format!("line {n} of {total}")
}

// ---- Tool line outcomes ----

/// `stopped · you stopped the reply`.
pub const OUTCOME_STOPPED: &str = "stopped · you stopped the reply";

/// The outcome segment of a tool line, from the library's exchange only.
#[must_use]
pub fn outcome(o: &ToolOutcome) -> String {
    match o {
        ToolOutcome::Allowed(AllowedBy::Folder) => "allowed · allowed folder".to_owned(),
        ToolOutcome::Allowed(AllowedBy::Grant(_)) => {
            "allowed · this session (earlier approval)".to_owned()
        }
        ToolOutcome::Approved(scope) => format!("approved · {}", scope_words(*scope)),
        ToolOutcome::Denied(DeniedBy::Declined) => "denied · you declined".to_owned(),
        ToolOutcome::Denied(DeniedBy::Limit) => "denied · too many asks this turn".to_owned(),
        ToolOutcome::Denied(DeniedBy::Repeat) => "denied · asked again after a deny".to_owned(),
        ToolOutcome::Denied(DeniedBy::Other(text)) => format!("denied · {}", text.as_str()),
        ToolOutcome::Blocked(text) => format!("blocked · {}", text.as_str()),
        ToolOutcome::Error(text) => format!("error · {}", text.as_str()),
        ToolOutcome::Ok { bytes } => format!("ok · {}", size(*bytes)),
        ToolOutcome::Stopped => OUTCOME_STOPPED.to_owned(),
    }
}

/// A scope in lower-case words, for a tool line.
#[must_use]
pub const fn scope_words(scope: Scope) -> &'static str {
    match scope {
        Scope::Once => "this call",
        Scope::Turn => "rest of this turn",
        Scope::Session => "this session",
        Scope::Always => "always",
    }
}

fn size(bytes: u64) -> String {
    const KIB: u64 = 1024;
    if bytes < KIB {
        format!("{bytes} B")
    } else {
        // Tenths of a KiB, so the text needs no float.
        let tenths = bytes.saturating_mul(10) / KIB;
        format!("{}.{} KiB", tenths / 10, tenths % 10)
    }
}

// ---- The /dirs modal ----

/// The modal title.
pub const DIRS_TITLE: &str = "Allowed folders";
/// A row's mode, read only.
pub const MODE_READ: &str = "read";
/// A row's mode, read and write.
pub const MODE_WRITE: &str = "read+write";
/// A row not loaded yet.
pub const DIRS_CHECKING: &str = "checking…";
/// Staged: remove.
pub const STAGED_REMOVE: &str = "(will remove)";
/// Staged: becomes read only.
pub const STAGED_READ_ONLY: &str = "(will become read-only)";
/// Staged: becomes read and write.
pub const STAGED_WRITE: &str = "(will become read+write)";
/// The confirm when Esc would discard staged edits.
pub const DIRS_DISCARD: &str = "Discard the staged changes? y/n";
/// The line before a second `s`, when the apply would also remove an ancestor grant has no fixed text:
/// see [`also_removed`] and [`PREVIEW_AGAIN`].
pub const PREVIEW_AGAIN: &str = "s again to apply, Esc to go back";
/// Prefix of the header when file tools are off.
pub const DIRS_TOOLS_OFF: &str = "file tools are off";
/// `d`, `m` or `s` while the rows are being checked.
pub const DIRS_STILL_CHECKING: &str = "Still checking the folders; try again in a moment.";
/// Esc while an apply runs.
pub const DIRS_APPLY_CONTINUES: &str =
    "The change is being applied and cannot be cancelled; Esc closes the list when it is done.";
/// Added before the kept notes when more came while no chat was open than could be kept.
pub const NOTES_DROPPED: &str = "more notes from the file tools were dropped";
/// `s` with nothing staged.
pub const DIRS_NOTHING_STAGED: &str =
    "Nothing is staged. d removes the selected folder, m switches its mode.";
/// The first `s` when the saved folders cannot change this run and a saved folder is staged: the edit still
/// takes access away, for this run only (ID34).
#[must_use]
pub fn dirs_read_only_notice(reason: &str) -> String {
    format!(
        "Saved folders cannot be changed this run ({reason}). This changes them until you restart. s again to continue."
    )
}

/// A lifetime in the vocabulary of the list.
#[must_use]
pub const fn lifetime(l: DirLifetime) -> &'static str {
    match l {
        DirLifetime::Saved => "saved",
        DirLifetime::Run => "this run (--allow-dir)",
        DirLifetime::Session => "this session",
    }
}

/// A row's mode.
#[must_use]
pub const fn mode(a: GrantAction) -> &'static str {
    match a {
        GrantAction::Read => MODE_READ,
        GrantAction::Write => MODE_WRITE,
    }
}

/// A row's status tag.
#[must_use]
pub const fn status_tag(s: DirStatus) -> &'static str {
    match s {
        DirStatus::Missing => "missing",
        // one tag for a saved folder that changed since it was saved and for one the app now refuses: either
        // way it is no longer what was allowed
        DirStatus::Changed => TAG_CHANGED_SINCE_SAVED,
        DirStatus::ActiveAtNextStart => "active at next start",
    }
}

/// The header of a read-only store: why saved folders cannot change this run.
#[must_use]
pub fn read_only_header(reason: &str) -> String {
    format!(
        "Saved folders cannot be changed this run ({reason}). Removing one removes it until you restart."
    )
}

/// One grant that an edit also removes, named by its folder, lifetime and action (D347).
#[must_use]
pub fn also_removed(g: &AncestorGrant) -> String {
    format!(
        "also removed: {} for {} (it covered {})",
        grant_words(g),
        g.folder.as_str(),
        g.covers.as_str()
    )
}

fn grant_words(g: &AncestorGrant) -> String {
    let what = match g.action {
        GrantAction::Read => "read",
        GrantAction::Write => "write",
    };
    let when = match g.lifetime {
        DirLifetime::Saved => "saved",
        DirLifetime::Run => "this run's",
        DirLifetime::Session => "this session's",
    };
    format!("{when} {what} approval")
}

/// The note after an apply, from what was really done (D347, D352).
#[must_use]
pub fn applied_note(note: &ApplyNote) -> String {
    let r = &note.result;
    // a lost apply step: nothing is known about the live hub, so no "nothing was saved" and no list (G3)
    if r.outcome_unknown {
        return NOTE_APPLY_UNKNOWN.to_owned();
    }
    let mut parts: Vec<String> = Vec::new();
    for folder in &r.removed {
        parts.push(format!("removed {}", folder.as_str()));
    }
    for folder in &r.downgraded {
        parts.push(format!("{} is now read-only", folder.as_str()));
    }
    for (folder, by) in &r.still_covered {
        parts.push(format!(
            "{} is still allowed through {}",
            folder.as_str(),
            by.as_str()
        ));
    }
    for g in &note.ancestors {
        parts.push(also_removed(g));
    }
    if note.stopped {
        parts.push("the reply was stopped because folder access changed".to_owned());
    }
    if note.run == RunEndOutcome::Aborted {
        parts.push(APPLY_RUN_SLOW.to_owned());
    }
    if let Err(why) = r.store {
        // say what held for this run only when something did change; otherwise only that the save failed
        let what = if !r.removed.is_empty() {
            Some("removed for this run")
        } else if !r.downgraded.is_empty() {
            Some("read-only for this run")
        } else {
            None
        };
        parts.push(match what {
            Some(what) => format!(
                "{what} (could not save: {}). It comes back at the next start; change it again then.",
                why.reason()
            ),
            None => format!("nothing was saved ({})", why.reason()),
        });
    }
    if !r.store_failed.is_empty() {
        let names: Vec<&str> = r.store_failed.iter().map(SafeText::as_str).collect();
        parts.push(format!(
            "could not be saved, so the change holds for this run only: {}",
            names.join(", ")
        ));
    }
    if note.revoke_errors > 0 {
        parts.push(NOTE_REVOKE_FAILED.to_owned());
    }
    if parts.is_empty() {
        "no folder changed".to_owned()
    } else {
        parts.join(" · ")
    }
}

/// The words after a refused working folder, for the `/dirs` modal.
#[must_use]
pub fn cwd_refusal_line(why: &str) -> String {
    format!("The working folder cannot be allowed whole: {why}.")
}

/// The note when a grant could not be revoked: some approvals may still be live.
pub const NOTE_REVOKE_FAILED: &str = "Some approvals could not be removed, so this chat takes no more messages; start a new chat with /new.";
/// What a refused chat says when the user sends again.
pub const REFUSED_AFTER_FOLDER_CHANGE: &str =
    "a folder change could not be applied; start a new chat with /new";

// ---- Notes from the agent's events and tools ----

/// The note when the toolkit is loaded.
pub const NOTE_TOOLKIT_LOADED: &str = "loaded the toolkit";
/// The note when a grant could not be saved.
pub const NOTE_GRANT_NOT_SAVED: &str = "could not be saved; it is held for this session";
/// The note when an approval was removed.
pub const NOTE_GRANT_REVOKED: &str = "approval removed for";
/// The note when a scope that was not offered was answered.
pub const NOTE_SCOPE_REFUSED: &str = "that choice was not offered; approved for this call only";
/// A save is refused: only folder grants are kept.
pub const SAVE_NOT_A_FOLDER: &str = "this app keeps only folder grants";
/// A save is refused: the folder changed since it was approved.
pub const SAVE_CHANGED: &str = "the folder changed since it was approved";
/// A save is refused: the folder cannot be saved as a whole.
pub const SAVE_NOT_ELIGIBLE: &str = "this folder cannot be saved as a whole";
/// A save is refused: the folders were edited while the prompt waited.
pub const SAVE_EDITED: &str = "the allowed folders were changed while this was waiting";
/// A save is refused: the list is full.
pub const SAVE_TOO_MANY: &str = "too many allowed folders";
/// A save is refused: the write did not finish.
pub const SAVE_FAILED: &str = "the save did not finish";
/// The note when no config folder can be worked out.
pub const NO_CONFIG_DIR: &str = "saved folders are off: no config folder on this system";

// ---- The status line ----

/// `file tools: off (--no-tools)`'s reason for the flag.
pub const OFF_FLAG: &str = "off (--no-tools)";
/// The reason when the card has no tool support.
pub const OFF_NOT_REPORTED: &str =
    "off (this model does not report tool support; /tools turns them on)";
/// The reason when the user turned them off with `/tools`.
pub const OFF_BY_USER: &str = "off (you turned them off; /tools turns them on)";
/// The reason when there is no working folder.
pub const OFF_CWD: &str = "off (the current folder cannot be read)";

/// The off text for a window too small for the tool schemas (U-M9).
#[must_use]
pub fn window_off(tokens: usize) -> String {
    format!(
        "off (this model's context window, {tokens} tokens, is too small for them; pass --context-length <N> if the server allows more)"
    )
}

/// Why the file tools are off, in the words after "file tools:".
#[must_use]
pub fn off_why(reason: &OffReason) -> String {
    match reason {
        OffReason::Flag => OFF_FLAG.to_owned(),
        OffReason::Window { tokens } => window_off(*tokens),
        OffReason::CwdUnreadable => OFF_CWD.to_owned(),
        OffReason::ByUser => OFF_BY_USER.to_owned(),
        _ => OFF_NOT_REPORTED.to_owned(),
    }
}

/// The note when `/tools` turned the file tools on for a model that did not report them (D368).
pub const TOOLS_NOTE_ON: &str = "File tools are on for this model. The server did not report tool support, so you turned them on; /tools turns them off. Approvals are unchanged: outside the folders you allowed, each read or write asks first (/dirs).";
/// The line before a failed turn's error when the user turned the file tools on for a server that did not report
/// them: the server may be what refused, and this says how to fix it or undo the choice.
pub const TOOLS_FAILED_HINT: &str = "You turned the file tools on and this server did not report tool support. If it keeps failing, start the server with tool parsing (SGLang: --tool-call-parser <name>; llama.cpp: --jinja), or type /tools to turn them off.";
/// The note when `/tools` turned the file tools back on for a model whose card reports them.
pub const TOOLS_NOTE_AGAIN: &str = "File tools are on again for this model.";
/// The note when `/tools` turned the file tools off.
pub const TOOLS_NOTE_OFF: &str =
    "File tools are off for this model until you turn them on again with /tools.";
/// Added to either note while a reply is running (D369).
pub const TOOLS_NOTE_NEXT: &str = " The reply in progress keeps its tools; the change starts with your next message. Esc stops it.";
/// The refusal when the tools were switched off at start (`--no-tools`).
pub const TOOLS_REFUSED_FLAG: &str =
    "File tools stay off: they were turned off with --no-tools. Restart without it to use them.";
/// The refusal when there is no working folder.
pub const TOOLS_REFUSED_CWD: &str =
    "File tools stay off: the current folder cannot be read, so there is nowhere to allow.";
/// The refusal for any other reason there is no toolkit.
pub const TOOLS_REFUSED_OTHER: &str =
    "File tools cannot be changed for this model right now; the status line says why.";
/// The note when the chat has no toolkit at all.
pub const TOOLS_NOTE_NO_BACKEND: &str = "This chat has no file tools to turn on or off.";

/// The refusal when the tool schemas do not fit the model's window (the wording of [`window_off`]).
#[must_use]
pub fn tools_refused_window(tokens: usize) -> String {
    format!(
        "File tools stay off: this model's context window, {tokens} tokens, is too small for them; pass --context-length <N> if the server allows more."
    )
}

/// The transcript note for what `/tools` did. `running` adds the next-message clause to the toggles. It is
/// `Some` for every outcome now (a chat with no toolkit says so); the `Option` is kept for callers.
#[must_use]
pub fn toggled_note(outcome: &ToolsToggle, running: bool) -> Option<String> {
    let mut note = match outcome {
        ToolsToggle::TurnedOn => TOOLS_NOTE_ON.to_owned(),
        ToolsToggle::TurnedOnAgain => TOOLS_NOTE_AGAIN.to_owned(),
        ToolsToggle::TurnedOff => TOOLS_NOTE_OFF.to_owned(),
        ToolsToggle::Refused(ToggleRefusal::NoTools(OffReason::NoBackend)) => {
            return Some(TOOLS_NOTE_NO_BACKEND.to_owned());
        }
        ToolsToggle::Refused(ToggleRefusal::NoTools(OffReason::Flag)) => {
            return Some(TOOLS_REFUSED_FLAG.to_owned());
        }
        ToolsToggle::Refused(ToggleRefusal::NoTools(OffReason::CwdUnreadable)) => {
            return Some(TOOLS_REFUSED_CWD.to_owned());
        }
        ToolsToggle::Refused(ToggleRefusal::Window { tokens }) => {
            return Some(tools_refused_window(*tokens));
        }
        ToolsToggle::Refused(_) => return Some(TOOLS_REFUSED_OTHER.to_owned()),
    };
    if running {
        note.push_str(TOOLS_NOTE_NEXT);
    }
    Some(note)
}

/// The status line while a reply that started with the file tools is still running and the user has turned them
/// off: the reply keeps them, so the line says the change comes after it.
#[must_use]
pub fn status_line_after_reply(width: usize) -> String {
    let forms = [
        "file tools: off by you (after this reply)",
        "file tools: off (after this reply)",
        "file tools: off",
    ];
    forms
        .iter()
        .find(|f| f.chars().count() <= width)
        .unwrap_or(&forms[2])
        .to_string()
}

/// The status line for the notice row, cut to `width` by dropping the parenthesis, then the count.
/// `None` when there is nothing to say (the backend has no tools).
#[must_use]
pub fn status_line(state: &ToolsState, width: usize) -> Option<String> {
    if matches!(state, ToolsState::Off(OffReason::NoBackend)) {
        return None;
    }
    // A window that held only `fs` (D433): the forms that say so come first, so the status never claims delete
    // and move are loaded when they are not. They give up the folder count and the pointers to fit.
    let fs_only = matches!(
        state,
        ToolsState::On { manage: false, .. } | ToolsState::OnByUser { manage: false, .. }
    );
    let mut candidates: Vec<String> = if fs_only {
        let by_you = if matches!(state, ToolsState::OnByUser { .. }) {
            " by you"
        } else {
            ""
        };
        vec![
            format!("file tools: {TOOLS_ON_FS_ONLY}"),
            format!("file tools: on{by_you} (model context small: delete/move on request)"),
            format!("file tools: on{by_you} (delete/move load on request)"),
            format!("file tools: on{by_you} (delete/move on request)"),
        ]
    } else {
        Vec::new()
    };
    candidates.extend(status_forms(state));
    let fits = candidates.iter().find(|c| c.chars().count() <= width);
    fits.or(candidates.last()).cloned()
}

/// The forms of the status line for `state`, from the longest to the shortest.
fn status_forms(state: &ToolsState) -> Vec<String> {
    match state {
        ToolsState::On { folders: 0, .. } => vec![
            "file tools: on · no folder allowed yet · /dirs or Alt-W to add · /tools to turn off"
                .to_owned(),
            "file tools: on · no folder allowed yet · /dirs or Alt-W to add".to_owned(),
            "file tools: on · no folder allowed yet · /dirs to add".to_owned(),
            "file tools: on · no folder allowed yet (/dirs, Alt-W)".to_owned(),
            "file tools: on · no folder allowed yet".to_owned(),
            "file tools: on".to_owned(),
        ],
        ToolsState::On { folders, .. } => {
            let noun = if *folders == 1 { "folder" } else { "folders" };
            vec![
                format!(
                    "file tools: on · {folders} {noun} · /dirs or Alt-W to change · /tools to turn off"
                ),
                format!("file tools: on · {folders} {noun} · /dirs or Alt-W to change"),
                format!("file tools: on · {folders} {noun} · /dirs to change"),
                format!("file tools: on · {folders} {noun} (/dirs, Alt-W)"),
                format!("file tools: on · {folders} {noun}"),
                "file tools: on".to_owned(),
            ]
        }
        ToolsState::OnByUser { folders, .. } => {
            let count = match folders {
                0 => "no folder yet".to_owned(),
                1 => "1 folder".to_owned(),
                n => format!("{n} folders"),
            };
            // `/tools` is the way out of this state, so it outranks `/dirs` (the folders have Alt-W and the help).
            // The chat pane has about 46 columns of room at 80x24, so the pointer needs short forms.
            vec![
                format!(
                    "file tools: on by you (the server did not report them) · {count} · /tools to undo"
                ),
                format!("file tools: on by you (not reported) · {count} · /tools"),
                format!("file tools: on by you · {count} · /tools"),
                format!("file tools: on by you · {count} · /dirs"),
                format!("file tools: on by you · {count}"),
                "file tools: on by you".to_owned(),
            ]
        }
        // `status_line` returns before this for a backend with no tools
        ToolsState::Off(OffReason::NoBackend) => Vec::new(),
        ToolsState::Off(reason) => {
            let mut forms = vec![format!("file tools: {}", off_why(reason))];
            if matches!(reason, OffReason::NotReported) {
                forms.push("file tools: off (not reported; /tools turns them on)".to_owned());
                forms.push("file tools: off (not reported; /tools)".to_owned());
            }
            if matches!(reason, OffReason::NotReported | OffReason::ByUser) {
                forms.push("file tools: off (/tools to turn on)".to_owned());
            }
            forms.push("file tools: off".to_owned());
            forms
        }
    }
}

// ---- CLI and notes (lane A calls these) ----

// ---- G3 strings for lane A (UX M1, M3, M4, M6; security M1): the old items above stay until the call sites switch ----

/// The note when the last step of an apply was lost or panicked, so the live change is unknown (G3, security M1).
pub const NOTE_APPLY_UNKNOWN: &str = "the folder change may not have taken effect; file tools are off until /dirs is applied again or the app restarts";

/// The error a turn start returns while a lost apply is unconfirmed (G3b), like [`APPLYING_NOTE`].
pub const APPLY_UNCONFIRMED_NOTE: &str = "the last /dirs apply may not have taken effect, so file tools are off until you apply /dirs again or restart";

/// A path an allow flag named does not exist. `flag` is the flag as typed.
#[must_use]
pub fn cli_missing_for(flag: &str, arg: &str) -> String {
    format!("{flag}: {arg} does not exist.")
}

/// A path an allow flag named is a file.
#[must_use]
pub fn cli_not_a_folder_for(flag: &str, arg: &str) -> String {
    format!("{flag}: {arg} is a file; give its folder.")
}

/// An allow flag named a folder that cannot be allowed whole. The flags exit with code 2, so there is no chat to
/// answer in: the advice is a folder, or a start without the flag.
#[cfg(feature = "chat")]
#[must_use]
pub fn cli_refused_for(flag: &str, arg: &str, why: &WideRefusal) -> String {
    format!(
        "{flag}: {arg} cannot be allowed as a whole: {}. Name a folder under your home (a project folder), or start without {flag} and answer \"This call\" in the chat.",
        refusal_clause(why)
    )
}

/// The same folder was given as read-only and as read+write (UX M6).
#[must_use]
pub fn merge_note_for(folder: &str) -> String {
    format!("{folder} was given as read-only and as read+write; using read+write")
}

/// The warning when the allow flags have no chat to apply to (UX M6).
pub const HEADLESS_ALLOW_DIR: &str = "--allow-dir and --allow-dir-read-only do nothing without the chat (this run is headless or this build has no chat)";

/// The empty `/dirs` list (UX M6).
pub const DIRS_NO_FOLDERS: &str = "No folders are allowed yet. Restart with --allow-dir <PATH> (the model can then change, move and delete files there without asking), or choose [a] Always in an approval to save one.";

/// The `/dirs` key footer, keys only, pinned to the border (UX M4).
pub const DIRS_KEYS_FOOTER: &str = "↑/↓ select · d remove · m mode · s apply · Esc close";

/// What an apply also does, shown only in the preview step after the first `s` (UX M4).
pub const DIRS_PREVIEW_CONSEQUENCES: &str = "Applying stops a running reply. Other chats' session grants for these folders are removed too.";

/// The status tag for a folder that is no longer the one that was approved (UX M3). It replaces "changed".
pub const TAG_CHANGED_SINCE_SAVED: &str = "changed since saved";

/// The note when the folder list could not be read; the previous rows stay (backend L3).
pub const DIRS_LOAD_LOST: &str = "could not read the folder list; showing the last rows";

/// The note when the file tools' own note task was lost (G3, backend L4): a note may be missing.
pub const NOTE_NOTES_LOST: &str = "a note from the file tools was lost";

/// What a status tag means, for the legend under the `/dirs` rows (G3, UX M3).
#[must_use]
pub const fn tag_meaning(s: DirStatus) -> &'static str {
    match s {
        DirStatus::Missing => "the folder is not on disk now",
        DirStatus::Changed => {
            "not the folder that was approved (moved, replaced or refused), so it is not used"
        }
        DirStatus::ActiveAtNextStart => "saved, but not live in this run",
    }
}

#[cfg(feature = "chat")]
fn refusal_clause(why: &WideRefusal) -> String {
    match why {
        WideRefusal::SystemOrTemp { folder, .. } => format!(
            "inside a system or temp folder ({})",
            SafeText::line(&folder.to_string_lossy()).as_str()
        ),
        other => other.describe().to_owned(),
    }
}

/// The first-run note, once per process (D332, D333). `refusal` is the cwd's `wide_grant_refusal`.
#[cfg(feature = "chat")]
#[must_use]
pub fn first_run_note(refusal: Option<&WideRefusal>) -> String {
    match refusal {
        None => "No folder is allowed yet. The model will ask first. The first ask covers the current folder and everything below it. To skip the asks next time, start with --allow-dir . (the model can then change, move and delete files there without asking). Each turn allows 10 asks.".to_owned(),
        Some(why) => format!(
            "This folder cannot be approved as a whole: {}. Each ask names the folder of the file instead, and a folder that cannot be approved as a whole is allowed one call at a time. Start the TUI in a project folder under your home, or use --allow-dir <project folder>.",
            refusal_clause(why)
        ),
    }
}

#[cfg(test)]
mod rows {
    use super::*;
    use crate::chat::ApplyResult;

    fn st(s: &str) -> SafeText {
        SafeText::line(s)
    }

    #[test]
    fn the_deny_texts_are_final() {
        assert!(DENY_DECLINED.starts_with("The user declined"));
        assert!(DENY_CLOSED.starts_with("The user closed"));
        assert!(!FLASH_DENIED_STOP.contains("Esc"));
    }

    #[test]
    fn no_backend_draws_nothing() {
        assert_eq!(
            status_line(&ToolsState::Off(OffReason::NoBackend), 80),
            None
        );
    }

    #[test]
    fn the_status_line_drops_the_parenthesis_then_the_count() {
        let on = ToolsState::On {
            folders: 3,
            manage: true,
        };
        assert_eq!(
            status_line(&on, 80).as_deref(),
            Some("file tools: on · 3 folders · /dirs or Alt-W to change · /tools to turn off")
        );
        assert_eq!(
            status_line(&on, 60).as_deref(),
            Some("file tools: on · 3 folders · /dirs or Alt-W to change")
        );
        assert_eq!(
            status_line(&on, 30).as_deref(),
            Some("file tools: on · 3 folders")
        );
        assert_eq!(status_line(&on, 20).as_deref(), Some("file tools: on"));
    }

    /// D433: a window that held only `fs` says so, at every width, and never claims delete and move are loaded.
    #[test]
    fn the_status_line_of_an_fs_only_window_says_delete_and_move_wait_to_be_asked() {
        let fs_only = |manage| ToolsState::On { folders: 2, manage };
        assert_eq!(
            status_line(&fs_only(false), 200).as_deref(),
            Some(format!("file tools: {TOOLS_ON_FS_ONLY}").as_str())
        );
        for width in [41, 60, 78] {
            let line = status_line(&fs_only(false), width).expect("a line");
            assert!(line.contains("delete/move"), "{width}: {line}");
            assert!(line.chars().count() <= width, "{width}: {line}");
        }
        assert_eq!(
            status_line(&fs_only(false), 80).as_deref(),
            Some("file tools: on (model context small: delete/move on request)")
        );
        assert_eq!(
            status_line(&fs_only(false), 50).as_deref(),
            Some("file tools: on (delete/move load on request)")
        );
        assert_eq!(
            status_line(&fs_only(false), 41).as_deref(),
            Some("file tools: on (delete/move on request)")
        );
        // the normal on-state forms are unchanged
        assert_eq!(
            status_line(&fs_only(true), 80).as_deref(),
            Some("file tools: on · 2 folders · /dirs or Alt-W to change · /tools to turn off")
        );
        let by_user = ToolsState::OnByUser {
            folders: 2,
            manage: false,
        };
        let line = status_line(&by_user, 78).expect("a line");
        assert!(
            line.contains("on by you") && line.contains("on request"),
            "{line}"
        );
    }

    /// The footer of a prompt whose write note was dropped leads with the disclosure at every width, and is
    /// unchanged when the note fits.
    #[test]
    fn the_ask_footer_leads_with_the_delete_disclosure_when_the_note_dropped() {
        assert_eq!(footer_ask(100, false), FOOTER_ASK);
        assert_eq!(footer_ask(38, false), FOOTER_ASK);
        for width in [18, 30, 38, 60, 80, 100, 160] {
            let line = footer_ask(width, true);
            assert!(line.starts_with("t/s/a"), "{width}: {line}");
            assert!(line.chars().count() <= width, "{width}: {line}");
        }
        assert!(footer_ask(160, true).starts_with(FOOTER_DELETE_LEAD));
        assert!(footer_ask(38, true).starts_with(FOOTER_DELETE_LEAD_SHORT));
        assert!(footer_ask(80, true).contains("v details"));
    }

    /// G3: a pointer to /dirs survives every width that has room for any of its forms (80x24 is the common size).
    #[test]
    fn the_status_line_keeps_a_dirs_pointer_as_long_as_one_form_fits() {
        let on = ToolsState::On {
            folders: 2,
            manage: true,
        };
        for width in [41, 44, 50, 53, 60] {
            let line = status_line(&on, width).expect("a line");
            assert!(line.contains("/dirs"), "{width}: {line}");
        }
        assert_eq!(
            status_line(&on, 44).as_deref(),
            Some("file tools: on · 2 folders · /dirs to change")
        );
        assert_eq!(
            status_line(&on, 41).as_deref(),
            Some("file tools: on · 2 folders (/dirs, Alt-W)")
        );
    }

    /// TU06: a user's choice has its own words; the `_` fallback never swallows it.
    #[test]
    fn off_by_user_has_its_own_words() {
        let by_user = off_why(&OffReason::ByUser);
        assert!(by_user.contains("you turned them off"), "{by_user}");
        assert_ne!(by_user, off_why(&OffReason::NotReported));
        assert!(off_why(&OffReason::NotReported).contains("/tools"));
    }

    /// TU04/TU05: the 80x24 forms and the wide form.
    #[test]
    fn the_by_user_and_not_reported_lines_name_their_way_out() {
        let on = ToolsState::OnByUser {
            folders: 2,
            manage: true,
        };
        let narrow = status_line(&on, 78).expect("a line");
        assert!(
            narrow.contains("on by you") && narrow.contains("/tools"),
            "{narrow}"
        );
        // M2: the way out outranks the folders pointer; `/dirs` returns only where `/tools` no longer fits
        let at_46 = status_line(&on, 46).expect("a line");
        assert_eq!(at_46, "file tools: on by you · 2 folders · /tools");
        assert_eq!(
            status_line(&on, 41).as_deref(),
            Some("file tools: on by you · 2 folders · /dirs")
        );
        let wide = status_line(&on, 140).expect("a line");
        assert!(wide.contains("did not report"), "{wide}");
        assert!(
            status_line(
                &ToolsState::OnByUser {
                    folders: 0,
                    manage: true
                },
                78
            )
            .expect("a line")
            .contains("no folder yet")
        );
        let off = status_line(&ToolsState::Off(OffReason::NotReported), 78).expect("a line");
        assert_eq!(off, "file tools: off (not reported; /tools turns them on)");
        // M2: where the long form does not fit, the reason is kept next to the pointer
        let off_46 = status_line(&ToolsState::Off(OffReason::NotReported), 46).expect("a line");
        assert_eq!(off_46, "file tools: off (not reported; /tools)");
        // the reported model's line names the way out where it fits
        let on = ToolsState::On {
            folders: 2,
            manage: true,
        };
        let on = status_line(&on, 78).expect("a line");
        assert!(on.ends_with("/tools to turn off"), "{on}");
    }

    /// TU07: whatever the width, the line fits, and the pointer stays while a form with it fits.
    #[test]
    fn the_new_status_lines_fit_every_width_and_keep_their_pointer() {
        let cases = [
            (
                ToolsState::OnByUser {
                    folders: 2,
                    manage: true,
                },
                "/tools",
                42_usize,
            ),
            (ToolsState::Off(OffReason::NotReported), "/tools", 36),
            (ToolsState::Off(OffReason::ByUser), "/tools", 36),
        ];
        for (state, pointer, keeps_from) in cases {
            for width in [20, 30, 36, 41, 52, 60, 78] {
                let line = status_line(&state, width).expect("a line");
                if width >= 24 {
                    assert!(line.chars().count() <= width, "{width}: {line}");
                }
                if width >= keeps_from {
                    assert!(line.contains(pointer), "{width}: {line}");
                }
            }
        }
    }

    /// TU09: what each toggle says.
    #[test]
    fn the_toggle_notes_say_what_happened() {
        let on = toggled_note(&ToolsToggle::TurnedOn, false).expect("a note");
        assert!(
            on.contains("did not report") && on.contains("you turned them on"),
            "{on}"
        );
        // the undo path is in the note; the server advice lives in the failure hint
        assert!(on.contains("/tools turns them off"), "{on}");
        assert!(!on.contains("--tool-call-parser"), "{on}");
        // M1: no false claim that folder access always asks
        assert!(!on.contains("still asks first"), "{on}");
        assert!(
            on.contains("Approvals are unchanged: outside the folders you allowed"),
            "{on}"
        );
        assert!(!on.contains("next message"));
        let on_running = toggled_note(&ToolsToggle::TurnedOn, true).expect("a note");
        assert!(
            on_running.ends_with(
                "The reply in progress keeps its tools; the change starts with your next message. Esc stops it."
            ),
            "{on_running}"
        );
        // H2: a re-enable on a card that reports Tools never says it did not report
        let again = toggled_note(&ToolsToggle::TurnedOnAgain, false).expect("a note");
        assert_eq!(again, "File tools are on again for this model.");
        assert!(!again.contains("did not report"));
        assert!(
            toggled_note(&ToolsToggle::TurnedOnAgain, true)
                .expect("a note")
                .contains("Esc stops it")
        );
        let off = toggled_note(&ToolsToggle::TurnedOff, false).expect("a note");
        assert!(off.contains("off") && off.contains("/tools"), "{off}");
        assert!(
            toggled_note(&ToolsToggle::TurnedOff, true)
                .expect("a note")
                .contains("next message")
        );
        let refusal = |reason: ToggleRefusal| toggled_note(&ToolsToggle::Refused(reason), true);
        assert_eq!(
            refusal(ToggleRefusal::NoTools(OffReason::NoBackend)).as_deref(),
            Some("This chat has no file tools to turn on or off.")
        );
        let other = refusal(ToggleRefusal::NoTools(OffReason::NotReported)).expect("a note");
        assert!(other.contains("status line says why"), "{other}");
        assert!(
            refusal(ToggleRefusal::NoTools(OffReason::Flag))
                .expect("a note")
                .contains("--no-tools")
        );
        assert!(
            refusal(ToggleRefusal::NoTools(OffReason::CwdUnreadable))
                .expect("a note")
                .contains("folder")
        );
        let window = refusal(ToggleRefusal::Window { tokens: 2048 }).expect("a note");
        assert!(
            window.contains("2048") && window.contains("--context-length"),
            "{window}"
        );
        // a refusal never carries the next-message clause
        assert!(!window.contains("next message"));
    }

    #[test]
    fn the_window_text_names_the_flag_and_the_number() {
        let text = window_off(4096);
        assert!(text.contains("4096") && text.contains("--context-length"));
    }

    #[test]
    fn the_note_names_the_folders_that_were_not_saved_and_says_when_the_chat_needs_new() {
        let note = ApplyNote {
            result: ApplyResult {
                removed: Vec::new(),
                downgraded: Vec::new(),
                still_covered: Vec::new(),
                store: Ok(()),
                store_failed: vec![st("/home/u/a"), st("/home/u/b")],
                outcome_unknown: false,
            },
            ancestors: Vec::new(),
            stopped: false,
            run: RunEndOutcome::Ended,
            revoke_errors: 2,
        };
        let text = applied_note(&note);
        assert!(text.contains("/home/u/a, /home/u/b"), "{text}");
        assert!(
            text.contains("could not be removed") && text.contains("/new"),
            "{text}"
        );
        let clean = ApplyNote {
            revoke_errors: 0,
            ..note
        };
        assert!(!applied_note(&clean).contains("/new"));
    }

    /// The string literals of `source` before its test module that hold four words or more, one per line:
    /// user-facing text belongs here, in copy.rs (PU-M1). A line with `// copy-exempt` is let through.
    fn long_literals(source: &str) -> Vec<String> {
        let mut found = Vec::new();
        let mut after_cfg_test = false;
        for line in source.lines() {
            let trimmed = line.trim_start();
            // a `#[cfg(test)]` item (a field, a use, a fn) is test code: skip its first line, and stop at the
            // test modules, which are the last items of these files
            let skip = std::mem::replace(&mut after_cfg_test, trimmed == "#[cfg(test)]");
            if line.starts_with("mod tests") || line.starts_with("mod rows") {
                break;
            }
            if skip || after_cfg_test || trimmed.starts_with("//") || line.contains("copy-exempt") {
                continue;
            }
            let mut parts = line.split('"');
            parts.next();
            // the odd pieces are inside quotes (an escaped quote is rare enough to ignore here)
            for (i, piece) in parts.enumerate() {
                if i % 2 == 0 && piece.split_whitespace().count() >= 4 {
                    found.push(trimmed.to_owned());
                }
            }
        }
        found
    }

    #[test]
    fn the_literal_scanner_finds_long_text_and_honours_the_marker() {
        let source = "let a = \"one two three four\";\nlet b = \"one two\";\nlet c = \"a b c d e\"; // copy-exempt\n// \"a b c d e\"\n#[cfg(test)]\nlet d = \"a b c d e\";";
        assert_eq!(
            long_literals(source),
            vec!["let a = \"one two three four\";"]
        );
    }

    /// PU-M1: no user-facing sentence is written outside copy.rs in the files that build the notes and the
    /// refusals the user reads.
    #[test]
    fn user_facing_text_in_the_agent_files_lives_in_copy_rs() {
        for (name, source) in [
            ("tools.rs", include_str!("tools.rs")),
            ("agent_backend.rs", include_str!("agent_backend.rs")),
            ("agent_events.rs", include_str!("agent_events.rs")),
        ] {
            if name == "agent_events.rs" {
                // A3 reply/stop/TLS notes, approved; moving them to copy.rs is a backlog item. Exempt by
                // name, so a new file is never silently exempt.
                continue;
            }
            let found = long_literals(source);
            assert!(found.is_empty(), "{name} has text for copy.rs: {found:#?}");
        }
    }

    /// td15 (D437): every place that explains read+write says what it lets the model do. The first-run note is
    /// part of the chat pane, so the row runs with `chat` only.
    #[cfg(feature = "chat")]
    #[test]
    fn every_read_write_explanation_says_change_move_and_delete() {
        use crate::keymap::Mode;
        use crate::ui::modals::help_lines;
        let texts = [
            ("DIRS_NO_FOLDERS", DIRS_NO_FOLDERS.to_owned()),
            ("the first-run note", first_run_note(None)),
            ("the /dirs legend", MODE_WRITE_MEANS.to_owned()),
            ("the /dirs help", help_lines(Mode::Dirs).join("\n")),
            ("the chat /help", help_lines(Mode::Chat).join("\n")),
        ];
        for (name, text) in texts {
            assert!(text.contains("move and delete"), "{name}: {text}");
        }
        // The old wording of what read+write allows is gone.
        for (name, text) in [
            ("note", first_run_note(None)),
            ("legend", MODE_WRITE_MEANS.to_owned()),
        ] {
            assert!(!text.contains("change and replace"), "{name}: {text}");
        }
    }

    /// td16 (the wrap half, UP-L3): each long const of the delete and move prompts wraps at 40 columns on word
    /// boundaries, with nothing cut and no word split. The render half is in P4.3.
    #[test]
    fn the_long_delete_and_move_texts_wrap_at_40_columns_with_nothing_cut() {
        let only_once = [
            ONLY_ONCE_DELETE,
            ONLY_ONCE_MOVE_FOLDER_OR_LINK,
            ONLY_ONCE_MOVE_REPLACING,
        ]
        .map(|reason| format!("{ONLY_ONCE_PREFIX}{reason}"));
        let long = [
            TURN_MOVE_COVERS,
            WRITE_SCOPES_DELETE_NOTE,
            ALWAYS_ENTRY_LINE,
            OVERWRITE_WARN,
            CREATE_DIRS_NOTE,
            NO_TRASH,
            TOOLS_ON_FS_ONLY,
            MODE_WRITE_MEANS,
            HEAD_RENAME_CASE,
            HEAD_DELETE,
            HEAD_DELETE_FILE,
            HEAD_DELETE_FOLDER,
            HEAD_DELETE_LINK,
            HEAD_MOVE,
            HEAD_MOVE_FILE,
            HEAD_MOVE_FOLDER,
            HEAD_MOVE_LINK,
            WHAT_LABEL,
            FROM_LABEL,
            TO_LABEL,
            COVERS_SIDE_FROM,
            COVERS_SIDE_TO,
        ];
        for text in long
            .iter()
            .copied()
            .chain(only_once.iter().map(String::as_str))
        {
            let words: Vec<&str> = text.split_whitespace().collect();
            assert!(words.iter().all(|w| w.chars().count() <= 40), "{text}");
            let rows: Vec<String> =
                crate::ui::modals::wrap_rows(text, 40, ratatui::style::Style::default())
                    .into_iter()
                    .map(|line| line.to_string())
                    .collect();
            assert!(rows.iter().all(|r| r.chars().count() <= 40), "{rows:?}");
            let back: Vec<&str> = rows.iter().flat_map(|r| r.split_whitespace()).collect();
            assert_eq!(back, words, "{text}");
        }
    }

    #[test]
    fn a_failed_save_with_nothing_removed_does_not_say_removed() {
        let note = ApplyNote {
            result: ApplyResult {
                removed: Vec::new(),
                downgraded: Vec::new(),
                still_covered: Vec::new(),
                store: Err(crate::chat::StoreError::Io),
                store_failed: vec![st("/home/u/a")],
                outcome_unknown: false,
            },
            ancestors: Vec::new(),
            stopped: false,
            run: RunEndOutcome::Ended,
            revoke_errors: 0,
        };
        let text = applied_note(&note);
        assert!(!text.contains("removed"), "{text}");
        assert!(
            text.contains("nothing was saved") && text.contains("/home/u/a"),
            "{text}"
        );
    }

    #[test]
    fn an_empty_note_says_so() {
        let note = ApplyNote {
            result: ApplyResult {
                removed: Vec::new(),
                downgraded: Vec::new(),
                still_covered: Vec::new(),
                store: Ok(()),
                store_failed: Vec::new(),
                outcome_unknown: false,
            },
            ancestors: Vec::new(),
            stopped: false,
            run: RunEndOutcome::Ended,
            revoke_errors: 0,
        };
        assert_eq!(applied_note(&note), "no folder changed");
    }

    /// G3 (security M1): a lost apply says the change may not hold, and never "nothing was saved".
    #[test]
    fn a_lost_apply_says_the_change_may_not_hold() {
        let note = ApplyNote {
            result: ApplyResult::unknown(),
            ancestors: Vec::new(),
            stopped: false,
            run: RunEndOutcome::Ended,
            revoke_errors: 0,
        };
        let text = applied_note(&note);
        assert_eq!(text, NOTE_APPLY_UNKNOWN);
        assert!(
            text.contains("applied again") && !text.contains("/new"),
            "{text}"
        );
        assert!(!text.contains("nothing was saved"), "{text}");
    }

    #[test]
    fn outcomes_come_from_the_exchange() {
        assert_eq!(outcome(&ToolOutcome::Stopped), OUTCOME_STOPPED);
        assert_eq!(outcome(&ToolOutcome::Ok { bytes: 3277 }), "ok · 3.2 KiB");
        assert_eq!(
            outcome(&ToolOutcome::Denied(DeniedBy::Other(st("no")))),
            "denied · no"
        );
    }
}
