//! The typed fallback for terminals that do not pass Alt through (D58, K17).
//!
//! When the whole input line is exactly `/reasoning`, `/retry`, `/new` or `/help`, Enter runs that
//! action instead of sending the line. `//text` sends `/text`. Any other line, including one that
//! merely starts with a command (`/news today`), is sent as typed.

use crate::keymap::Action;

/// What Enter does with the input line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Line {
    /// Run this action instead of sending.
    Command(Action),
    /// Send this text.
    Send(String),
}

/// The six typed commands and the action each runs, for the help text.
pub const COMMANDS: [(&str, Action); 6] = [
    ("/reasoning", Action::ChatReasoning),
    ("/retry", Action::ChatRetry),
    ("/new", Action::ChatNew),
    ("/help", Action::ChatHelp),
    ("/dirs", Action::ChatDirs),
    ("/tools", Action::ChatTools),
];

/// Reads an input line. The line is not trimmed: `/new ` with a trailing space is text.
#[must_use]
pub fn parse(line: &str) -> Line {
    if let Some((_, action)) = COMMANDS.iter().find(|(name, _)| *name == line) {
        return Line::Command(*action);
    }
    if let Some(rest) = line.strip_prefix("//") {
        return Line::Send(format!("/{rest}"));
    }
    Line::Send(line.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_six_commands_run_their_action() {
        assert_eq!(parse("/dirs"), Line::Command(Action::ChatDirs));
        assert_eq!(parse("/tools"), Line::Command(Action::ChatTools));
        assert_eq!(parse("/reasoning"), Line::Command(Action::ChatReasoning));
        assert_eq!(parse("/retry"), Line::Command(Action::ChatRetry));
        assert_eq!(parse("/new"), Line::Command(Action::ChatNew));
        assert_eq!(parse("/help"), Line::Command(Action::ChatHelp));
    }

    /// TU01/TU02: `/tools` is exact, typed only, and the sixth command.
    #[test]
    fn tools_is_exact_and_the_sixth_command() {
        assert_eq!(COMMANDS.len(), 6);
        for text in ["/tools ", "/Tools", "/tools on", " /tools", "/toolsx"] {
            assert_eq!(parse(text), Line::Send(text.to_owned()), "{text:?}");
        }
        assert_eq!(parse("//tools"), Line::Send("/tools".into()));
    }

    #[test]
    fn a_doubled_slash_sends_a_single_one() {
        assert_eq!(parse("//new"), Line::Send("/new".into()));
        assert_eq!(parse("//"), Line::Send("/".into()));
        assert_eq!(parse("///x"), Line::Send("//x".into()));
    }

    #[test]
    fn anything_else_is_sent_as_typed() {
        for text in [
            "/news today",
            "/new ",
            " /new",
            "/NEW",
            "/unknown",
            "/",
            "hello /new",
            "",
            "/newline",
        ] {
            assert_eq!(parse(text), Line::Send(text.to_owned()), "{text:?}");
        }
    }

    #[test]
    fn every_command_is_a_chat_action_in_the_keymap() {
        // `/tools` has no key on purpose (OQ-2): offering a toolkit should be deliberate, and Alt-T is
        // readline's transpose-words.
        const TYPED_ONLY: [Action; 1] = [Action::ChatTools];
        for (_, action) in COMMANDS {
            if TYPED_ONLY.contains(&action) {
                continue;
            }
            assert!(
                crate::keymap::BINDINGS
                    .iter()
                    .filter(|b| b.mode == crate::keymap::Mode::Chat)
                    .flat_map(|b| b.entries)
                    .any(|(_, a)| *a == action),
                "{action:?} has no chat key"
            );
        }
    }
}
