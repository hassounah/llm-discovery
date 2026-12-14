//! System merge (D25.9, D38): all system text is one leading `SystemMessage`; a system message later in the
//! conversation becomes a `[system notice]` human message when the server needs it.

use llm_discovery_client::{ContentPart, Message, Protocol, SystemMessage};

use crate::config::NonLeadingSystem;
use crate::pool::ModelSlot;

/// The marker a non-leading system message gets as a human message.
const NOTICE_PREFIX: &str = "[system notice] ";

/// The text of a system message: its text parts, joined.
pub(crate) fn system_text(message: &SystemMessage) -> String {
    let mut text = String::new();
    for part in &message.content {
        if let ContentPart::Text { text: piece, .. } = part {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(piece);
        }
    }
    text
}

/// Whether `slot` needs a later system message as a human notice: its server wants one leading system
/// message, and it is not the Ollama native protocol (which accepts system messages anywhere).
pub(crate) fn needs_notice(slot: &ModelSlot, policy: NonLeadingSystem) -> bool {
    if policy != NonLeadingSystem::AsHumanNotice || !slot.traits.merge_non_leading_system {
        return false;
    }
    slot.info().protocol != Some(Protocol::OllamaNative)
}

/// Merges the leading system messages into one; later system messages become notices when `as_notice`.
pub(crate) fn merge_system(messages: Vec<Message>, as_notice: bool) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(messages.len());
    let mut leading: Vec<String> = Vec::new();
    let mut in_lead = true;
    for message in messages {
        match message {
            Message::System(system) if in_lead => leading.push(system_text(&system)),
            Message::System(system) if as_notice => {
                out.push(Message::human(format!(
                    "{NOTICE_PREFIX}{}",
                    system_text(&system)
                )));
            }
            other => {
                in_lead = false;
                out.push(other);
            }
        }
    }
    leading.retain(|text| !text.is_empty());
    if leading.is_empty() {
        return out;
    }
    let mut merged = vec![Message::system(leading.join("\n\n"))];
    merged.extend(out);
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::ServerTraits;
    use crate::testing::mock_slot;

    fn texts(messages: &[Message]) -> Vec<String> {
        messages
            .iter()
            .map(|m| match m {
                Message::System(s) => format!("S:{}", system_text(s)),
                Message::Human(h) => format!(
                    "H:{}",
                    h.content
                        .iter()
                        .filter_map(|p| match p {
                            ContentPart::Text { text, .. } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<String>()
                ),
                Message::Ai(a) => format!("A:{}", a.text),
                _ => "T".to_owned(),
            })
            .collect()
    }

    #[test]
    fn leading_system_messages_become_one() {
        let merged = merge_system(
            vec![
                Message::system("a"),
                Message::system("b"),
                Message::human("q"),
            ],
            true,
        );
        assert_eq!(texts(&merged), ["S:a\n\nb", "H:q"]);
    }

    #[test]
    fn a_later_system_message_becomes_a_notice_or_stays() {
        let input = || {
            vec![
                Message::system("a"),
                Message::human("q"),
                Message::system("wrap up"),
            ]
        };
        assert_eq!(
            texts(&merge_system(input(), true)),
            ["S:a", "H:q", "H:[system notice] wrap up"]
        );
        assert_eq!(
            texts(&merge_system(input(), false)),
            ["S:a", "H:q", "S:wrap up"]
        );
    }

    #[test]
    fn empty_system_text_is_dropped() {
        let merged = merge_system(vec![Message::system(""), Message::human("q")], true);
        assert_eq!(texts(&merged), ["H:q"]);
    }

    #[test]
    fn the_server_traits_and_protocol_decide_whether_a_notice_is_needed() {
        let mut slot = mock_slot();
        assert!(
            !needs_notice(&slot, NonLeadingSystem::AsHumanNotice),
            "no provider: kept"
        );
        slot = slot.with_traits(ServerTraits {
            merge_non_leading_system: true,
            ..ServerTraits::default()
        });
        assert!(needs_notice(&slot, NonLeadingSystem::AsHumanNotice));
        assert!(!needs_notice(&slot, NonLeadingSystem::Keep));
    }
}
