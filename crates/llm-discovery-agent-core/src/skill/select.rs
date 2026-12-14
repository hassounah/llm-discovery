//! The built-in skill selectors (D68): `SelectAll` and `MatchTriggers`.

use llm_discovery_client::ContentPart;

use super::{ListedSkill, SkillName, SkillSelector};
use crate::agent::TurnContext;
use crate::ids::BoxFuture;
use crate::run::{InputMessage, TurnInput};

/// Every candidate, in name order (the default selector).
#[derive(Debug, Clone, Copy, Default)]
pub struct SelectAll;

impl<C> SkillSelector<C> for SelectAll {
    fn select<'a>(
        &'a self,
        candidates: &'a [ListedSkill],
        _input: &'a TurnInput,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Vec<SkillName>> {
        let mut names: Vec<SkillName> = candidates.iter().map(|c| c.skill.name.clone()).collect();
        names.sort();
        Box::pin(std::future::ready(names))
    }
}

/// The skills whose trigger appears in the input text (case-insensitive), plus the always-loaded ones.
#[derive(Debug, Clone, Copy, Default)]
pub struct MatchTriggers;

fn input_text(input: &TurnInput) -> String {
    match &input.message {
        InputMessage::New { message } => message
            .content
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

impl<C> SkillSelector<C> for MatchTriggers {
    fn select<'a>(
        &'a self,
        candidates: &'a [ListedSkill],
        input: &'a TurnInput,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Vec<SkillName>> {
        let text = input_text(input).to_lowercase();
        let mut names: Vec<SkillName> = candidates
            .iter()
            .filter(|c| {
                c.skill.always_loaded
                    || c.skill
                        .triggers
                        .iter()
                        .any(|t| !t.is_empty() && text.contains(&t.to_lowercase()))
            })
            .map(|c| c.skill.name.clone())
            .collect();
        names.sort();
        Box::pin(std::future::ready(names))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::skill::Skill;

    fn listed(name: &str, triggers: &[&str], always: bool) -> ListedSkill {
        let skill = Skill::new(SkillName::new(name).unwrap(), "d", "b")
            .with_triggers(triggers.iter().map(|t| (*t).to_owned()).collect())
            .with_always_loaded(always);
        ListedSkill::new(Arc::new(skill))
    }

    #[tokio::test]
    async fn select_all_returns_every_name_sorted() {
        let cx = crate::testing::turn_context(());
        let candidates = [listed("b", &[], false), listed("a", &[], false)];
        let names = SelectAll
            .select(&candidates, &TurnInput::text("hi"), &cx)
            .await;
        assert_eq!(
            names.iter().map(SkillName::as_str).collect::<Vec<_>>(),
            ["a", "b"]
        );
    }

    #[tokio::test]
    async fn match_triggers_is_case_insensitive_and_keeps_always_loaded() {
        let cx = crate::testing::turn_context(());
        let candidates = [
            listed("weather", &["Forecast"], false),
            listed("always", &[], true),
            listed("other", &["zzz"], false),
        ];
        let names = MatchTriggers
            .select(&candidates, &TurnInput::text("what is the FORECAST?"), &cx)
            .await;
        assert_eq!(
            names.iter().map(SkillName::as_str).collect::<Vec<_>>(),
            ["always", "weather"]
        );
        let none = MatchTriggers
            .select(&candidates, &TurnInput::retry(crate::ids::Seq(1)), &cx)
            .await;
        assert_eq!(
            none.iter().map(SkillName::as_str).collect::<Vec<_>>(),
            ["always"]
        );
    }
}
