//! The built-in skill selectors (D68): `SelectAll` and `MatchTriggers`, and the selection pipeline a turn runs
//! once: list, validate, scope by policy, select, narrow, apply the untrusted guards (D67, D68, D74, D96, D97).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use llm_discovery_client::ContentPart;

use super::{
    CatalogueEntry, ListedSkill, SkillConfig, SkillError, SkillName, SkillSelector, SkillSet,
    SkillSource, SkillTrust,
};
use crate::agent::TurnContext;
use crate::context::PromptSection;
use crate::dispatch::{Dispatcher, Prepared, ToolStatus};
use crate::event::{SkillHiddenReason, Warning};
use crate::ids::BoxFuture;
use crate::obs;
use crate::run::{InputMessage, TurnInput};
use crate::step::guarded;

/// The longest a skill source or selector may take.
const SKILL_CALL_TIMEOUT: Duration = Duration::from_secs(10);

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

/// What the selection pipeline reads.
pub(crate) struct Env<'a, C> {
    pub(crate) sets: &'a [SkillSet],
    pub(crate) sources: &'a [Arc<dyn SkillSource>],
    pub(crate) selector: &'a dyn SkillSelector<C>,
    pub(crate) config: &'a SkillConfig,
    pub(crate) dispatcher: &'a dyn Dispatcher<C>,
    pub(crate) prepared: &'a Prepared<C>,
    pub(crate) input: &'a TurnInput,
    pub(crate) cx: &'a TurnContext<C>,
}

/// What the pipeline chose for the turn.
pub(crate) struct Selection {
    /// The warnings of the pipeline, in the order they arose.
    pub(crate) warnings: Vec<Warning>,
    /// The catalogue, best first: what `load_skill` may load.
    pub(crate) catalogue: Vec<ListedSkill>,
    /// The trusted always-loaded skills: their bodies are system sections, and their tools are active from step 0.
    pub(crate) always: Vec<ListedSkill>,
    /// The sections to add to the prompt.
    pub(crate) sections: Vec<PromptSection>,
}

/// Runs `fut` for at most the skill call timeout, the turn's deadline and its cancel token. `None` when one of
/// those came first.
async fn within<C, T>(cx: &TurnContext<C>, fut: impl std::future::Future<Output = T>) -> Option<T> {
    let limit = cx.deadline().map_or(SKILL_CALL_TIMEOUT, |at| {
        at.saturating_duration_since(tokio::time::Instant::now())
            .min(SKILL_CALL_TIMEOUT)
    });
    tokio::select! {
        out = fut => Some(out),
        () = tokio::time::sleep(limit) => None,
        () = cx.cancel().cancelled() => None,
    }
}

/// Lists every source once, in the order they were added: the static sets first. A source that fails, panics or
/// hangs gives `SkillSourceFailed` and contributes nothing (D67, D90).
async fn list_all<C>(env: &Env<'_, C>, warnings: &mut Vec<Warning>) -> Vec<ListedSkill> {
    let mut sources: Vec<&dyn SkillSource> =
        env.sets.iter().map(|set| set as &dyn SkillSource).collect();
    sources.extend(env.sources.iter().map(|source| source.as_ref()));
    let mut listed = Vec::new();
    for source in sources {
        match within(env.cx, guarded(|| source.list())).await.flatten() {
            Some(Ok(skills)) => listed.extend(skills),
            Some(Err(error)) => warnings.push(Warning::skill_source_failed(&error.to_string())),
            None => warnings.push(Warning::skill_source_failed("the skill source failed")),
        }
    }
    listed
}

/// Validates what the sources listed again (a mutated skill is caught here), and keeps the first of a name (D67).
fn validate(
    listed: Vec<ListedSkill>,
    config: &SkillConfig,
    warnings: &mut Vec<Warning>,
) -> Vec<ListedSkill> {
    let mut seen = BTreeSet::new();
    let mut valid = Vec::new();
    for item in listed {
        let outcome = item.skill.validate(item.trust, config).and_then(|()| {
            match seen.contains(&item.skill.name) {
                true => Err(SkillError::duplicate(&item.skill.name)),
                false => Ok(()),
            }
        });
        match outcome {
            Ok(()) => {
                seen.insert(item.skill.name.clone());
                valid.push(item);
            }
            Err(error) => {
                obs::skill_rejected(error.code());
                warnings.push(Warning::skill_rejected(
                    item.skill.name.as_str(),
                    &error.to_string(),
                ));
            }
        }
    }
    valid
}

/// Scopes by policy (D74): the policy must show the skill, and every tool it requires must exist and be visible.
/// A skill that goes is reported with its reason, to the app only (D97).
fn scope<C>(
    valid: Vec<ListedSkill>,
    env: &Env<'_, C>,
    warnings: &mut Vec<Warning>,
) -> Vec<ListedSkill> {
    let mut kept = Vec::new();
    for item in valid {
        let reason = if env
            .dispatcher
            .skill_visible(&item.skill, item.trust, env.cx)
        {
            item.skill.required_tools.iter().find_map(|tool| {
                match env.prepared.status_of(tool.as_str()) {
                    // a toolkit's tool counts as visible only when its toolkit is catalogued (the policy shows it
                    // and the run is not narrowed away from it), else the skill is hidden (D185, P10)
                    ToolStatus::Visible
                        if env.prepared.toolkit_of(tool.as_str()).is_some_and(|kit| {
                            !kit.catalogued
                                || env
                                    .input
                                    .overrides
                                    .toolkits
                                    .as_ref()
                                    .is_some_and(|only| !only.contains(&kit.info.name))
                        }) =>
                    {
                        Some(SkillHiddenReason::ToolHidden { tool: tool.clone() })
                    }
                    ToolStatus::Visible => None,
                    ToolStatus::Hidden => {
                        Some(SkillHiddenReason::ToolHidden { tool: tool.clone() })
                    }
                    ToolStatus::Missing => {
                        Some(SkillHiddenReason::MissingTool { tool: tool.clone() })
                    }
                }
            })
        } else {
            Some(SkillHiddenReason::PolicyHidden)
        };
        match reason {
            None => kept.push(item),
            Some(reason) => {
                obs::skill_hidden(&item.skill.name, &reason);
                warnings.push(Warning::skill_hidden(item.skill.name.clone(), reason));
            }
        }
    }
    kept
}

/// The selector's ranking, narrowed to what it was given: it cannot add names (D68).
fn rank(candidates: &[ListedSkill], names: Vec<SkillName>) -> Vec<ListedSkill> {
    let by_name: BTreeMap<&SkillName, &ListedSkill> = candidates
        .iter()
        .map(|item| (&item.skill.name, item))
        .collect();
    let mut seen = BTreeSet::new();
    let mut ranked = Vec::new();
    for name in names {
        if let Some(item) = by_name.get(&name)
            && seen.insert(name)
        {
            ranked.push((*item).clone());
        }
    }
    ranked
}

/// The catalogue line of a skill.
pub(crate) fn entry_of(item: &ListedSkill) -> CatalogueEntry {
    CatalogueEntry::new(item.skill.name.clone(), item.skill.description.clone())
        .with_triggers(item.skill.triggers.clone())
        .with_untrusted(item.trust != SkillTrust::Trusted)
}

/// The run's skills: list, validate, scope, select, narrow by `RunOverrides.skills`, then the guards of untrusted
/// skills and the prompt sections (D67, D68, D70, D74, D96, D97).
pub(crate) async fn select<C>(env: &Env<'_, C>) -> Selection {
    let mut warnings = Vec::new();
    let listed = list_all(env, &mut warnings).await;
    let valid = validate(listed, env.config, &mut warnings);
    let candidates = scope(valid, env, &mut warnings);

    let names = if candidates.is_empty() {
        Vec::new()
    } else {
        let asked = guarded(|| env.selector.select(&candidates, env.input, env.cx));
        match within(env.cx, asked).await.flatten() {
            Some(names) => names,
            None => {
                warnings.push(Warning::skill_source_failed("the skill selector failed"));
                Vec::new()
            }
        }
    };
    let mut ranked = rank(&candidates, names);
    // an override can only narrow (D68)
    if let Some(only) = &env.input.overrides.skills {
        ranked.retain(|item| only.contains(&item.skill.name));
    }

    // a trusted always-loaded skill is a prompt section, with no catalogue entry (D70); an untrusted one is
    // demoted to an entry, and its body never becomes system text (D96)
    let mut catalogue = Vec::new();
    let mut always = Vec::new();
    for item in ranked {
        if item.skill.always_loaded && item.trust == SkillTrust::Trusted {
            always.push(item);
            continue;
        }
        if item.skill.always_loaded {
            obs::skill_demoted(&item.skill.name);
            warnings.push(Warning::skill_demoted(item.skill.name.clone()));
        }
        catalogue.push(item);
    }
    let cap = usize::try_from(env.config.max_catalogue_entries).unwrap_or(usize::MAX);
    if catalogue.len() > cap {
        let dropped: Vec<SkillName> = catalogue
            .split_off(cap)
            .into_iter()
            .map(|item| item.skill.name.clone())
            .collect();
        warnings.push(Warning::catalogue_trimmed(crate::context::CatalogueTrim {
            dropped,
            ..crate::context::CatalogueTrim::default()
        }));
    }

    let mut sections: Vec<PromptSection> = always
        .iter()
        .map(|item| {
            PromptSection::text(
                format!("skill:{}", item.skill.name),
                env.config.always_priority,
                item.skill.body.clone(),
            )
        })
        .collect();
    if !catalogue.is_empty() {
        sections.push(PromptSection::catalogue(
            "skills",
            env.config.catalogue_priority,
            catalogue.iter().map(entry_of).collect(),
        ));
    }
    obs::skills_selected(catalogue.len(), always.len());
    Selection {
        warnings,
        catalogue,
        always,
        sections,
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
