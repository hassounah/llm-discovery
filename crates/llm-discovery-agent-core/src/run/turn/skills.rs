//! The turn's side of the skills runtime (step 4.6a): choosing the run's skills once, adding the loader tool,
//! reporting loads, and what the loop reads from the run at each step (D68, D71, D72).

use std::collections::BTreeSet;
use std::sync::Arc;

use llm_discovery_client::Message;

use super::Turn;
use crate::config::AgentConfig;
use crate::context::{FitReport, Origin, ViewItem};
use crate::dispatch::{ActiveSkills, Offered};
use crate::event::{AgentEvent, Warning};
use crate::obs;
use crate::skill::{
    LoadSkillTool, SelectEnv, SkillName, SkillRun, SkillTrust, ToolGating, add_entry, entry_of,
    remove_entries, section_texts, select_skills,
};
use crate::tool::{Tool, ToolExchange, ToolResult};

/// The loader's name for the stub, when earlier-turn skill bodies are always stubbed (D73): only under
/// `SkillScoped` gating.
pub(super) fn stub_tool(config: &AgentConfig) -> Option<&str> {
    matches!(config.skills.gating, ToolGating::SkillScoped { .. })
        .then(|| config.skills.tool_name.as_str())
}

impl<C: Send + Sync + 'static> Turn<C> {
    /// Whether the agent has any skill source at all.
    pub(super) fn has_skills(&self) -> bool {
        !self.agent.skills.is_empty() || !self.agent.skill_sources.is_empty()
    }

    /// Debug check: a catalogue entry the model can see always comes with the loader that loads it, unless the
    /// step offers no tools at all (4.6b review M1).
    pub(super) fn debug_check_loader_offered(&self, offered: &Offered<C>, tools_off: bool) {
        let Some(run) = &self.skills else {
            return;
        };
        let loader = self.agent.config.skills.tool_name.as_str();
        debug_assert!(
            tools_off
                || !run.has_loadable()
                || offered.specs.iter().any(|spec| spec.name == loader),
            "a skill catalogue entry is offered without `{loader}`"
        );
    }

    /// The active skills for this step's offered set (D72).
    pub(super) fn active_skills(&self) -> ActiveSkills {
        let mut active = self
            .skills
            .as_ref()
            .map(|run| run.active())
            .unwrap_or_default();
        if let Some(store) = &self.toolkit_store {
            active.toolkits = store.loaded();
        }
        active
    }

    /// The active skills with their trust, for `TurnContext::active_skills` (D95).
    pub(super) fn active_skill_pairs(&self) -> Vec<(SkillName, SkillTrust)> {
        self.skills
            .as_ref()
            .map(|run| run.active_pairs())
            .unwrap_or_default()
    }

    /// The skills loaded in this turn, in load order.
    pub(super) fn skills_loaded(&self) -> Vec<SkillName> {
        self.skills
            .as_ref()
            .map(|run| run.loaded_names())
            .unwrap_or_default()
    }

    /// Chooses the run's skills once (D68): lists, validates, scopes, selects and narrows them, announces the
    /// result, adds the always-loaded bodies and the catalogue to the prompt, and adds the loader when there is
    /// something to load (D71).
    pub(super) async fn select_skills(&mut self) {
        let Some(input) = self.skill_input.take() else {
            return;
        };
        let agent = Arc::clone(&self.agent);
        let cx = self
            .cx
            .clone()
            .with_deadline(self.deadline)
            .with_model(self.info.clone());
        let selection = {
            let env = SelectEnv {
                sets: &agent.skills,
                sources: &agent.skill_sources,
                selector: agent.skill_selector.as_ref(),
                config: &agent.config.skills,
                dispatcher: agent.dispatcher.as_ref(),
                prepared: &self.prepared,
                input: &input,
                cx: &cx,
            };
            select_skills(&env).await
        };
        for warning in selection.warnings {
            self.warn(warning).await;
        }
        // a body in the history of an earlier turn makes a load a reload
        let earlier: BTreeSet<SkillName> = self
            .view
            .iter()
            .filter_map(|item| match &item.origin {
                Origin::Skill { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect();
        let mut catalogue = selection.catalogue;
        let mut sections = selection.sections;
        let run = SkillRun::new(
            catalogue.clone(),
            selection.always.clone(),
            earlier,
            Arc::new(agent.config.notices.clone()),
        );
        let tool: Arc<dyn Tool<C>> = Arc::new(LoadSkillTool::new(
            agent.config.skills.tool_name.clone(),
            Arc::clone(&run),
        ));
        let anything = !catalogue.is_empty() || !selection.always.is_empty();
        if anything && !agent.dispatcher.can_add_loader(&self.prepared, &tool, &cx) {
            // The loader is hidden by the policy, or its name is taken: the model could not load what a catalogue
            // lists, so none is shown, now or after a fall-back. The always-loaded bodies stay in the prompt.
            run.without_loader();
            catalogue.clear();
            sections.retain(|section| section.name != crate::skill::CATALOGUE_SECTION);
        } else if run.has_loadable() {
            agent.dispatcher.add_loader(&mut self.prepared, tool, &cx);
            run.mark_loader_added();
        }
        self.emitter
            .emit(AgentEvent::SkillsSelected {
                catalogue: catalogue
                    .iter()
                    .map(|item| (item.skill.name.clone(), item.trust))
                    .collect(),
                always: selection
                    .always
                    .iter()
                    .map(|item| item.skill.name.clone())
                    .collect(),
            })
            .await;
        self.skills = Some(run);
        if !sections.is_empty() {
            self.sections.extend(sections);
            self.refresh_system();
        }
    }

    /// Applies what a fit did to the prompt's skill sections (D69, D70, PC5):
    ///
    /// - a catalogue entry the fit dropped leaves the loadable set and the section for good, so the model cannot
    ///   load what it was not shown, and `CatalogueTrimmed` tells the app;
    /// - a trusted always-loaded body the fit dropped falls back to a catalogue entry and becomes loadable.
    ///
    /// The change shows from the next step's request: this step's has been fitted already.
    pub(super) async fn apply_fit_to_skills(&mut self, report: &FitReport) {
        let Some(run) = self.skills.clone() else {
            return;
        };
        if let Some(trim) = &report.catalogue {
            run.drop_from_catalogue(&trim.dropped);
            remove_entries(&mut self.sections, &trim.dropped);
            if !self.catalogue_warned || !trim.dropped.is_empty() {
                self.catalogue_warned = true;
                self.warn(Warning::catalogue_trimmed(trim.clone())).await;
            }
        }
        let priority = self.agent.config.skills.catalogue_priority;
        let mut fell_back = false;
        // Whether the loader can be offered now, asked at most once, with this step's model and deadline: a policy
        // may hide it for this model although it did not for the one that selected the skills (4.6b LOW 1). A
        // loader that was added already stays; this asks only when a fall-back would add it.
        let mut loader_checked = run.loader_added() || !run.has_loader();
        for dropped in &report.sections_dropped {
            let Some(name) = dropped
                .strip_prefix("skill:")
                .and_then(|name| SkillName::new(name).ok())
            else {
                continue;
            };
            self.sections.retain(|section| section.name != *dropped);
            if !loader_checked {
                loader_checked = true;
                let agent = Arc::clone(&self.agent);
                let cx = self
                    .cx
                    .clone()
                    .with_deadline(self.deadline)
                    .with_model(self.info.clone());
                let tool: Arc<dyn Tool<C>> = Arc::new(LoadSkillTool::new(
                    agent.config.skills.tool_name.clone(),
                    Arc::clone(&run),
                ));
                if !agent.dispatcher.can_add_loader(&self.prepared, &tool, &cx) {
                    run.without_loader();
                }
            }
            if let Some(listed) = run.fall_back(&name) {
                add_entry(&mut self.sections, entry_of(&listed), priority);
                fell_back = true;
            } else if !run.has_loader() {
                // no loader to load it with, so no entry either: the body is gone for this turn
                obs::skill_body_dropped(&name);
            }
        }
        if fell_back {
            let agent = Arc::clone(&self.agent);
            let cx = self
                .cx
                .clone()
                .with_deadline(self.deadline)
                .with_model(self.info.clone());
            let tool = Arc::new(LoadSkillTool::new(
                agent.config.skills.tool_name.clone(),
                Arc::clone(&run),
            ));
            agent.dispatcher.add_loader(&mut self.prepared, tool, &cx);
            run.mark_loader_added();
        }
    }

    /// Rebuilds the leading system message from the static text and the text sections, after the skills added
    /// theirs. A manager that renders the sections itself ignores this message (D38).
    pub(super) fn refresh_system(&mut self) {
        let mut parts: Vec<String> = Vec::new();
        if let Some(text) = &self.agent.system {
            parts.push(text.clone());
        }
        parts.extend(section_texts(
            &self.sections,
            &self.agent.config.notices,
            self.agent.config.skills.tool_name.as_str(),
        ));
        if parts.is_empty() {
            return;
        }
        let item = ViewItem::new(Message::system(parts.join("\n\n")), Origin::Prompt);
        match self.view.first_mut() {
            Some(first) if first.origin == Origin::Prompt => *first = item,
            _ => {
                self.view.insert(0, item);
                self.turn_start += 1;
            }
        }
    }

    /// Reports the skills `load_skill` handed out in the step that ran: `SkillLoaded` for each, and the call ids
    /// with the skill, so the loop can mark the tool messages (D71, D73, D75). A load whose call did not end with
    /// output is not reported.
    pub(super) async fn record_loads(
        &mut self,
        exchanges: &[ToolExchange],
    ) -> Vec<(String, SkillName)> {
        let Some(run) = self.skills.clone() else {
            return Vec::new();
        };
        let mut loads = Vec::new();
        // only a load whose exchange ended as output unlocks anything (S-M1)
        let settled = run.settle(|call_id| {
            exchanges.iter().any(|exchange| {
                exchange.call.id == call_id && matches!(exchange.result, ToolResult::Output { .. })
            })
        });
        for load in settled {
            obs::skill_loaded(&load.name, load.trust);
            self.emitter
                .emit(AgentEvent::SkillLoaded {
                    name: load.name.clone(),
                    call_id: load.call_id.clone(),
                    reload: load.reload,
                    trust: load.trust,
                })
                .await;
            loads.push((load.call_id, load.name));
        }
        loads
    }
}
