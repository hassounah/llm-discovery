//! The turn's side of the skills runtime (step 4.6a): choosing the run's skills once, adding the loader tool,
//! reporting loads, and what the loop reads from the run at each step (D68, D71, D72).

use std::collections::BTreeSet;
use std::sync::Arc;

use llm_discovery_client::Message;

use super::Turn;
use crate::config::AgentConfig;
use crate::context::{Origin, SectionBody, ViewItem};
use crate::dispatch::ActiveSkills;
use crate::event::AgentEvent;
use crate::obs;
use crate::skill::{
    LoadSkillTool, SelectEnv, SkillName, SkillRun, SkillTrust, ToolGating, select_skills,
};
use crate::tool::{ToolExchange, ToolResult};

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

    /// The active skills for this step's offered set (D72).
    pub(super) fn active_skills(&self) -> ActiveSkills {
        self.skills
            .as_ref()
            .map(|run| run.active())
            .unwrap_or_default()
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
        self.emitter
            .emit(AgentEvent::SkillsSelected {
                catalogue: selection
                    .catalogue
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
        // a body in the history of an earlier turn makes a load a reload
        let earlier: BTreeSet<SkillName> = self
            .view
            .iter()
            .filter_map(|item| match &item.origin {
                Origin::Skill { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect();
        let run = SkillRun::new(
            selection.catalogue,
            selection.always,
            earlier,
            Arc::new(agent.config.notices.clone()),
        );
        if run.has_loadable() {
            let tool = Arc::new(LoadSkillTool::new(
                agent.config.skills.tool_name.clone(),
                Arc::clone(&run),
            ));
            agent.dispatcher.add_loader(&mut self.prepared, tool, &cx);
        }
        self.skills = Some(run);
        if !selection.sections.is_empty() {
            self.sections.extend(selection.sections);
            self.refresh_system();
        }
    }

    /// Rebuilds the leading system message from the static text and the text sections, after the skills added
    /// theirs. A manager that renders the sections itself ignores this message (D38).
    fn refresh_system(&mut self) {
        let mut parts: Vec<String> = Vec::new();
        if let Some(text) = &self.agent.system {
            parts.push(text.clone());
        }
        for section in &self.sections {
            if let SectionBody::Text { text } = &section.body {
                parts.push(text.clone());
            }
        }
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
        for load in run.take_loads() {
            let delivered = exchanges.iter().any(|exchange| {
                exchange.call.id == load.call_id
                    && matches!(exchange.result, ToolResult::Output { .. })
            });
            if !delivered {
                continue;
            }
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
