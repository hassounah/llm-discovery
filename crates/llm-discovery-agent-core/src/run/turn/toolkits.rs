//! The three calls the turn setup makes for toolkits and grants (§3.8, D255, D244). Step 0 freezes where they are
//! called; A3, AP2 and B4 write the bodies. Each is inert until then and fails closed.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use super::Turn;
use crate::agent::AgentInner;
use crate::dispatch::Offered;
use crate::event::{AgentEvent, Warning};
use crate::ids::ToolkitName;
use crate::obs;
use crate::policy::{Grant, GrantImport};
use crate::tool::{Tool, ToolExchange, ToolResult};
use crate::toolkit::budget::{self, SpecCounter};
use crate::toolkit::load::{LoadToolkitTool, load_toolkit_spec};
use crate::toolkit::store::{CatalogueEntry, Limits, LoadStore};
use crate::toolkit::{LoadVia, LoadedToolkit};

impl<C: Send + Sync + 'static> Turn<C> {
    /// Sets the turn's toolkits up once, after the skills (§3.4, §3.9): costs every visible toolkit with the
    /// turn's counter, decides what is catalogued, loads the preloaded and restored ones, and adds `load_toolkit`
    /// when there is something to load or already loaded. An agent with no toolkit does nothing here (R01).
    pub(super) async fn setup_toolkits(&mut self) {
        if self.prepared.toolkits.is_empty() {
            return;
        }
        let agent = Arc::clone(&self.agent);
        let config = &agent.config.toolkits;
        let budget = self
            .window_for_budget()
            .map_or(config.schema_budget, |window| {
                budget::effective_budget(config, window)
            });
        self.toolkit_budget = budget;
        let counter = SpecCounter::for_turn(
            agent.counter.as_ref(),
            agent.context.as_ref(),
            &self.slot,
            format!("{:?}", self.slot_ref),
        );

        // what the base tools and the loader cost, which no toolkit may take room from
        let mut fixed = 0_u64;
        for spec in &self.prepared.specs {
            fixed = fixed.saturating_add(counter.count(spec).await);
        }
        fixed = fixed.saturating_add(
            counter
                .count(&load_toolkit_spec(&config.loader_name, None))
                .await,
        );
        let over = fixed > budget;
        if over {
            self.warn(Warning::tool_budget_exceeded(fixed, budget))
                .await;
        }
        let room = budget.saturating_sub(fixed);

        let kits = self.prepared.toolkits.clone();
        let mut costs: HashMap<ToolkitName, u64> = HashMap::new();
        let mut catalogue = Vec::new();
        for kit in &kits {
            if !kit.catalogued {
                continue;
            }
            let name = kit.info.name.clone();
            let cost = agent.cost_memo.cost(&name, &kit.specs, &counter).await;
            costs.insert(name.clone(), cost);
            if over {
                continue;
            }
            if cost > room {
                self.warn(Warning::toolkit_too_large(name, cost, room))
                    .await;
                continue;
            }
            catalogue.push(CatalogueEntry {
                name,
                tokens: cost,
                tools: kit
                    .info
                    .tools
                    .iter()
                    .map(|t| t.as_str().to_owned())
                    .collect(),
                guide: kit.info.guide.clone(),
            });
        }

        let store = LoadStore::new(
            Limits {
                max_loads: config.max_loads_per_turn,
                budget,
            },
            fixed,
            catalogue,
        );
        if let Some(run) = &self.skills {
            store.set_skills(run.loadable_names());
            run.attach_toolkits(Arc::clone(&store), config.loader_name.as_str());
        }

        // loaded at turn start: the restored ones, then the preloaded ones that are missing. A preload stays
        // when it does not fit, with the warning above (D180); a hidden or unregistered one never loads.
        let mut start: Vec<(ToolkitName, LoadVia)> = self
            .restored_toolkits
            .iter()
            .map(|name| (name.clone(), LoadVia::Restored))
            .collect();
        for name in &config.preload {
            if !start.iter().any(|(have, _)| have == name) {
                start.push((name.clone(), LoadVia::Preload));
            }
        }
        for (name, via) in start {
            let Some(tokens) = costs.get(&name).copied() else {
                continue;
            };
            if store.mark_loaded(&name, tokens) {
                obs::toolkit_loaded(&name, &via, tokens, budget);
                self.emitter
                    .emit(AgentEvent::ToolkitLoaded {
                        name,
                        call_id: None,
                        via,
                        tokens,
                        budget,
                    })
                    .await;
            }
        }

        // the loader is offered when a toolkit is catalogued and not loaded, or one is loaded (§3.7); a policy
        // that hides it leaves nothing loadable, and the loaded toolkits stay offered
        let enum_names = store.catalogued();
        let tool: Arc<dyn Tool<C>> = Arc::new(LoadToolkitTool::new(
            config.loader_name.clone(),
            Arc::clone(&store),
            Arc::new(agent.config.notices.clone()),
            Some(enum_names),
            agent.config.skills.tool_name.as_str(),
        ));
        if store.has_unloaded() || store.has_loaded() {
            let cx = self
                .cx
                .clone()
                .with_deadline(self.deadline)
                .with_model(self.info.clone());
            if agent.dispatcher.can_add_loader(&self.prepared, &tool, &cx) {
                agent.dispatcher.add_loader(&mut self.prepared, tool, &cx);
            } else {
                store.clear_catalogue();
            }
        }
        // set once; a second set cannot happen, the turn sets its toolkits up once
        let _ = self.tool_state.toolkits.set(Arc::clone(&store));
        self.toolkit_store = Some(store);
    }

    /// The window this turn's schema budget is measured against: the slot's own, when it reports one.
    #[allow(clippy::unused_self)]
    fn window_for_budget(&self) -> Option<u64> {
        budget::known_window(&self.slot)
    }

    /// The offered set of one step, in the append-only order (D179): the dispatcher computes the set, and the
    /// log keeps the order in which names first appeared, so each step's list has the previous one as a prefix.
    pub(super) fn offer_step(&mut self, cx: &crate::agent::TurnContext<C>) -> Offered<C> {
        let mut offered = self
            .agent
            .dispatcher
            .offer(&self.prepared, &self.active_skills(), cx);
        offered.specs = self.offer_log.apply(std::mem::take(&mut offered.specs));
        offered
    }

    /// Settles the toolkit loads of the step that ran: a load whose exchange ended as output takes effect from
    /// the next step, and is reported (S-M1, D175).
    pub(super) async fn record_toolkit_loads(&mut self, exchanges: &[ToolExchange]) {
        let Some(store) = self.toolkit_store.clone() else {
            return;
        };
        let settled = store.settle(|call_id| {
            exchanges.iter().any(|exchange| {
                exchange.call.id == call_id && matches!(exchange.result, ToolResult::Output { .. })
            })
        });
        let budget = self.toolkit_budget;
        for load in settled {
            obs::toolkit_loaded(&load.name, &LoadVia::Model, load.tokens, budget);
            self.emitter
                .emit(AgentEvent::ToolkitLoaded {
                    name: load.name,
                    call_id: Some(load.call_id),
                    via: LoadVia::Model,
                    tokens: load.tokens,
                    budget,
                })
                .await;
        }
    }
}

/// Runs the agent's turn-start hook with the session store's location (P-SEC-M2). The hook is the fs toolkit's
/// protection of the session files. An error from it means the protection is not in place; the fs tools then
/// refuse every write. With no hook (an agent with no fs toolkit) there is nothing to do.
///
/// Fails closed: a hook that errors never lets the turn go on as if protected. B4 writes the refusal; until then
/// the result is only reported to the caller.
pub(super) fn run_turn_start<C>(agent: &AgentInner<C>, location: Option<&Path>) -> bool {
    // STUB(0008): B4 turns an error into the refusal of every write and a warning.
    agent
        .turn_start
        .as_ref()
        .is_none_or(|hook| hook(location).is_ok())
}

/// Seeds the grants a sessionless run brings with `TurnInput::with_grants` (D244). They are held for this run
/// only and go through the same strict rules as every seed.
pub(super) fn import_run_grants<C>(agent: &AgentInner<C>, grants: Vec<Grant>) -> GrantImport {
    // STUB(0008): AP2 emits `Warning::GrantRefused` per refusal. Fail closed: every seed is refused.
    agent.grants.import_turn(&agent.policy, grants)
}

/// Restores the toolkits that were loaded when the session last ended a turn, and those the input names (§3.8,
/// OD-19). Returns the names that are loaded for this turn, in load order.
pub(super) fn restore_toolkits<C>(
    agent: &AgentInner<C>,
    snapshot: Vec<LoadedToolkit>,
    input: Vec<LoadedToolkit>,
) -> Vec<ToolkitName> {
    // STUB(0008): A3 restores from the snapshot, behind the live-grant rule of a gated toolkit. Fail closed:
    // nothing is restored.
    let _ = (agent, snapshot, input);
    Vec::new()
}
