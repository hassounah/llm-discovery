//! The three calls the turn setup makes for toolkits and grants (§3.8, D255, D244). Step 0 freezes where they are
//! called; A3, AP2 and B4 write the bodies. Each is inert until then and fails closed.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use super::Turn;
use crate::agent::{AgentInner, GrantsSource};
use crate::context::{PromptSection, SectionPriority};
use crate::dispatch::{Dispatcher, Offered};
use crate::event::{AgentEvent, Warning};
use crate::ids::ToolkitName;
use crate::obs;
use crate::policy::{Grant, GrantImport, GrantKey, SubjectAction};
use crate::session::MAX_RECORD_TOOLKITS;
use crate::skill::{self, LoadSkillTool, SkillLoadGate, SkillRun, ToolkitLink};
use crate::tool::{Tool, ToolExchange, ToolResult};
use crate::toolkit::budget::{self, SpecCounter};
use crate::toolkit::catalogue::{Catalogue, Tier};
use crate::toolkit::load::{CatalogueSource, FindToolsTool, MAX_ENUM_NAMES, find_tools_spec};
use crate::toolkit::load::{LoadToolkitTool, load_toolkit_spec};
use crate::toolkit::store::{CatalogueEntry, Limits, LoadStore};
use crate::toolkit::{CatalogueItem, CatalogueKind, SearchOffer, ToolkitInfo};
use crate::toolkit::{DormantReason, ToolkitDropReason, UnloadReason};
use crate::toolkit::{LoadVia, LoadedToolkit};

/// The name of the toolkits section of the prompt (D182).
const SECTION: &str = "toolkits";
/// The name of the section that holds the guides of the toolkits loaded at turn start.
const GUIDES_SECTION: &str = "toolkit-guides";

/// What `find_tools` and the toolkits section need of one catalogued toolkit.
struct ToolkitMeta {
    name: ToolkitName,
    description: String,
    tags: Vec<String>,
    tools: Vec<String>,
}

/// The turn's catalogue as it is now: the catalogued toolkits with their loaded flags, then the skills that
/// `load_skill` can still load. Hidden and narrowed toolkits and skills the fit dropped are not in it (C09).
fn catalogue_now(metas: &[ToolkitMeta], store: &LoadStore, skills: Option<&SkillRun>) -> Catalogue {
    let loaded = store.loaded();
    let mut items: Vec<CatalogueItem> = metas
        .iter()
        .map(|meta| {
            let mut item = CatalogueItem::new(
                CatalogueKind::Toolkit,
                meta.name.as_str(),
                &meta.description,
            );
            item.tags.clone_from(&meta.tags);
            item.tools.clone_from(&meta.tools);
            item.loaded = loaded.contains(&meta.name);
            item
        })
        .collect();
    if let Some(run) = skills {
        items.extend(run.loadable_items());
    }
    Catalogue::new(items)
}

impl<C: Send + Sync + 'static> Turn<C> {
    /// Sets the turn's toolkits up once, after the skills (§3.4, §3.9): costs every visible toolkit with the
    /// turn's counter, decides what is catalogued, loads the preloaded and restored ones, and adds `load_toolkit`
    /// when there is something to load or already loaded. An agent with no toolkit does nothing here (R01).
    pub(super) async fn setup_toolkits(&mut self) {
        let mut saved = std::mem::take(&mut self.saved_toolkits);
        let no_toolkits = self.prepared.toolkits.is_empty();
        // an agent with skills only gets `find_tools` when its app asked for it with `SearchOffer::Always` (C05)
        let skills_search = no_toolkits
            && self.agent.config.toolkits.search == SearchOffer::Always
            && self.skills.as_ref().is_some_and(|run| run.has_loadable());
        if no_toolkits {
            // nothing is registered, so whatever was saved is gone; only then is a snapshot written (R04)
            for entry in &saved {
                self.drop_saved(&entry.name, ToolkitDropReason::Unregistered)
                    .await;
            }
            self.carry.recorded = !saved.is_empty();
            // dropped above; the restore below must not drop (and warn about) them a second time
            saved.clear();
            if !skills_search {
                return;
            }
        } else {
            self.carry.recorded = true;
        }
        let only = self.toolkit_override.clone();
        let allowed = |name: &ToolkitName| only.as_ref().is_none_or(|list| list.contains(name));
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
        // the loader as it will be offered, with its enum: the names of every toolkit the policy lets through
        // are the most it can list, so the cost is never short
        let mut possible: Vec<ToolkitName> = self
            .prepared
            .toolkits
            .iter()
            .filter(|kit| kit.catalogued)
            .map(|kit| kit.info.name.clone())
            .collect();
        // above the enum cap the loader may still be offered with an enum when some toolkits are left out of the
        // catalogue (too large, narrowed): the 16 longest names are the most such an enum can cost
        if possible.len() > MAX_ENUM_NAMES {
            possible.sort_by_key(|name| std::cmp::Reverse(name.as_str().len()));
            possible.truncate(MAX_ENUM_NAMES);
        }
        fixed = fixed.saturating_add(
            counter
                .count(&load_toolkit_spec(&config.loader_name, Some(&possible)))
                .await,
        );
        // `find_tools` may be offered (or appended after a fit): its spec is room no toolkit may take (UX-H5)
        if config.search != SearchOffer::Never {
            fixed =
                fixed.saturating_add(counter.count(&find_tools_spec(&config.search_name)).await);
        }
        // the skill loader that a fall-back adds later is counted from the start
        if let Some(run) = &self.skills
            && !self
                .prepared
                .specs
                .iter()
                .any(|spec| spec.name == agent.config.skills.tool_name.as_str())
        {
            let skill_loader =
                LoadSkillTool::new(agent.config.skills.tool_name.clone(), Arc::clone(run));
            fixed = fixed.saturating_add(counter.count(&Tool::<C>::spec(&skill_loader)).await);
        }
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
            // a toolkit the run is narrowed away from is neither catalogued nor loadable (it can only narrow)
            if !kit.catalogued || !allowed(&kit.info.name) {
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
                gated: kit.info.load_approval,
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
        // loaded at turn start: the restored ones, then the preloaded ones that are missing. A preload stays
        // when it does not fit, with the warning above (D180); a hidden or unregistered one never loads.
        let live = self
            .restore_saved(saved, &costs, fixed, budget, over, only.as_deref())
            .await;
        let mut start: Vec<(ToolkitName, LoadVia)> = live
            .iter()
            .map(|entry| (entry.name.clone(), LoadVia::Restored))
            .collect();
        for name in &config.preload {
            if !start.iter().any(|(have, _)| have == name) {
                start.push((name.clone(), LoadVia::Preload));
            }
        }
        for (name, via) in start {
            let Some(tokens) = costs.get(&name).copied() else {
                // a restored entry with no cost is not offered: say so (a preload of it is the app's own list)
                if matches!(via, LoadVia::Restored) {
                    self.drop_saved(&name, ToolkitDropReason::Hidden).await;
                }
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

        // what `find_tools` and the section read: the visible, catalogued toolkits and the loadable skills
        let metas: Arc<Vec<ToolkitMeta>> = Arc::new(
            kits.iter()
                .filter(|kit| store.is_catalogued(kit.info.name.as_str()))
                .map(|kit| ToolkitMeta {
                    name: kit.info.name.clone(),
                    description: kit.info.description.clone(),
                    tags: kit.info.tags.clone(),
                    tools: kit
                        .info
                        .tools
                        .iter()
                        .map(|t| t.as_str().to_owned())
                        .collect(),
                })
                .collect(),
        );
        let source: CatalogueSource = {
            let (metas, store, skills) =
                (Arc::clone(&metas), Arc::clone(&store), self.skills.clone());
            Arc::new(move || catalogue_now(&metas, &store, skills.as_deref()))
        };
        let cx = self
            .cx
            .clone()
            .with_deadline(self.deadline)
            .with_model(self.info.clone());
        // what a skill's load may bring (D185): the toolkit that owns each tool, and the policy's say on it
        if let Some(run) = &self.skills {
            let owners: HashMap<String, ToolkitInfo> = kits
                .iter()
                .filter(|kit| store.is_catalogued(kit.info.name.as_str()))
                .flat_map(|kit| {
                    kit.info
                        .tools
                        .iter()
                        .map(|tool| (tool.as_str().to_owned(), kit.info.clone()))
                })
                .collect();
            // the decision reads the context of the step that runs (kept by `step`), so it sees the toolkits loaded
            // earlier in the turn; the context of the turn's setup stands in until the first step sets one
            let (dispatcher, setup_cx) = (Arc::clone(&agent.dispatcher), cx.clone());
            let step_cx = Arc::clone(&self.skill_gate_cx);
            let gate: SkillLoadGate = Arc::new(move |skill, trust, info| {
                let current = step_cx
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                Dispatcher::load_for_skill(
                    &*dispatcher,
                    skill,
                    trust,
                    info,
                    current.as_ref().unwrap_or(&setup_cx),
                )
            });
            run.attach_toolkits(ToolkitLink::new(
                Arc::clone(&store),
                config.loader_name.as_str(),
                owners,
                gate,
            ));
        }
        let finder = FindToolsTool::<C>::new(
            config.search_name.clone(),
            Arc::clone(&source),
            agent.catalogue_search.clone(),
            config.loader_name.as_str(),
            agent.config.skills.tool_name.as_str(),
            Arc::new(agent.config.notices.clone()),
            config.effective_search_results() as usize,
            config.max_searches_per_turn,
        );
        self.find_warnings = Some(finder.warnings());
        let finder: Arc<dyn Tool<C>> = Arc::new(finder);
        // the policy may hide `find_tools`, or its name may be taken: the section then never promises it
        let find_possible = config.search != SearchOffer::Never
            && agent
                .dispatcher
                .can_add_loader(&self.prepared, &finder, &cx);

        // the toolkits section, once, at the first tier that fits `catalogue_budget` (§3.10)
        let catalogue = source();
        let search_text = config.search_name.as_str();
        let mut tier = Tier::Full;
        let mut section = String::new();
        for candidate in Tier::ALL {
            tier = candidate;
            let wording =
                find_possible && (config.search == SearchOffer::Always || tier != Tier::Full);
            section = catalogue.render(tier, config.loader_name.as_str(), search_text, wording);
            if counter.count_text(&section).await <= config.catalogue_budget {
                break;
            }
        }
        let find_offered = find_possible
            && match config.search {
                SearchOffer::Always => !catalogue.is_empty(),
                _ => catalogue.has_toolkits() && tier != Tier::Full,
            };

        // the loader is offered when a toolkit is catalogued and not loaded, or one is loaded (§3.7); a policy
        // that hides it leaves nothing loadable, and the loaded toolkits stay offered. The name list is an `enum`
        // at tiers 1 and 2 only (D271).
        let enum_names = (tier != Tier::Count).then(|| store.catalogued());
        let mut loader = LoadToolkitTool::new(
            config.loader_name.clone(),
            Arc::clone(&store),
            Arc::new(agent.config.notices.clone()),
            enum_names,
            agent.config.skills.tool_name.as_str(),
        );
        if find_offered {
            loader = loader.with_search_tool(config.search_name.as_str());
        }
        if let Some(run) = &self.skills {
            // read live at the call: a skill the fit dropped later is not found, as `load_skill` says (D71)
            let run = Arc::clone(run);
            loader = loader.with_skill_lookup(Arc::new(move |name| run.is_loadable(name)));
        }
        let tool: Arc<dyn Tool<C>> = Arc::new(loader);
        let mut loader_added = false;
        if store.has_unloaded() || store.has_loaded() {
            if agent.dispatcher.can_add_loader(&self.prepared, &tool, &cx) {
                agent.dispatcher.add_loader(&mut self.prepared, tool, &cx);
                loader_added = true;
            } else {
                store.clear_catalogue();
            }
        }
        // what is left to find now: a hidden loader has cleared the toolkits, so only skills may remain
        let left = source();
        let find_now = find_possible
            && match config.search {
                SearchOffer::Always => !left.is_empty(),
                _ => left.has_toolkits() && tier != Tier::Full,
            };
        if find_now {
            agent
                .dispatcher
                .add_loader(&mut self.prepared, Arc::clone(&finder), &cx);
            self.find_added = true;
        }
        // a fit that drops the section appends the finder later, but never advertises an unoffered loader
        self.find_tool =
            (find_possible && !left.is_empty() && (loader_added || !left.has_toolkits()))
                .then_some(finder);

        // the prompt: the toolkits section, then the guides of what is loaded now, before the skills section
        let mut added = Vec::new();
        if loader_added && !section.is_empty() {
            added.push(PromptSection::text(
                SECTION,
                config.catalogue_priority,
                section,
            ));
        }
        let guides: Vec<String> = store
            .loaded()
            .iter()
            .filter_map(|name| {
                let guide = kits
                    .iter()
                    .find(|kit| kit.info.name == *name)?
                    .info
                    .guide
                    .as_ref()?;
                Some(format!("## Using toolkit {name}\n{guide}"))
            })
            .collect();
        if !guides.is_empty() {
            added.push(PromptSection::text(
                GUIDES_SECTION,
                SectionPriority::High,
                guides.join("\n\n"),
            ));
        }
        if !added.is_empty() {
            let at = self
                .sections
                .iter()
                .position(|s| s.name == skill::CATALOGUE_SECTION)
                .unwrap_or(self.sections.len());
            self.sections.splice(at..at, added);
            self.refresh_system();
        }
        // set once; a second set cannot happen, the turn sets its toolkits up once
        let _ = self.tool_state.toolkits.set(Arc::clone(&store));
        self.toolkit_store = Some(store);
    }

    /// After a fit that dropped the toolkits section, `find_tools` is offered from the next step when it was not
    /// already: an append to the tool list, so the prompt-cache prefix holds, and the system message is the one
    /// rendered at turn start (§3.10, BE-L4, L08).
    pub(super) fn apply_fit_to_toolkits(&mut self, dropped: &[String]) {
        if self.find_added || !dropped.iter().any(|name| name == SECTION) {
            return;
        }
        let Some(finder) = self.find_tool.clone() else {
            return;
        };
        let agent = Arc::clone(&self.agent);
        let cx = self
            .cx
            .clone()
            .with_deadline(self.deadline)
            .with_model(self.info.clone());
        if agent
            .dispatcher
            .can_add_loader(&self.prepared, &finder, &cx)
        {
            agent.dispatcher.add_loader(&mut self.prepared, finder, &cx);
            self.find_added = true;
        }
    }

    /// Reports the warnings the searches of the step that ran have raised.
    async fn drain_search_warnings(&self) {
        let Some(shared) = &self.find_warnings else {
            return;
        };
        let taken: Vec<Warning> = std::mem::take(
            &mut *shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for warning in taken {
            self.warn(warning).await;
        }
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
        self.drain_search_warnings().await;
        let settled = store.settle(|call_id| {
            exchanges.iter().any(|exchange| {
                exchange.call.id == call_id && matches!(exchange.result, ToolResult::Output { .. })
            })
        });
        let budget = self.toolkit_budget;
        for load in settled {
            let via = load
                .skill
                .map_or(LoadVia::Model, |skill| LoadVia::Skill { skill });
            obs::toolkit_loaded(&load.name, &via, load.tokens, budget);
            self.emitter
                .emit(AgentEvent::ToolkitLoaded {
                    name: load.name,
                    call_id: Some(load.call_id),
                    via,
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
/// Fails closed: a hook that errors never lets the turn go on as if protected (the access refuses every write).
///
/// `bound` is `None` for a run with no session: there is no store to protect, so the hook is not called (it would
/// warn that a store is unprotected). `Some(location)` is the bound session's store location, itself `None` for a
/// store with none.
pub(super) async fn run_turn_start<C>(agent: &AgentInner<C>, bound: Option<Option<&Path>>) -> bool {
    call_turn_start(&agent.turn_start, bound).await
}

/// The body of [`run_turn_start`], on the hooks alone. Every hook runs (one failing does not skip the next), each
/// on a blocking thread because the fs protection does file I/O; a hook that panics (a join error) counts as a
/// failure. The result is `false` when any of them failed.
async fn call_turn_start(
    hooks: &[crate::agent::TurnStartHook],
    bound: Option<Option<&Path>>,
) -> bool {
    let Some(location) = bound else {
        return true;
    };
    let mut all_ok = true;
    for hook in hooks {
        let hook = Arc::clone(hook);
        let location = location.map(Path::to_path_buf);
        let done = tokio::task::spawn_blocking(move || hook(location.as_deref())).await;
        all_ok &= matches!(done, Ok(Ok(())));
    }
    all_ok
}

/// Seeds the grants a sessionless run brings with `TurnInput::with_grants` (D244). They are held for this run
/// only and go through the same strict rules as every seed.
pub(super) fn import_run_grants<C>(agent: &AgentInner<C>, grants: Vec<Grant>) -> GrantImport {
    agent.grants.import_turn(&agent.policy, grants)
}

impl<C: Send + Sync + 'static> Turn<C> {
    /// What `TurnContext::grants()` reads: the live grants of this turn, the session and the agent, read again at
    /// every call, so a grant recorded earlier in the step is seen by the next policy check (D222).
    pub(super) fn grants_source(&self) -> GrantsSource {
        let agent = Arc::clone(&self.agent);
        let state = Arc::clone(&self.tool_state);
        Arc::new(move || {
            agent
                .grants
                .live_view(state.session.get(), Some(&state.turn_grants))
        })
    }

    /// Holds the seeds of this run in the turn's own cell, whatever their scope (Once too; a Once seed never
    /// shows in the `GrantsView`), and warns once per refusal. The warning names the field, never the key.
    pub(super) async fn hold_run_seeds(&self, grants: Vec<Grant>) {
        if grants.is_empty() {
            return;
        }
        let imported = import_run_grants(&self.agent, grants);
        obs::grant_imported(imported.accepted.len(), imported.refused.len());
        for refused in &imported.refused {
            self.warn(Warning::grant_refused(&refused.reason.to_string()))
                .await;
        }
        for grant in imported.accepted {
            // the import already enforced the caps, so nothing is dropped here
            let _ = self
                .agent
                .grants
                .hold_turn(&self.tool_state.turn_grants, grant);
        }
    }
}

/// What the restore leaves for the turn-end snapshot (§3.8).
#[derive(Debug, Default)]
pub(super) struct Carry {
    /// The idle counters of the entries that were restored live: they age at the end of the turn unless used.
    idle: HashMap<ToolkitName, u32>,
    /// Entries kept but not offered this turn (narrowed, or over the budget), in their saved order. Written back
    /// unchanged, after the live ones.
    dormant: Vec<LoadedToolkit>,
    /// The preloaded names: never evicted and not counted against the cap.
    preload: Vec<ToolkitName>,
    /// Whether a snapshot is written: the agent has toolkits, or something saved had to be dropped.
    pub(super) recorded: bool,
}

/// The snapshot or the seed as the turn keeps it: the first entry of each name, at most the record's cap.
pub(super) fn saved_set(list: Vec<LoadedToolkit>) -> Vec<LoadedToolkit> {
    let mut kept: Vec<LoadedToolkit> = Vec::new();
    for entry in list {
        if kept.len() >= MAX_RECORD_TOOLKITS {
            break;
        }
        if kept.iter().all(|seen| seen.name != entry.name) {
            kept.push(entry);
        }
    }
    kept
}

/// Evicts to the cap (D178): while more than `max` live entries that are not preloaded remain, the one with the
/// largest `idle_turns` goes, and a tie takes the earliest loaded. Survivors keep their order. Returns the names
/// evicted.
pub(super) fn evict_to_cap(
    entries: &mut Vec<LoadedToolkit>,
    preload: &[ToolkitName],
    max: usize,
) -> Vec<ToolkitName> {
    let mut evicted = Vec::new();
    loop {
        let counted = entries
            .iter()
            .filter(|entry| !preload.contains(&entry.name))
            .count();
        if counted <= max {
            return evicted;
        }
        let mut victim: Option<usize> = None;
        for (at, entry) in entries.iter().enumerate() {
            if preload.contains(&entry.name) {
                continue;
            }
            if victim.is_none_or(|best| entry.idle_turns > entries[best].idle_turns) {
                victim = Some(at);
            }
        }
        match victim {
            Some(at) => evicted.push(entries.remove(at).name),
            None => return evicted,
        }
    }
}

/// What the restore decides about one saved entry.
enum Verdict {
    Live,
    Drop(ToolkitDropReason),
    Dormant,
}

impl<C: Send + Sync + 'static> Turn<C> {
    async fn drop_saved(&self, name: &ToolkitName, reason: ToolkitDropReason) {
        obs::toolkit_dropped(name, reason);
        self.warn(Warning::toolkit_dropped(name.clone(), reason))
            .await;
    }

    /// Restores what was saved (§3.8, §3.8a): drops what is no longer registered, hidden, or gated with no live
    /// grant; sets the narrowed ones dormant; evicts to the cap; sets what does not fit the budget dormant.
    /// Returns the live entries in load order; the dormant ones and the idle counters go into `carry`.
    async fn restore_saved(
        &mut self,
        saved: Vec<LoadedToolkit>,
        costs: &HashMap<ToolkitName, u64>,
        fixed: u64,
        budget: u64,
        over: bool,
        only: Option<&[ToolkitName]>,
    ) -> Vec<LoadedToolkit> {
        let agent = Arc::clone(&self.agent);
        let config = &agent.config.toolkits;
        self.carry.preload.clone_from(&config.preload);
        if saved.is_empty() {
            return Vec::new();
        }
        let view = agent.grants.live_view(
            self.tool_state.session.get(),
            Some(&self.tool_state.turn_grants),
        );
        let decided: Vec<(LoadedToolkit, Verdict)> = saved
            .into_iter()
            .map(|entry| {
                let verdict = match self
                    .prepared
                    .toolkits
                    .iter()
                    .find(|kit| kit.info.name == entry.name)
                {
                    None => Verdict::Drop(ToolkitDropReason::Unregistered),
                    Some(kit) if !kit.catalogued || kit.specs.is_empty() => {
                        Verdict::Drop(ToolkitDropReason::Hidden)
                    }
                    Some(kit)
                        if kit.info.load_approval
                            && view
                                .find(&GrantKey::toolkit(&entry.name), SubjectAction::Other)
                                .is_none() =>
                    {
                        Verdict::Drop(ToolkitDropReason::NeedsApproval)
                    }
                    Some(_) if only.is_some_and(|list| !list.contains(&entry.name)) => {
                        Verdict::Dormant
                    }
                    Some(_) => Verdict::Live,
                };
                (entry, verdict)
            })
            .collect();
        let mut live: Vec<LoadedToolkit> = Vec::new();
        for (entry, verdict) in decided {
            match verdict {
                Verdict::Drop(reason) => self.drop_saved(&entry.name, reason).await,
                Verdict::Dormant => {
                    self.warn(Warning::toolkit_dormant(
                        entry.name.clone(),
                        DormantReason::Narrowed,
                    ))
                    .await;
                    self.carry.dormant.push(entry);
                }
                Verdict::Live => live.push(entry),
            }
        }
        // the cap, counting live entries only
        let evicted = evict_to_cap(&mut live, &config.preload, config.max_loaded as usize);
        self.report_evicted(evicted).await;
        // the budget: what does not fit goes dormant, the most idle first; preloads stay (with the warning)
        let cost_of = |name: &ToolkitName| costs.get(name).copied().unwrap_or(0);
        let mut total = live
            .iter()
            .fold(fixed, |sum, entry| sum.saturating_add(cost_of(&entry.name)));
        while over || total > budget {
            let mut victim: Option<usize> = None;
            for (at, entry) in live.iter().enumerate() {
                if config.preload.contains(&entry.name) {
                    continue;
                }
                // a tie takes the earliest loaded, as the cap does (D178)
                if victim.is_none_or(|best| entry.idle_turns > live[best].idle_turns) {
                    victim = Some(at);
                }
            }
            let Some(at) = victim else { break };
            let entry = live.remove(at);
            total = total.saturating_sub(cost_of(&entry.name));
            self.warn(Warning::toolkit_dormant(
                entry.name.clone(),
                DormantReason::OverBudget,
            ))
            .await;
            // dormant entries keep their saved order
            self.carry.dormant.push(entry);
        }
        for entry in &live {
            self.carry.idle.insert(entry.name.clone(), entry.idle_turns);
        }
        live
    }

    async fn report_evicted(&self, evicted: Vec<ToolkitName>) {
        if evicted.is_empty() {
            return;
        }
        for name in &evicted {
            obs::toolkit_evicted(name, UnloadReason::Evicted);
        }
        self.emitter
            .emit(AgentEvent::ToolkitsUnloaded {
                names: evicted,
                reason: UnloadReason::Evicted,
            })
            .await;
    }

    /// Ages the loaded set and evicts to the cap, once the turn is over and before `turn_end` is written (D178).
    /// A toolkit loaded in this turn, or one of whose tools had an admitted call, is idle 0; every other live
    /// one gets one more. The dormant entries are written after the live ones unchanged (BE-M5, D261).
    pub(super) async fn close_toolkits(&mut self) {
        // a search that ran in a step that was cancelled or failed has not been reported yet
        self.drain_search_warnings().await;
        if !self.carry.recorded {
            return;
        }
        let mut entries: Vec<LoadedToolkit> = Vec::new();
        if let Some(store) = self.toolkit_store.clone() {
            let used = store.used();
            entries = store
                .loaded()
                .into_iter()
                .map(|name| {
                    let idle_turns = match self.carry.idle.get(&name) {
                        Some(before) if !used.contains(&name) => before.saturating_add(1),
                        _ => 0,
                    };
                    LoadedToolkit { name, idle_turns }
                })
                .collect();
            let max = self.agent.config.toolkits.max_loaded as usize;
            let evicted = evict_to_cap(&mut entries, &self.carry.preload, max);
            self.report_evicted(evicted).await;
        }
        for dormant in &self.carry.dormant {
            // a dormant name the model loaded anyway is live now
            if entries.iter().all(|live| live.name != dormant.name) {
                // a dormant entry is written back unchanged and does not age (D261)
                entries.push(dormant.clone());
            }
        }
        // the record keeps at most 64 names, the live ones first
        entries.truncate(MAX_RECORD_TOOLKITS);
        self.final_toolkits = Some(entries);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(text: &str) -> ToolkitName {
        ToolkitName::new(text).unwrap()
    }

    fn entry(text: &str, idle: u32) -> LoadedToolkit {
        let mut one = LoadedToolkit::new(name(text));
        one.idle_turns = idle;
        one
    }

    fn names(list: &[LoadedToolkit]) -> Vec<String> {
        list.iter().map(|e| e.name.to_string()).collect()
    }

    #[cfg(feature = "file-store")]
    async fn drain_events(mut run: crate::run::AgentRun) -> Vec<AgentEvent> {
        let mut events = Vec::new();
        while let Some(event) = run.next().await {
            events.push(event);
        }
        events
    }

    mod rows {
        use super::*;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicU32, Ordering};

        #[cfg(feature = "file-store")]
        use llm_discovery_client::mock::MockChatModel;
        #[cfg(feature = "file-store")]
        use llm_discovery_client::{AiMessage, ChatResponse, FinishReason};

        #[cfg(feature = "file-store")]
        use crate::outcome::UsageTotals;
        #[cfg(feature = "file-store")]
        use crate::session::{HistoryStore, NewRecord, Session};
        #[cfg(feature = "file-store")]
        use crate::testing::tool_named;
        #[cfg(feature = "file-store")]
        use crate::toolkit::{Toolkit, ToolkitConfig};
        #[cfg(feature = "file-store")]
        use crate::{Agent, AgentConfig, AgentEvent, FileStore, ModelPool};

        /// B4 (lead): a run with no session never calls the turn-start hook, so it cannot warn that a store is
        /// unprotected; a bound session calls it with its location (itself `None` for a store with none).
        #[tokio::test]
        async fn s19_a_sessionless_run_skips_the_turn_start_hook() {
            let calls = Arc::new(AtomicU32::new(0));
            let seen = calls.clone();
            let hook: crate::agent::TurnStartHook = Arc::new(move |_| {
                seen.fetch_add(1, Ordering::Relaxed);
                Ok(())
            });
            let hooks = [hook];
            assert!(call_turn_start(&hooks, None).await);
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            assert!(call_turn_start(&hooks, Some(None)).await);
            assert!(call_turn_start(&hooks, Some(Some(Path::new("/s")))).await);
            assert_eq!(calls.load(Ordering::Relaxed), 2);
            assert!(call_turn_start(&[], Some(None)).await);
            // a failing hook is reported, and does not stop the next one from running
            let failing: crate::agent::TurnStartHook =
                Arc::new(|_| Err(crate::agent::FsProtectError("no")));
            let both = [failing, hooks[0].clone()];
            assert!(!call_turn_start(&both, Some(None)).await);
            assert_eq!(calls.load(Ordering::Relaxed), 3);
            // a hook that panics is a failure too, and the turn survives it
            let panicking: crate::agent::TurnStartHook = Arc::new(|_| panic!("hook"));
            assert!(!call_turn_start(&[panicking], Some(None)).await);
            // the hook gets the location it was called with, on a blocking thread
            let seen_path = Arc::new(Mutex::new(None));
            let slot = seen_path.clone();
            let recording: crate::agent::TurnStartHook = Arc::new(move |path| {
                *slot.lock().unwrap() = path.map(Path::to_path_buf);
                Ok(())
            });
            assert!(call_turn_start(&[recording], Some(Some(Path::new("/store")))).await);
            assert_eq!(
                seen_path.lock().unwrap().as_deref(),
                Some(Path::new("/store"))
            );
        }

        /// S09: equal `idle_turns`: the earliest loaded is evicted.
        #[test]
        fn s09_a_tie_evicts_the_earliest_loaded() {
            let mut live = vec![entry("a", 2), entry("b", 2), entry("c", 1)];
            let gone = evict_to_cap(&mut live, &[], 2);
            assert_eq!(gone, vec![name("a")]);
            assert_eq!(names(&live), ["b", "c"]);
            // the largest count goes first, whatever the order
            let mut live = vec![entry("a", 1), entry("b", 5), entry("c", 5)];
            assert_eq!(evict_to_cap(&mut live, &[], 1), vec![name("b"), name("c")]);
            assert_eq!(names(&live), ["a"]);
        }

        /// S10: a preload is never evicted and is not counted in the cap.
        #[test]
        fn s10_a_preload_is_never_evicted_and_not_counted() {
            let preload = [name("p")];
            let mut live = vec![entry("p", 99), entry("a", 0), entry("b", 1)];
            let gone = evict_to_cap(&mut live, &preload, 2);
            assert!(gone.is_empty(), "p is outside the count: {gone:?}");
            let gone = evict_to_cap(&mut live, &preload, 1);
            assert_eq!(gone, vec![name("b")]);
            assert_eq!(names(&live), ["p", "a"]);
            let gone = evict_to_cap(&mut live, &preload, 0);
            assert_eq!(gone, vec![name("a")]);
            assert_eq!(names(&live), ["p"]);
        }

        /// S18 (turn end): a `turn_end` whose snapshot would pass the record cap is written without it, with
        /// `SnapshotDropped`; the turn does not fail, and the next restore uses the snapshot before it.
        #[cfg(feature = "file-store")]
        #[tokio::test]
        async fn s18_a_snapshot_over_the_cap_is_dropped_and_the_turn_goes_on() {
            let long = |n: usize| format!("toolkit_with_a_long_name_{n:02}");
            let dir = tempfile::tempdir().unwrap();
            let id = crate::ids::SessionId::new("s18").unwrap();
            let big = FileStore::builder(dir.path().join("sessions"))
                .build()
                .unwrap();
            let saved: Vec<LoadedToolkit> = (0..12).map(|n| entry(&long(n), 0)).collect();
            big.append(
                &id,
                NewRecord::turn_end(
                    crate::ids::TurnId::generate(),
                    crate::StopReason::Completed,
                    UsageTotals::default(),
                )
                .with_toolkits(saved),
            )
            .await
            .unwrap();
            let small: Arc<dyn HistoryStore> = Arc::new(
                FileStore::builder(dir.path().join("sessions"))
                    .record_cap(700)
                    .build()
                    .unwrap(),
            );
            let session = Session::open(small, id.clone()).await.unwrap().session;
            let pool = ModelPool::builder()
                .model_with(
                    Arc::new(
                        MockChatModel::new("m")
                            .reply(ChatResponse::new(AiMessage::new("one"), FinishReason::Stop))
                            .reply(ChatResponse::new(AiMessage::new("two"), FinishReason::Stop)),
                    ),
                    None,
                    crate::SlotOptions::new().with_window(100_000),
                )
                .build()
                .unwrap();
            let mut builder = Agent::builder(pool).config(
                AgentConfig::new().with_toolkits(
                    ToolkitConfig::new()
                        .with_schema_budget(1_000_000)
                        .with_max_loaded(20),
                ),
            );
            for n in 0..12 {
                builder = builder.toolkit(
                    Toolkit::<()>::named(&long(n), "A toolkit")
                        .unwrap()
                        .tool(tool_named(&format!("tool_{n}"))),
                );
            }
            let agent = builder.build().unwrap();
            let events = drain_events(agent.chat(&session, "go")).await;
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, AgentEvent::Warning(Warning::SnapshotDropped { .. }))),
                "{events:?}"
            );
            assert!(
                events.iter().any(|e| matches!(e, AgentEvent::Finished(_))),
                "the turn does not fail"
            );
            // the written turn_end has no snapshot, so the next restore uses the one before it
            let events = drain_events(agent.chat(&session, "again")).await;
            let restored = events
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        AgentEvent::ToolkitLoaded {
                            via: LoadVia::Restored,
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(restored, 12);
        }

        /// The saved set keeps the first entry of each name and at most the record's cap.
        #[test]
        fn saved_set_dedupes_and_caps() {
            let many: Vec<LoadedToolkit> = (0..80).map(|n| entry(&format!("k{n}"), 0)).collect();
            assert_eq!(saved_set(many).len(), MAX_RECORD_TOOLKITS);
            let kept = saved_set(vec![entry("a", 1), entry("a", 9), entry("b", 0)]);
            assert_eq!(
                kept.iter().map(|e| e.idle_turns).collect::<Vec<_>>(),
                [1, 0]
            );
        }
    }
}
