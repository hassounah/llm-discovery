//! The built-in `load_skill` tool (D71) and the state a run keeps about its skills: what can be loaded, what is
//! active, and what was loaded in this turn.
//!
//! The loader is a library-written `Tool`, so it runs through the dispatcher like any other: `ToolPolicy` can hide
//! it, its calls are counted, and its result is a tool message. What is special is only what it knows: the run's
//! loadable set, and the activation it records for the next step (D72).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use llm_discovery::sanitize_multiline;
use llm_discovery_client::{ToolCall, ToolOutput, ToolSpec};
use serde::Deserialize;
use serde_json::json;

use super::{ListedSkill, MAX_SKILL_BYTES, Skill, SkillName, SkillTrust};
use crate::config::{Notices, OutputCap};
use crate::dispatch::{ActiveSkill, ActiveSkills};
use crate::error::echo;
use crate::fence::fence;
use crate::ids::{BoxFuture, ToolName, ToolkitName};
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits};
use crate::toolkit::load::skill_toolkit_hint;
use crate::toolkit::store::{LoadStore, SkillLoad};
use crate::toolkit::{CatalogueItem, CatalogueKind, ToolkitInfo};

/// The text for a name that cannot be loaded. The same for a skill that is hidden, dropped or not there, so the
/// model cannot tell which skills exist (D71, outcome 13).
fn not_found(name: &str) -> String {
    format!(
        "skill '{}' not found; check the skills catalogue",
        echo(name)
    )
}

/// The text for a skill that is already loaded in this turn.
const ALREADY_LOADED: &str = "already loaded above";

/// The text for arguments that are not a skill name. Fixed, so nothing the model sent is echoed.
const INVALID_NAME: &str =
    "expected {\"name\": \"<skill-name>\"} with a name from the skills catalogue";

/// The room above `MAX_SKILL_BYTES` for the fence an untrusted body is wrapped in, so the closing tag is never
/// the part that is cut.
const FENCE_SLACK: usize = 2048;

/// The room above that for the toolkit hint lines after a body (about 130 bytes each), so a body near its limit
/// does not push the hints over the output cap.
const HINT_SLACK: usize = 4096;

/// One skill body that `load_skill` handed out in a step: the loop turns it into `SkillLoaded`, marks the tool
/// message's origin and writes `skill: Some(name)` on its record.
#[derive(Debug, Clone)]
pub(crate) struct Loaded {
    pub(crate) name: SkillName,
    pub(crate) call_id: String,
    /// The body was in the history of an earlier turn (now a stub, or still there).
    pub(crate) reload: bool,
    pub(crate) trust: SkillTrust,
}

#[derive(Default)]
struct State {
    /// What `load_skill` may load: the run's catalogue (D68, D69).
    loadable: BTreeMap<SkillName, ListedSkill>,
    /// The skills whose tools are unlocked: the trusted always-loaded ones, then the loaded ones, in load order.
    active: Vec<ActiveSkill>,
    /// Loaded in this turn, in load order.
    loaded: Vec<SkillName>,
    /// Loads of the step that ran, until the loop settles them.
    pending: Vec<(Loaded, Arc<Skill>)>,
    /// The loader cannot be offered this turn (the policy hides it, or its name is taken): nothing is loadable.
    no_loader: bool,
    /// The loader tool has been added to the turn's tools.
    loader_added: bool,
    /// The turn's toolkits: the redirect on a toolkit's name, and the loads a skill brings (D185).
    toolkits: Option<ToolkitLink>,
}

/// Whether the policy lets a skill load a toolkit (`ToolPolicy::load_for_skill`, panics counted as no).
pub(crate) type SkillLoadGate = Arc<dyn Fn(&Skill, SkillTrust, &ToolkitInfo) -> bool + Send + Sync>;

/// What a run's skills know of the turn's toolkits.
#[derive(Clone)]
pub(crate) struct ToolkitLink {
    store: Arc<LoadStore>,
    /// The toolkit loader's name, for the redirect and the hint line.
    loader: String,
    /// The visible, catalogued toolkit that owns each tool name.
    owners: Arc<HashMap<String, ToolkitInfo>>,
    gate: SkillLoadGate,
}

impl ToolkitLink {
    pub(crate) fn new(
        store: Arc<LoadStore>,
        loader: &str,
        owners: HashMap<String, ToolkitInfo>,
        gate: SkillLoadGate,
    ) -> Self {
        Self {
            store,
            loader: loader.to_owned(),
            owners: Arc::new(owners),
            gate,
        }
    }
}

/// What one run knows about its skills. Shared between the loop and the loader tool.
pub(crate) struct SkillRun {
    state: Mutex<State>,
    /// Skills whose body is in the history of an earlier turn.
    earlier: BTreeSet<SkillName>,
    notices: Arc<Notices>,
}

impl SkillRun {
    /// A run over `catalogue` (loadable) and `always` (trusted, always-loaded, active from step 0).
    pub(crate) fn new(
        catalogue: Vec<ListedSkill>,
        always: Vec<ListedSkill>,
        earlier: BTreeSet<SkillName>,
        notices: Arc<Notices>,
    ) -> Arc<Self> {
        let state = State {
            loadable: catalogue
                .into_iter()
                .map(|listed| (listed.skill.name.clone(), listed))
                .collect(),
            active: always
                .into_iter()
                .map(|listed| ActiveSkill {
                    skill: listed.skill,
                    trust: listed.trust,
                })
                .collect(),
            ..State::default()
        };
        Arc::new(Self {
            state: Mutex::new(state),
            earlier,
            notices,
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The loader cannot be offered this turn, so the model could not load a listed skill: nothing is loadable
    /// from now on, and a body the fit drops is not given a catalogue entry (4.6b re-review M1).
    pub(crate) fn without_loader(&self) {
        let mut state = self.lock();
        state.no_loader = true;
        state.loadable.clear();
    }

    /// Records that the loader tool was added to the turn's tools.
    pub(crate) fn mark_loader_added(&self) {
        self.lock().loader_added = true;
    }

    /// Whether the loader tool was added to the turn's tools.
    pub(crate) fn loader_added(&self) -> bool {
        self.lock().loader_added
    }

    /// Whether the loader can be offered this turn.
    pub(crate) fn has_loader(&self) -> bool {
        !self.lock().no_loader
    }

    /// Whether `load_skill` can load `name` now, for the toolkit loader's redirect.
    pub(crate) fn is_loadable(&self, name: &str) -> bool {
        self.lock()
            .loadable
            .keys()
            .any(|skill| skill.as_str() == name)
    }

    /// Lets `load_skill` answer a catalogued toolkit's name with a redirect to the toolkit loader (§3.6), and load
    /// the toolkits a skill's required tools need (D185).
    pub(crate) fn attach_toolkits(&self, link: ToolkitLink) {
        self.lock().toolkits = Some(link);
    }

    /// The skill whose body the call `call_id` just handed out, when that load is waiting to settle.
    fn pending_skill(&self, call_id: &str) -> Option<(Arc<Skill>, SkillTrust)> {
        self.lock()
            .pending
            .iter()
            .find(|(load, _)| load.call_id == call_id)
            .map(|(load, skill)| (Arc::clone(skill), load.trust))
    }

    /// The text a skill load adds about the toolkits its required tools need (D185, §3.13). A toolkit the policy
    /// lets the skill load, and the limit and the budget allow, is reserved under the call and loads at settle,
    /// once the model has the body. For another catalogued toolkit (the policy says no, it asks for approval, or
    /// there is no room) one fixed line says how to load it. It is appended after the body, so for an untrusted
    /// skill it is outside the fence. The policy runs here, with no lock held: it is app code.
    fn toolkit_text(&self, skill: &Skill, trust: SkillTrust, call_id: &str) -> String {
        let Some(link) = self.lock().toolkits.clone() else {
            return String::new();
        };
        let mut seen: Vec<&ToolkitName> = Vec::new();
        let mut lines = String::new();
        for tool in &skill.required_tools {
            let Some(info) = link.owners.get(tool.as_str()) else {
                continue;
            };
            if seen.contains(&&info.name) {
                continue;
            }
            seen.push(&info.name);
            if !link.store.is_catalogued(info.name.as_str())
                || link.store.is_loaded_or_held_by(&info.name, call_id)
            {
                continue;
            }
            // a toolkit another call of this step holds is not ours to count on: that call may not be delivered,
            // and the reservation is then given back, so the hint is given
            let held_elsewhere = link.store.is_reserved(&info.name);
            let loaded = !held_elsewhere
                && (link.gate)(skill, trust, info)
                && match link
                    .store
                    .reserve_for_skill(&info.name, call_id, &skill.name)
                {
                    SkillLoad::Reserved | SkillLoad::AlreadyLoaded | SkillLoad::NotCatalogued => {
                        true
                    }
                    SkillLoad::Refused => false,
                };
            if !loaded {
                lines.push('\n');
                lines.push_str(&skill_toolkit_hint(info.name.as_str(), &link.loader));
            }
        }
        lines
    }

    /// The skills `load_skill` can load now, as catalogue rows for `find_tools`: a skill the fit dropped from the
    /// catalogue is not in the set, so the search never shows what the model was not shown (D69). Empty when the
    /// loader is not offered.
    pub(crate) fn loadable_items(&self) -> Vec<CatalogueItem> {
        let state = self.lock();
        if state.no_loader {
            return Vec::new();
        }
        state
            .loadable
            .values()
            .map(|listed| {
                let mut item = CatalogueItem::new(
                    CatalogueKind::Skill,
                    listed.skill.name.as_str(),
                    &listed.skill.description,
                );
                item.tags.clone_from(&listed.skill.triggers);
                item.untrusted = listed.trust == SkillTrust::Untrusted;
                item
            })
            .collect()
    }

    /// Whether anything can be loaded: the loader is offered only then (D71).
    pub(crate) fn has_loadable(&self) -> bool {
        !self.lock().loadable.is_empty()
    }

    /// The active skills, for the offered set (D72).
    pub(crate) fn active(&self) -> ActiveSkills {
        ActiveSkills {
            skills: self.lock().active.clone(),
            ..ActiveSkills::default()
        }
    }

    /// The active skills with their trust, for `TurnContext::active_skills` (D95).
    pub(crate) fn active_pairs(&self) -> Vec<(SkillName, SkillTrust)> {
        self.lock()
            .active
            .iter()
            .map(|active| (active.skill.name.clone(), active.trust))
            .collect()
    }

    /// Takes names out of the loadable set: the fit dropped their catalogue entries, and the model cannot load
    /// what it was not shown (D69).
    pub(crate) fn drop_from_catalogue(&self, names: &[SkillName]) {
        let mut state = self.lock();
        for name in names {
            state.loadable.remove(name);
        }
    }

    /// An always-loaded skill whose body section the fit dropped becomes loadable, and its catalogue entry is
    /// returned (D70). `None` when `name` is not an active always-loaded skill or is already loadable.
    pub(crate) fn fall_back(&self, name: &SkillName) -> Option<ListedSkill> {
        let mut state = self.lock();
        if state.no_loader || state.loadable.contains_key(name) || state.loaded.contains(name) {
            return None;
        }
        let active = state.active.iter().find(|a| a.skill.name == *name)?;
        let listed = ListedSkill {
            skill: Arc::clone(&active.skill),
            trust: active.trust,
        };
        state.loadable.insert(name.clone(), listed.clone());
        Some(listed)
    }

    /// Settles the loads made since the last call: a load whose call id `delivered` accepts (its exchange ended
    /// as output, so the model has the text) becomes loaded and active, and is returned; every other one is
    /// dropped, so a call that was cancelled, timed out, denied or replaced unlocks nothing (D72, S-M1).
    pub(crate) fn settle(&self, delivered: impl Fn(&str) -> bool) -> Vec<Loaded> {
        let mut state = self.lock();
        let mut settled = Vec::new();
        for (load, skill) in std::mem::take(&mut state.pending) {
            // Two parallel calls that load one skill in a step are both pending, and both got the body. The first
            // one settles; the second is skipped here, so only the first tool message is marked as the skill's
            // body (and stubbed later). That is the safe side: a body is never marked without being unlocked.
            if !delivered(&load.call_id) || state.loaded.contains(&load.name) {
                continue;
            }
            state.loaded.push(load.name.clone());
            state.active.push(ActiveSkill {
                skill,
                trust: load.trust,
            });
            settled.push(load);
        }
        settled
    }

    /// Drops the loads that were never settled: a step that is run again, or one that ended early.
    pub(crate) fn discard_pending(&self) {
        self.lock().pending.clear();
    }

    /// Every skill loaded in this turn, in load order.
    pub(crate) fn loaded_names(&self) -> Vec<SkillName> {
        self.lock().loaded.clone()
    }

    /// Loads `name`: the body, as written for a trusted skill and fenced for an untrusted one (D96), and the
    /// skill becomes active for the next step (D72).
    fn load(&self, name: &SkillName, call_id: &str) -> Result<ToolOutput, ToolError> {
        let mut state = self.lock();
        let Some(listed) = state.loadable.get(name).cloned() else {
            // a catalogued toolkit's name gets a pointer to the other loader; nothing else is revealed (§3.6)
            if let Some(link) = &state.toolkits
                && link.store.is_catalogued(name.as_str())
            {
                return Err(ToolError::failed(format!(
                    "'{0}' is a toolkit; call {1}(name=\"{0}\")",
                    echo(name.as_str()),
                    link.loader
                )));
            }
            return Err(ToolError::failed(not_found(name.as_str())));
        };
        if state.loaded.contains(name) {
            return Ok(ToolOutput::text(ALREADY_LOADED));
        }
        let skill = Arc::clone(&listed.skill);
        let text = match listed.trust {
            SkillTrust::Trusted => skill.body.clone(),
            // `Untrusted` and any trust a later version adds: data, never instructions
            _ => {
                let body = sanitize_multiline(&skill.body);
                fence(&self.notices.fence_skill, &self.notices.fences(), &body)
            }
        };
        // nothing is unlocked here: the loop does that in `settle`, once the model has the text
        state.pending.push((
            Loaded {
                name: name.clone(),
                call_id: call_id.to_owned(),
                reload: self.earlier.contains(name),
                trust: listed.trust,
            },
            skill,
        ));
        Ok(ToolOutput::text(text))
    }
}

#[derive(Deserialize)]
struct LoadArgs {
    name: String,
}

/// The tool the model calls to load a skill's instructions (D71).
pub(crate) struct LoadSkillTool {
    name: ToolName,
    run: Arc<SkillRun>,
}

impl LoadSkillTool {
    pub(crate) fn new(name: ToolName, run: Arc<SkillRun>) -> Self {
        Self { name, run }
    }

    fn answer(&self, call: &ToolCall, call_id: &str) -> Result<ToolOutput, ToolError> {
        let args: LoadArgs = call
            .arguments_as()
            .map_err(|_| ToolError::invalid_arguments(INVALID_NAME))?;
        let Ok(name) = SkillName::new(args.name.as_str()) else {
            return Err(ToolError::invalid_arguments(INVALID_NAME));
        };
        let output = self.run.load(&name, call_id)?;
        // a body handed out now (not "already loaded") may bring the toolkits its required tools need
        let Some((skill, trust)) = self.run.pending_skill(call_id) else {
            return Ok(output);
        };
        let extra = self.run.toolkit_text(&skill, trust, call_id);
        match output {
            ToolOutput::Text { text, .. } if !extra.is_empty() => {
                Ok(ToolOutput::text(format!("{text}{extra}")))
            }
            other => Ok(other),
        }
    }
}

/// The spec of the skill loader under `name`. The schema budget counts it, so the toolkit costs use it too.
pub(crate) fn load_skill_spec(name: &str) -> ToolSpec {
    ToolSpec::new(
        name,
        "Load the full instructions of a skill from the skills catalogue.",
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the skill, as listed in the skills catalogue."
                }
            },
            "required": ["name"],
            "additionalProperties": false
        }),
    )
}

impl<C> Tool<C> for LoadSkillTool {
    fn spec(&self) -> ToolSpec {
        load_skill_spec(self.name.as_str())
    }

    fn traits(&self) -> ToolTraits {
        // the library writes this tool, so the ceilings do not apply (D53, D80): a body is never cut. The tool
        // fences the body in the skill-data fence itself, so it is not fenced again as a tool output.
        ToolTraits::new()
            .with_untrusted_output(false)
            .with_read_only(true)
            .with_parallel_safe(true)
            .with_output_cap(OutputCap::new(MAX_SKILL_BYTES + FENCE_SLACK + HINT_SLACK))
    }

    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        let result = self.answer(&call, cx.call_id());
        Box::pin(std::future::ready(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_over(body: &str) -> (Arc<SkillRun>, SkillName) {
        let name = SkillName::new("s").unwrap();
        let skill = Arc::new(Skill::new(name.clone(), "d", body));
        let run = SkillRun::new(
            vec![ListedSkill::trusted(skill)],
            Vec::new(),
            BTreeSet::new(),
            Arc::new(Notices::default()),
        );
        (run, name)
    }

    fn text_of(output: &ToolOutput) -> String {
        serde_json::to_string(output).unwrap()
    }

    /// P03b: two parallel loads of one skill in a step. Call 1 reserves the toolkit and does not end as output (so
    /// its reservation is given back at settle); call 2 is delivered. Call 2 must carry the hint line, else the
    /// model has neither the toolkit nor the hint.
    #[test]
    fn p03b_a_toolkit_held_by_an_undelivered_call_gets_the_hint_in_the_delivered_one() {
        use crate::toolkit::store::{CatalogueEntry, Limits};

        let kit = ToolkitName::new("alpha").unwrap();
        let store = LoadStore::new(
            Limits {
                max_loads: 4,
                budget: 1_000,
            },
            0,
            vec![CatalogueEntry {
                name: kit.clone(),
                tokens: 10,
                tools: vec!["alpha_tool".to_owned()],
                guide: None,
                gated: false,
            }],
        );
        let info = ToolkitInfo {
            name: kit.clone(),
            description: "the alpha toolkit".to_owned(),
            tags: Vec::new(),
            tools: vec![ToolName::new("alpha_tool").unwrap()],
            guide: None,
            load_approval: false,
            requires_policy: false,
        };
        let owners = HashMap::from([("alpha_tool".to_owned(), info)]);
        let gate: SkillLoadGate = Arc::new(|_, _, _| true);
        let name = SkillName::new("s").unwrap();
        let skill = Arc::new(
            Skill::new(name.clone(), "d", "BODY")
                .with_required_tools(vec![ToolName::new("alpha_tool").unwrap()]),
        );
        let run = SkillRun::new(
            vec![ListedSkill::trusted(skill)],
            Vec::new(),
            BTreeSet::new(),
            Arc::new(Notices::default()),
        );
        run.attach_toolkits(ToolkitLink::new(
            Arc::clone(&store),
            "load_toolkit",
            owners,
            gate,
        ));
        // call 1 hands out the body and reserves the toolkit: no hint, the toolkit comes with the skill
        run.load(&name, "c1").unwrap();
        let (skill, trust) = run.pending_skill("c1").unwrap();
        assert!(run.toolkit_text(&skill, trust, "c1").is_empty());
        assert!(store.is_reserved(&kit));
        // call 2 finds the toolkit held by another call: it gets the hint
        run.load(&name, "c2").unwrap();
        let (skill, trust) = run.pending_skill("c2").unwrap();
        let hint = run.toolkit_text(&skill, trust, "c2");
        assert!(hint.contains("toolkit alpha. Call load_toolkit"), "{hint}");
        // only call 2 ended as output: the skill unlocks with it and the held toolkit is given back
        assert_eq!(run.settle(|id| id == "c2").len(), 1);
        assert!(store.settle(|id| id == "c2").is_empty());
        assert!(!store.is_reserved(&kit));
    }

    /// A load in a step that is run again (a fall-back or a re-fit) unlocks nothing, and a later load returns the
    /// body and unlocks (S-M1).
    #[test]
    fn a_load_in_a_redone_step_unlocks_nothing_and_a_later_load_does() {
        let (run, name) = run_over("S-BODY");
        let first = run.load(&name, "l1").unwrap();
        assert!(text_of(&first).contains("S-BODY"));
        // the step is redone before the loop settled the load
        run.discard_pending();
        assert!(
            run.settle(|_| true).is_empty(),
            "nothing was left to settle"
        );
        assert!(run.active_pairs().is_empty());
        assert!(run.loaded_names().is_empty());
        // the model asks again: the body, not "already loaded above"
        let second = run.load(&name, "l2").unwrap();
        assert!(text_of(&second).contains("S-BODY"));
        let settled = run.settle(|id| id == "l2");
        assert_eq!(settled.len(), 1);
        assert_eq!(run.active_pairs().len(), 1);
        assert_eq!(run.loaded_names(), vec![name]);
    }
}
