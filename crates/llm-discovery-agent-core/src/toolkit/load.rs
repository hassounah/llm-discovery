//! The two loader tools, `load_toolkit` and `find_tools` (D175, D176). Crate-private. Step 0 froze their two
//! specs (the model-facing schemas, OD-15); A2 writes `load_toolkit`, A4 writes `find_tools`.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use llm_discovery_client::{ToolCall, ToolOutput, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use super::catalogue::Catalogue;
use super::search::{CatalogueSearch, SEARCH_TIMEOUT, query_fits, search_with_fallback};
use super::store::{LoadOutcome, LoadStore, NotLoaded};
use crate::config::{Notices, OutputCap};
use crate::error::echo;
use crate::event::Warning;
use crate::ids::{BoxFuture, ToolName, ToolkitName};
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, render};

/// The room a loader's text gets: a confirmation, the tool list and a guide of at most 1 KiB.
const LOADER_OUTPUT_BYTES: usize = 8 * 1024;

/// The text for arguments that are not a toolkit name. Fixed, so nothing the model sent is echoed.
pub(crate) const INVALID_NAME: &str =
    "expected {\"name\": \"<toolkit>\"} with a name from the toolkit catalogue";

/// The one line a skill's body is given, after the body and outside the untrusted fence, for a toolkit its required
/// tools need and its load did not bring (D185, §3.13). Fixed text: the toolkit name is a validated name.
pub(crate) fn skill_toolkit_hint(toolkit: &str, loader: &str) -> String {
    format!("[This skill uses toolkit {toolkit}. Call {loader}(name=\"{toolkit}\") to use it.]")
}

/// The text of a call to a tool whose toolkit is not loaded (D181, §3.10). `loader` is the loader's name and
/// `tool` the name the model called, echoed through `echo`.
pub(crate) fn not_loaded_text(
    notices: &Notices,
    loader: &str,
    tool: &str,
    not_loaded: &NotLoaded,
) -> String {
    let name = echo(tool);
    if not_loaded.same_step {
        render(&notices.not_loaded_same_step, &[("name", &name)])
    } else {
        render(
            &notices.not_loaded,
            &[
                ("name", &name),
                ("loader", loader),
                ("toolkit", not_loaded.toolkit.as_str()),
            ],
        )
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadArgs {
    name: String,
}

/// The name a `load_toolkit` call asks for, or `None` when the arguments are not exactly `{"name": <string>}`
/// (X10). The dispatcher calls it at admission, so it sees the arguments the call will run with.
pub(crate) fn requested_name(arguments: &Value) -> Option<String> {
    serde_json::from_value::<LoadArgs>(arguments.clone())
        .ok()
        .map(|args| args.name)
}

/// The tool the model calls to load a toolkit (D175). The check and the reservation happened at admission; this
/// turns what admission found into the model's text.
pub(crate) struct LoadToolkitTool {
    name: ToolName,
    store: Arc<LoadStore>,
    notices: Arc<Notices>,
    /// The enum of the `name` argument (OD-15), fixed for the turn.
    enum_names: Option<Vec<ToolkitName>>,
    /// The skill loader's name, for the redirect.
    skill_tool: String,
    /// `find_tools`, when it is offered this turn: the not-found text then points to it (A4).
    search_tool: Option<String>,
    /// Whether `load_skill` can load a name right now, read live at the call: a skill the fit dropped later is
    /// not a skill any more, so the answer matches the skill loader's own (D71).
    skill_lookup: Option<SkillLookup>,
}

/// A live answer to "can the skill loader load this name".
pub(crate) type SkillLookup = Arc<dyn Fn(&str) -> bool + Send + Sync>;

impl LoadToolkitTool {
    /// Names the search tool in the not-found text, when `find_tools` is offered this turn.
    #[must_use]
    pub(crate) fn with_search_tool(mut self, name: &str) -> Self {
        self.search_tool = Some(name.to_owned());
        self
    }

    /// Gives the loader the live skill lookup of its turn.
    #[must_use]
    pub(crate) fn with_skill_lookup(mut self, lookup: SkillLookup) -> Self {
        self.skill_lookup = Some(lookup);
        self
    }

    pub(crate) fn new(
        name: ToolName,
        store: Arc<LoadStore>,
        notices: Arc<Notices>,
        enum_names: Option<Vec<ToolkitName>>,
        skill_tool: &str,
    ) -> Self {
        Self {
            name,
            store,
            notices,
            enum_names,
            skill_tool: skill_tool.to_owned(),
            search_tool: None,
            skill_lookup: None,
        }
    }

    /// The text for what admission found.
    pub(crate) fn text_for(
        &self,
        requested: &str,
        outcome: LoadOutcome,
    ) -> Result<ToolOutput, ToolError> {
        match outcome {
            LoadOutcome::Reserved { name, tools, guide } => {
                let mut text = format!(
                    "Loaded toolkit {name}. Its tools ({}) are offered from your next step.",
                    tools.join(", ")
                );
                if let Some(guide) = guide {
                    text.push_str("\n\n");
                    text.push_str(&guide);
                }
                Ok(ToolOutput::text(text))
            }
            LoadOutcome::AlreadyLoaded(name) => Ok(ToolOutput::text(format!(
                "Toolkit {name} is already loaded; call its tools directly."
            ))),
            LoadOutcome::NotFound => {
                let mut text = format!(
                    "toolkit '{}' not found; check the toolkit catalogue",
                    echo(requested)
                );
                if let Some(search) = &self.search_tool {
                    text.push_str(&format!(", or search with {search}"));
                }
                Err(ToolError::failed(text))
            }
            LoadOutcome::Skill(skill) => Err(ToolError::failed(format!(
                "'{}' is a skill; call {}(name=\"{}\")",
                echo(&skill),
                self.skill_tool,
                echo(&skill)
            ))),
            LoadOutcome::LimitReached { limit } => Err(ToolError::failed(format!(
                "no more toolkits can be loaded in this turn (limit {limit}); continue with the loaded tools"
            ))),
            LoadOutcome::OverBudget { name, any_loaded } => {
                let template = if any_loaded {
                    &self.notices.toolkit_over_budget
                } else {
                    &self.notices.toolkit_over_budget_empty
                };
                Err(ToolError::failed(render(
                    template,
                    &[("name", name.as_str())],
                )))
            }
            LoadOutcome::Invalid => Err(ToolError::invalid_arguments(INVALID_NAME)),
        }
    }
}

impl<C> Tool<C> for LoadToolkitTool {
    fn spec(&self) -> ToolSpec {
        load_toolkit_spec(&self.name, self.enum_names.as_deref())
    }

    fn traits(&self) -> ToolTraits {
        // library-written: the ceilings do not apply (D53, D80); the text is trusted and short
        ToolTraits::new()
            .with_untrusted_output(false)
            .with_read_only(true)
            .with_parallel_safe(true)
            .with_output_cap(OutputCap::new(LOADER_OUTPUT_BYTES))
    }

    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        // admission decided; a call that was never admitted has no outcome and fails closed
        let result = match self.store.claim(cx.call_id()) {
            Some(outcome) => {
                let requested = requested_name(&call.arguments).unwrap_or_default();
                let outcome = match outcome {
                    LoadOutcome::NotFound
                        if self.skill_lookup.as_ref().is_some_and(|f| f(&requested)) =>
                    {
                        LoadOutcome::Skill(requested.clone())
                    }
                    other => other,
                };
                self.text_for(&requested, outcome)
            }
            None => self.text_for("", LoadOutcome::NotFound),
        };
        Box::pin(std::future::ready(result))
    }
}

/// The most names the `load_toolkit` argument lists as an `enum` (OD-15, D271). More than this and the name is
/// free text.
pub(crate) const MAX_ENUM_NAMES: usize = 16;

/// The spec of `load_toolkit`. `catalogued` is the catalogue's names in order, when the section renders at tier 1
/// or 2; with `None`, or with more than [`MAX_ENUM_NAMES`], the name is free text. A hidden or uncatalogued name
/// is never listed.
pub(crate) fn load_toolkit_spec(name: &ToolName, catalogued: Option<&[ToolkitName]>) -> ToolSpec {
    let mut property = json!({
        "type": "string",
        "description": "A toolkit name."
    });
    // an empty list is left out: `"enum": []` would allow no value at all
    if let Some(names) =
        catalogued.filter(|names| !names.is_empty() && names.len() <= MAX_ENUM_NAMES)
    {
        let listed: Vec<Value> = names.iter().map(|n| Value::from(n.as_str())).collect();
        property["enum"] = Value::Array(listed);
    }
    ToolSpec::new(
        name.as_str(),
        "Load a toolkit; its tools come next step.",
        json!({
            "type": "object",
            "properties": { "name": property },
            "required": ["name"],
            "additionalProperties": false
        }),
    )
}

/// The spec of `find_tools`.
pub(crate) fn find_tools_spec(name: &ToolName) -> ToolSpec {
    ToolSpec::new(
        name.as_str(),
        "Search toolkits and skills by words.",
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Words for what you need, e.g. \"edit files\"."
                }
            },
            "required": ["query"],
            "additionalProperties": false
        }),
    )
}

/// The text for arguments that are not a query. Fixed, so nothing the model sent is echoed.
pub(crate) const INVALID_QUERY: &str =
    "expected {\"query\": \"<words>\"} with a few words about what you need";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FindArgs {
    query: String,
}

/// Where a turn's `find_tools` finds its rows: read at the call, so the loaded flags and the skills the fit has
/// dropped since are current.
pub(crate) type CatalogueSource = Arc<dyn Fn() -> Catalogue + Send + Sync>;

/// `find_tools` (D183, D184): searches the turn's catalogue by words and answers in a fixed format that never
/// echoes the query. The app's own search runs under a timeout and `catch_unwind`; a failure falls back to
/// [`WordMatch`](super::WordMatch) and is reported through `warnings`, which the turn drains after each step.
pub(crate) struct FindToolsTool<C> {
    name: ToolName,
    source: CatalogueSource,
    custom: Option<Arc<dyn CatalogueSearch<C>>>,
    loader: String,
    skill_tool: String,
    notices: Arc<Notices>,
    limit: usize,
    max_searches: u32,
    searches: AtomicU32,
    warnings: Arc<Mutex<Vec<Warning>>>,
}

impl<C> FindToolsTool<C> {
    /// The tool, with `limit` results per search and at most `max_searches` searches in the turn.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        name: ToolName,
        source: CatalogueSource,
        custom: Option<Arc<dyn CatalogueSearch<C>>>,
        loader: &str,
        skill_tool: &str,
        notices: Arc<Notices>,
        limit: usize,
        max_searches: u32,
    ) -> Self {
        Self {
            name,
            source,
            custom,
            loader: loader.to_owned(),
            skill_tool: skill_tool.to_owned(),
            notices,
            limit,
            max_searches,
            searches: AtomicU32::new(0),
            warnings: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// The warnings the searches of this turn have raised so far, taken once.
    pub(crate) fn warnings(&self) -> Arc<Mutex<Vec<Warning>>> {
        Arc::clone(&self.warnings)
    }
}

impl<C: Send + Sync + 'static> Tool<C> for FindToolsTool<C> {
    fn spec(&self) -> ToolSpec {
        find_tools_spec(&self.name)
    }

    fn traits(&self) -> ToolTraits {
        // library-written, like the loader: the text is trusted, short and fixed in format
        ToolTraits::new()
            .with_untrusted_output(false)
            .with_read_only(true)
            .with_parallel_safe(true)
            .with_output_cap(OutputCap::new(LOADER_OUTPUT_BYTES))
    }

    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            let args: FindArgs = serde_json::from_value(call.arguments)
                .map_err(|_| ToolError::invalid_arguments(INVALID_QUERY))?;
            if !query_fits(&args.query) {
                return Err(ToolError::invalid_arguments(INVALID_QUERY));
            }
            // counted when the call starts, so parallel calls cannot all slip under the limit
            if self.searches.fetch_add(1, Ordering::SeqCst) >= self.max_searches {
                return Err(ToolError::failed(format!(
                    "no more searches in this turn (limit {})",
                    self.max_searches
                )));
            }
            let catalogue = (self.source)();
            let run = search_with_fallback(
                self.custom.as_deref(),
                &args.query,
                catalogue.items(),
                self.limit,
                cx.turn(),
                SEARCH_TIMEOUT,
            )
            .await;
            if let Some(failure) = &run.failure {
                self.warnings
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(Warning::catalogue_search_failed(failure.reason()));
            }
            Ok(ToolOutput::text(catalogue.render_results(
                &run.hits,
                &self.loader,
                &self.skill_tool,
                &self.notices,
            )))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use super::*;
    use crate::config::Notices;
    use crate::skill::{LoadSkillTool, SkillRun};
    use crate::tool::Tool;

    fn tool(name: &str) -> ToolName {
        ToolName::new(name).unwrap()
    }

    fn kit(name: &str) -> ToolkitName {
        ToolkitName::new(name).unwrap()
    }

    /// D271: an empty catalogue never sends `"enum": []`; a catalogue that fits does send its names.
    #[test]
    fn d271_an_empty_enum_is_left_out() {
        let name = tool("load_toolkit");
        let none = load_toolkit_spec(&name, Some(&[]));
        assert!(none.parameters["properties"]["name"].get("enum").is_none());
        let some = load_toolkit_spec(&name, Some(&[kit("fs")]));
        assert_eq!(
            some.parameters["properties"]["name"]["enum"],
            serde_json::json!(["fs"])
        );
    }

    mod rows {
        use super::*;
        use crate::toolkit::store::{CatalogueEntry, Limits};

        /// N05b: every fixed text of the loading loop, so a wording change shows in review.
        #[test]
        fn n05b_the_loader_texts() {
            let store = LoadStore::new(
                Limits {
                    max_loads: 4,
                    budget: 100,
                },
                0,
                vec![CatalogueEntry {
                    name: kit("fs"),
                    tokens: 10,
                    tools: vec!["read_file".to_owned(), "write_file".to_owned()],
                    guide: Some("Use read_file first.".to_owned()),
                    gated: false,
                }],
            );
            let loader = LoadToolkitTool::new(
                tool("load_toolkit"),
                store,
                Arc::new(Notices::default()),
                None,
                "load_skill",
            );
            let with_search = LoadToolkitTool {
                search_tool: Some("find_tools".to_owned()),
                skill_lookup: None,
                ..LoadToolkitTool::new(
                    tool("load_toolkit"),
                    loader.store.clone(),
                    Arc::new(Notices::default()),
                    None,
                    "load_skill",
                )
            };
            let shown = |result: Result<ToolOutput, ToolError>| match result {
                Ok(ToolOutput::Text { text, .. }) => format!("ok: {text}"),
                Ok(other) => format!("ok: {other:?}"),
                Err(error) => format!("error: {error:?}"),
            };
            let reserved = LoadOutcome::Reserved {
                name: kit("fs"),
                tools: vec!["read_file".to_owned(), "write_file".to_owned()],
                guide: Some("Use read_file first.".to_owned()),
            };
            let texts = vec![
                ("loaded", shown(loader.text_for("fs", reserved))),
                (
                    "already_loaded",
                    shown(loader.text_for("fs", LoadOutcome::AlreadyLoaded(kit("fs")))),
                ),
                (
                    "not_found",
                    shown(loader.text_for("nope", LoadOutcome::NotFound)),
                ),
                (
                    "not_found_with_search",
                    shown(with_search.text_for("nope", LoadOutcome::NotFound)),
                ),
                (
                    "skill_redirect",
                    shown(loader.text_for("review", LoadOutcome::Skill("review".to_owned()))),
                ),
                (
                    "limit",
                    shown(loader.text_for("fs", LoadOutcome::LimitReached { limit: 4 })),
                ),
                (
                    "over_budget_loaded",
                    shown(loader.text_for(
                        "fs",
                        LoadOutcome::OverBudget {
                            name: kit("fs"),
                            any_loaded: true,
                        },
                    )),
                ),
                (
                    "over_budget_empty",
                    shown(loader.text_for(
                        "fs",
                        LoadOutcome::OverBudget {
                            name: kit("fs"),
                            any_loaded: false,
                        },
                    )),
                ),
                ("invalid", shown(loader.text_for("", LoadOutcome::Invalid))),
                (
                    "not_loaded",
                    not_loaded_text(
                        &Notices::default(),
                        "load_toolkit",
                        "read_file",
                        &NotLoaded {
                            toolkit: kit("fs"),
                            same_step: false,
                        },
                    ),
                ),
                (
                    "not_loaded_same_step",
                    not_loaded_text(
                        &Notices::default(),
                        "load_toolkit",
                        "read_file",
                        &NotLoaded {
                            toolkit: kit("fs"),
                            same_step: true,
                        },
                    ),
                ),
                (
                    // A5: the line after a skill's body for a toolkit its tools need and its load did not bring
                    "skill_toolkit_hint",
                    skill_toolkit_hint("fs", "load_toolkit"),
                ),
                (
                    // A3: a gated toolkit saved in the session is not restored without a live grant
                    "toolkit_dropped_needs_approval",
                    serde_json::to_string(&crate::event::Warning::toolkit_dropped(
                        kit("shell"),
                        crate::toolkit::ToolkitDropReason::NeedsApproval,
                    ))
                    .unwrap(),
                ),
            ];
            insta::assert_json_snapshot!("n05b_the_loader_texts", texts);
        }

        /// N03a: the specs of the three meta tools (names, argument names, types, enums and
        /// `additionalProperties: false`).
        #[test]
        fn n03a_meta_tool_specs() {
            let names = [kit("fs"), kit("git")];
            let skill_run = SkillRun::new(
                Vec::new(),
                Vec::new(),
                BTreeSet::new(),
                Arc::new(Notices::default()),
            );
            let load_skill: ToolSpec = <LoadSkillTool as Tool<()>>::spec(&LoadSkillTool::new(
                tool("load_skill"),
                skill_run,
            ));
            let specs = vec![
                load_skill,
                load_toolkit_spec(&tool("load_toolkit"), Some(&names)),
                load_toolkit_spec(&tool("load_toolkit"), None),
                find_tools_spec(&tool("find_tools")),
            ];
            for spec in &specs {
                assert_eq!(
                    spec.parameters["additionalProperties"],
                    json!(false),
                    "{}",
                    spec.name
                );
            }
            insta::assert_json_snapshot!("n03a_meta_tool_specs", specs);
        }

        /// C14: the `load_toolkit.name` enum is there for 1 to 16 catalogued names (tiers 1 and 2), absent for
        /// 17, absent when the tier shows only a count (no names given), lists only the names it was given
        /// (a hidden toolkit is never among them) and is the same on every step.
        #[test]
        fn c14_the_name_enum_follows_the_tier_and_the_count() {
            let name = tool("load_toolkit");
            let enum_of = |names: Option<&[ToolkitName]>| {
                load_toolkit_spec(&name, names).parameters["properties"]["name"]
                    .get("enum")
                    .cloned()
            };
            let two = [kit("fs"), kit("git")];
            assert_eq!(enum_of(Some(&two)), Some(json!(["fs", "git"])));
            let sixteen: Vec<ToolkitName> = (0..MAX_ENUM_NAMES)
                .map(|i| kit(&format!("k{i:02}")))
                .collect();
            assert_eq!(
                enum_of(Some(&sixteen)).unwrap().as_array().unwrap().len(),
                16
            );
            let seventeen: Vec<ToolkitName> = (0..=MAX_ENUM_NAMES)
                .map(|i| kit(&format!("k{i:02}")))
                .collect();
            assert_eq!(enum_of(Some(&seventeen)), None);
            assert_eq!(enum_of(None), None);
            let listed = enum_of(Some(&two)).unwrap().to_string();
            assert!(!listed.contains("secret"), "{listed}");
            let first = load_toolkit_spec(&name, Some(&two));
            let second = load_toolkit_spec(&name, Some(&two));
            assert_eq!(first.parameters, second.parameters);
            assert_eq!(first.description, second.description);
        }

        #[test]
        fn n03a_the_enum_is_left_out_above_sixteen_names() {
            let many: Vec<ToolkitName> = (0..=MAX_ENUM_NAMES)
                .map(|i| kit(&format!("k{i}")))
                .collect();
            let spec = load_toolkit_spec(&tool("load_toolkit"), Some(&many));
            assert!(spec.parameters["properties"]["name"].get("enum").is_none());
            let exact = &many[..MAX_ENUM_NAMES];
            let spec = load_toolkit_spec(&tool("load_toolkit"), Some(exact));
            let listed = spec.parameters["properties"]["name"]["enum"]
                .as_array()
                .unwrap();
            assert_eq!(listed.len(), MAX_ENUM_NAMES);
        }
    }
}
