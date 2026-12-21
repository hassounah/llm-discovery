//! A1 acceptance rows (TRD 7.1): the D173 limits, the build checks, the `PolicyMissing` text, `toolkit_costs` and
//! the registration of toolkit tools in `prepare`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use llm_discovery_client::mock::MockChatModel;
use llm_discovery_client::{ToolOutput, ToolSpec};

use super::*;
use crate::dispatch::ToolOrigin;
use crate::error::{AgentError, ConfigError};
use crate::policy::{AllowAll, ToolPolicy};
use crate::skill::{SkillConfig, ToolGating};
use crate::testing::{mock_pool, turn_context};
use crate::tool::{FnTool, ToolSet, ToolSource};
use crate::{Agent, AgentConfig, ModelPool};

fn tool(name: &str) -> FnTool<()> {
    FnTool::new(
        ToolSpec::new(name, "a tool", serde_json::json!({"type": "object"})),
        |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("ok")) },
    )
}

fn kit(name: &str, tools: &[&str]) -> Toolkit<()> {
    tools.iter().fold(
        Toolkit::<()>::named(name, "A toolkit").unwrap(),
        |kit, t| kit.tool(tool(t)),
    )
}

fn config_error(result: Result<Agent<()>, AgentError>) -> ConfigError {
    match result {
        Err(AgentError::Config(error)) => error,
        Err(other) => panic!("not a config error: {other}"),
        Ok(_) => panic!("the agent built"),
    }
}

/// A policy that serves the toolkits named in `serves`.
struct Serves(&'static str);

impl ToolPolicy<()> for Serves {
    fn check<'a>(
        &'a self,
        _call: &'a llm_discovery_client::ToolCall,
        _spec: &'a ToolSpec,
        _cx: &'a crate::agent::TurnContext<()>,
    ) -> crate::ids::BoxFuture<'a, crate::policy::Verdict> {
        Box::pin(std::future::ready(crate::policy::Verdict::Allow))
    }

    fn serves_toolkit(&self, name: &ToolkitName) -> bool {
        name.as_str() == self.0
    }
}

struct NoSource;

impl ToolSource for NoSource {
    fn list(&self) -> crate::ids::BoxFuture<'_, Vec<ToolSpec>> {
        Box::pin(std::future::ready(Vec::new()))
    }

    fn get(&self, _name: &str) -> Option<Arc<dyn Tool<()>>> {
        None
    }
}

pub mod rows {
    use super::*;

    // K02: the D173 limits, at the edge and one past it.
    #[test]
    fn k02_the_limits_of_a_toolkit() {
        let with_tool = |description: &str| {
            Toolkit::<()>::named("git", description)
                .unwrap()
                .tool(tool("log"))
        };
        assert!(with_tool(&"d".repeat(200)).validate().is_ok());
        for bad in [
            "d".repeat(201),
            String::new(),
            "two\nlines".to_owned(),
            "bidi \u{202e} text".to_owned(),
        ] {
            assert!(
                matches!(
                    with_tool(&bad).validate(),
                    Err(ToolkitError::Description { .. })
                ),
                "{bad:?}"
            );
        }

        let tags = |n: usize| (0..n).map(|i| format!("t{i}")).collect::<Vec<_>>();
        assert!(with_tool("d").with_tags(tags(8)).validate().is_ok());
        for bad in [
            tags(9),
            vec!["Web".to_owned()],
            vec![String::new()],
            vec!["a".repeat(33)],
        ] {
            assert!(
                matches!(
                    with_tool("d").with_tags(bad.clone()).validate(),
                    Err(ToolkitError::Tags { .. })
                ),
                "{bad:?}"
            );
        }

        assert!(
            with_tool("d")
                .with_guide("g".repeat(1024))
                .validate()
                .is_ok()
        );
        assert!(with_tool("d").with_guide("a\nb").validate().is_ok());
        for bad in [
            "g".repeat(1025),
            "tab\there".to_owned(),
            "bidi\u{202e}".to_owned(),
        ] {
            assert!(
                matches!(
                    with_tool("d").with_guide(bad.clone()).validate(),
                    Err(ToolkitError::Guide { .. })
                ),
                "{bad:?}"
            );
        }

        let many = |n: usize| {
            (0..n).fold(Toolkit::<()>::named("git", "d").unwrap(), |kit, i| {
                kit.tool(tool(&format!("t{i}")))
            })
        };
        assert!(many(32).validate().is_ok());
        for bad in [0, 33] {
            assert!(
                matches!(many(bad).validate(), Err(ToolkitError::ToolCount { .. })),
                "{bad}"
            );
        }
    }

    // K03: a name used twice, in any two places, is a build error that names both.
    #[test]
    fn k03_duplicate_names_are_refused_at_build() {
        let build = |tools: ToolSet<()>, kits: Vec<Toolkit<()>>| {
            let builder = kits
                .into_iter()
                .fold(Agent::builder(mock_pool()).tools(tools), |b, k| {
                    b.toolkit(k)
                });
            config_error(builder.build())
        };
        // a base tool and a toolkit tool
        let error = build(ToolSet::new().with(tool("log")), vec![kit("git", &["log"])]);
        assert_eq!(error.option, "toolkits");
        assert!(error.reason.contains("'log'"), "{}", error.reason);
        assert!(
            error.reason.contains("the base tools") && error.reason.contains("toolkit 'git'"),
            "{}",
            error.reason
        );
        // two toolkits with one tool name
        let error = build(
            ToolSet::new(),
            vec![kit("git", &["log"]), kit("svn", &["log"])],
        );
        assert!(
            error.reason.contains("toolkit 'git'") && error.reason.contains("toolkit 'svn'"),
            "{}",
            error.reason
        );
        // two toolkits with one name
        let error = build(ToolSet::new(), vec![kit("git", &["a"]), kit("git", &["b"])]);
        assert!(
            error.reason.contains("two toolkits are named 'git'"),
            "{}",
            error.reason
        );
        // a toolkit tool named like a source prefix tool
        let error = build(
            ToolSet::new().with_source("x", NoSource, crate::tool::SourceTrust::Trusted),
            vec![kit("git", &["x__log"])],
        );
        assert!(error.reason.contains("the source 'x'"), "{}", error.reason);
        // a toolkit meta tool named like a tool of a source
        for config in [
            ToolkitConfig::new().with_loader_name(ToolName::new("web__load").unwrap()),
            ToolkitConfig::new().with_search_name(ToolName::new("web__find").unwrap()),
        ] {
            let error = config_error(
                Agent::builder(mock_pool())
                    .config(AgentConfig::new().with_toolkits(config))
                    .tools(ToolSet::new().with_source(
                        "web",
                        NoSource,
                        crate::tool::SourceTrust::Trusted,
                    ))
                    .toolkit(kit("git", &["log"]))
                    .build(),
            );
            assert_eq!(error.option, "toolkits");
            assert!(
                error.reason.contains("the source 'web'"),
                "{}",
                error.reason
            );
        }
        // the meta tool names
        for meta in ["load_toolkit", "find_tools", "load_skill"] {
            let error = build(ToolSet::new(), vec![kit("git", &[meta])]);
            assert!(error.reason.contains(meta), "{}", error.reason);
        }
        let error = build(
            ToolSet::new().with(tool("find_tools")),
            vec![kit("git", &["a"])],
        );
        assert!(error.reason.contains("find_tools"), "{}", error.reason);
        // an invalid name
        assert_eq!(
            config_error(
                Agent::builder(mock_pool())
                    .toolkit(kit("git", &["Bad Name"]))
                    .build()
            )
            .option,
            "toolkits"
        );
        // a toolkit that breaks D173 is refused by build
        let error = build(ToolSet::new(), vec![kit("git", &[])]);
        assert!(
            error.reason.contains("must hold 1 to 32 tools"),
            "{}",
            error.reason
        );
        // no toolkit: a base tool may be named like a meta tool, as in 0.1.3
        assert!(
            Agent::builder(mock_pool())
                .tools(ToolSet::new().with(tool("load_toolkit")))
                .build()
                .is_ok()
        );
        // a toolkit with a distinct tool builds
        assert!(
            Agent::builder(mock_pool())
                .toolkit(kit("git", &["log"]))
                .build()
                .is_ok()
        );
    }

    // K05: a SkillScoped base may not name a toolkit tool.
    #[test]
    fn k05_a_skill_scoped_base_may_not_name_a_toolkit_tool() {
        let config = AgentConfig::new().with_skills(SkillConfig::new().with_gating(
            ToolGating::skill_scoped(vec![ToolName::new("log").unwrap()]),
        ));
        let error = config_error(
            Agent::builder(mock_pool())
                .config(config)
                .toolkit(kit("git", &["log"]))
                .build(),
        );
        assert_eq!(error.option, "skills.gating");
        assert!(
            error.reason.contains("belongs to toolkit 'git'")
                && error.reason.contains("toolkits.preload"),
            "{}",
            error.reason
        );
    }

    // K06: a skill may require a toolkit tool; an unknown tool is still refused.
    #[test]
    fn k06_a_skill_may_require_a_toolkit_tool() {
        let skills = |tool: &str| {
            let skill = crate::testing::skill("needs", "body")
                .with_required_tools(vec![ToolName::new(tool).unwrap()]);
            crate::SkillSet::new().with(skill).unwrap()
        };
        assert!(
            Agent::builder(mock_pool())
                .toolkit(kit("git", &["log"]))
                .skills(skills("log"))
                .build()
                .is_ok()
        );
        let error = config_error(
            Agent::builder(mock_pool())
                .toolkit(kit("git", &["log"]))
                .skills(skills("ghost"))
                .build(),
        );
        assert_eq!(error.option, "skills");
        assert!(error.reason.contains("'ghost'"), "{}", error.reason);
    }

    // K07: `Debug` of a toolkit shows names, not tool internals.
    #[test]
    fn k07_debug_shows_names_not_tool_internals() {
        let kit = Toolkit::<()>::named("git", "Read the repository")
            .unwrap()
            .with_tags(vec!["vcs".to_owned()])
            .with_guide("SECRET-GUIDE-TEXT")
            .tool(tool("log"))
            .tool(tool("diff"));
        insta::assert_snapshot!("k07_toolkit_debug", format!("{kit:#?}"));
        assert!(!format!("{kit:?}").contains("SECRET-GUIDE-TEXT"));
    }

    // K10a: a toolkit that requires a policy, and a policy that does not serve it.
    #[test]
    fn k10a_policy_missing_names_the_toolkit_and_the_fix() {
        let requiring = || kit("fs", &["read_file"]).with_requires_policy(true);
        let error = config_error(Agent::builder(mock_pool()).toolkit(requiring()).build());
        assert_eq!(error.option, "toolkits");
        assert!(
            error.reason.contains("'fs'") && error.reason.contains("fs_tools(access)"),
            "{}",
            error.reason
        );
        insta::assert_snapshot!("k10a_policy_missing", error.to_string());
        // a policy that serves it builds, and a policy set after the toolkit counts too
        assert!(
            Agent::builder(mock_pool())
                .toolkit(requiring())
                .policy(Serves("fs"))
                .build()
                .is_ok()
        );
        // a policy that serves another toolkit does not
        assert!(
            Agent::builder(mock_pool())
                .toolkit(requiring())
                .policy(Serves("git"))
                .build()
                .is_err()
        );
        // `AllowAll` serves none
        assert!(
            Agent::builder(mock_pool())
                .toolkit(requiring())
                .policy(AllowAll)
                .build()
                .is_err()
        );
    }

    // K12: the costs, with a known window and a toolkit larger than the room.
    #[test]
    fn k12_toolkit_costs_with_a_known_window() {
        let small = kit("small", &["a"]);
        let large = (0..32).fold(Toolkit::<()>::named("large", "Many tools").unwrap(), |k, i| {
            k.tool(FnTool::new(
                ToolSpec::new(
                    format!("tool_{i}"),
                    "A tool with a description that is long enough to cost a few tokens each",
                    serde_json::json!({"type": "object", "properties": {"path": {"type": "string",
                        "description": "The path of the file to work on, relative to the folder"}}}),
                ),
                |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("ok")) },
            ))
        });
        let pool = ModelPool::builder()
            .model_with(
                Arc::new(MockChatModel::new("m")),
                None,
                crate::SlotOptions::new().with_window(4096),
            )
            .build()
            .unwrap();
        let agent = Agent::builder(pool)
            .toolkit(small.clone())
            .toolkit(large.clone())
            .build()
            .unwrap();
        let costs = agent.toolkit_costs();
        assert_eq!(costs.len(), 2);
        let expected = |kit: &Toolkit<()>| -> u64 {
            kit.tools()
                .iter()
                .map(|t| super::budget::spec_tokens(&t.spec()))
                .sum()
        };
        assert_eq!(costs[0].tokens, expected(&small));
        assert_eq!(costs[1].tokens, expected(&large));
        let room = costs[0].room.expect("the window is known");
        assert_eq!(costs[1].room, Some(room));
        assert!(room < 1228, "{room}");
        assert!(costs[0].tokens <= room);
        assert!(costs[1].tokens > room, "{} <= {room}", costs[1].tokens);

        // without a known window there is a cost and no room
        let unknown = Agent::builder(mock_pool()).toolkit(small).build().unwrap();
        assert_eq!(unknown.toolkit_costs()[0].room, None);
        // no toolkit, no costs
        assert!(
            Agent::builder(mock_pool())
                .build()
                .unwrap()
                .toolkit_costs()
                .is_empty()
        );
    }

    // `prepare` pins the visible tools of a toolkit as entries, and never as base specs (§3.4, R01).
    #[tokio::test]
    async fn prepare_pins_toolkit_tools_as_entries_and_not_as_specs() {
        let agent = Agent::builder(mock_pool())
            .tools(ToolSet::new().with(tool("base")))
            .toolkit(kit("git", &["log", "diff"]))
            .build()
            .unwrap();
        let cx = turn_context(());
        let prepared = agent.dispatcher().prepare(&cx).await;
        let specs: Vec<&str> = prepared.specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(specs, ["base"]);
        assert!(prepared.entries.contains_key("log") && prepared.entries.contains_key("diff"));
        assert!(matches!(
            prepared.entries["log"].origin,
            ToolOrigin::Toolkit { ref name } if name.as_str() == "git"
        ));
        assert_eq!(
            prepared.status_of("log"),
            crate::dispatch::ToolStatus::Visible
        );
        assert_eq!(
            prepared.status_of("ghost"),
            crate::dispatch::ToolStatus::Missing
        );
        assert_eq!(prepared.toolkits.len(), 1);
        assert!(prepared.toolkits[0].catalogued);
        assert_eq!(prepared.toolkits[0].info.tools.len(), 2);
        // the offer is the base list: a toolkit tool is not callable until its toolkit is loaded
        let offered =
            agent
                .dispatcher()
                .offer(&prepared, &crate::dispatch::ActiveSkills::default(), &cx);
        assert_eq!(offered.specs.len(), 1);
        assert!(offered.entry("log").is_none());
    }

    // A policy that hides a tool keeps it out of the pinned entries and names it for a skill's hint.
    #[tokio::test]
    async fn a_hidden_toolkit_tool_is_not_pinned() {
        struct HideLog;
        impl ToolPolicy<()> for HideLog {
            fn check<'a>(
                &'a self,
                _call: &'a llm_discovery_client::ToolCall,
                _spec: &'a ToolSpec,
                _cx: &'a crate::agent::TurnContext<()>,
            ) -> crate::ids::BoxFuture<'a, crate::policy::Verdict> {
                Box::pin(std::future::ready(crate::policy::Verdict::Allow))
            }

            fn visible(&self, spec: &ToolSpec, _cx: &crate::agent::TurnContext<()>) -> bool {
                spec.name != "log"
            }

            fn toolkit_visible(
                &self,
                _t: &ToolkitInfo,
                _cx: &crate::agent::TurnContext<()>,
            ) -> bool {
                false
            }
        }
        let agent = Agent::builder(mock_pool())
            .toolkit(kit("git", &["log", "diff"]))
            .policy(HideLog)
            .build()
            .unwrap();
        let prepared = agent.dispatcher().prepare(&turn_context(())).await;
        assert!(!prepared.entries.contains_key("log"));
        assert_eq!(
            prepared.status_of("log"),
            crate::dispatch::ToolStatus::Hidden
        );
        assert_eq!(prepared.toolkits[0].info.tools.len(), 1);
        assert!(!prepared.toolkits[0].catalogued);
    }

    // P02: a `toolkit_visible` that panics hides the toolkit (it is not catalogued) and does not crash the turn setup.
    #[tokio::test]
    async fn p02_a_panicking_toolkit_visible_hides_the_toolkit() {
        struct Panics;
        impl ToolPolicy<()> for Panics {
            fn check<'a>(
                &'a self,
                _call: &'a llm_discovery_client::ToolCall,
                _spec: &'a ToolSpec,
                _cx: &'a crate::agent::TurnContext<()>,
            ) -> crate::ids::BoxFuture<'a, crate::policy::Verdict> {
                Box::pin(std::future::ready(crate::policy::Verdict::Allow))
            }

            fn toolkit_visible(
                &self,
                _t: &ToolkitInfo,
                _cx: &crate::agent::TurnContext<()>,
            ) -> bool {
                panic!("the policy failed")
            }
        }
        let agent = Agent::builder(mock_pool())
            .toolkit(kit("git", &["log", "diff"]))
            .policy(Panics)
            .build()
            .unwrap();
        let prepared = agent.dispatcher().prepare(&turn_context(())).await;
        assert_eq!(prepared.toolkits.len(), 1);
        assert!(!prepared.toolkits[0].catalogued, "a panic means hidden");
    }

    // UX-L1: a toolkit name is built from a `String` or a `&str`.
    #[test]
    fn uxl1_a_name_takes_a_string() {
        assert!(ToolkitName::new("x".to_owned()).is_ok());
        assert!(ToolkitName::new("x").is_ok());
    }

    // UX-L6: each toolkit error names the toolkit and the field that broke.
    #[test]
    fn uxl6_each_error_names_its_field() {
        let name = || "git".to_owned();
        let cases = [
            (ToolkitError::Description { name: name() }, "description"),
            (ToolkitError::Tags { name: name() }, "tags"),
            (ToolkitError::Guide { name: name() }, "guide"),
            (ToolkitError::ToolCount { name: name() }, "tools"),
            (ToolkitError::Duplicate { name: name() }, "two toolkits"),
            (ToolkitError::PolicyMissing { name: name() }, "its policy"),
        ];
        for (error, field) in cases {
            let text = error.to_string();
            assert!(text.contains("'git'"), "{text}");
            assert!(text.contains(field), "{text}");
        }
        let text = ToolkitError::DuplicateTool {
            tool: "log".to_owned(),
            first: "the base tools".to_owned(),
            second: "toolkit 'git'".to_owned(),
        }
        .to_string();
        assert!(
            text.contains("'log'")
                && text.contains("the base tools")
                && text.contains("toolkit 'git'")
        );
    }
}
