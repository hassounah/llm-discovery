//! `ToolSet` (TRD 4.8): the tools and sources, the closure adapters, and the build-time checks that
//! `AgentBuilder::build` runs (D78, D80).

use std::future::Future;
use std::sync::Arc;

use llm_discovery::CancelToken;
use llm_discovery_client::{ToolOutput, ToolSpec};
use serde::de::DeserializeOwned;

use super::{FnTool, SourceTrust, Tool, ToolContext, ToolError, ToolSource, ToolTraits};
use crate::config::AgentConfig;
use crate::error::{ConfigError, echo};
use crate::skill::ToolGating;

/// A named source and how much it is trusted.
pub(crate) struct SourceEntry<C> {
    pub(crate) prefix: String,
    pub(crate) source: Arc<dyn ToolSource<C>>,
    pub(crate) trust: SourceTrust,
}

/// Name to tool, plus namespaced sources. Duplicate or invalid names are a build error.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{ToolOutput, ToolSet, ToolSpec};
///
/// let set = ToolSet::<()>::new().function(
///     ToolSpec::new("echo", "echoes", serde_json::json!({"type": "object"})),
///     |text: String, _cx| async move { Ok(ToolOutput::text(text)) },
/// );
/// assert_eq!(set.len(), 1);
/// ```
pub struct ToolSet<C = ()> {
    pub(crate) tools: Vec<Arc<dyn Tool<C>>>,
    pub(crate) sources: Vec<SourceEntry<C>>,
}

impl<C> Default for ToolSet<C> {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            sources: Vec::new(),
        }
    }
}

impl<C: Send + Sync + 'static> ToolSet<C> {
    /// An empty set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tool.
    #[must_use]
    pub fn with(mut self, t: impl Tool<C> + 'static) -> Self {
        self.tools.push(Arc::new(t));
        self
    }

    /// Adds a source. Names become `prefix__tool`. The prefix is required (D80).
    #[must_use]
    pub fn with_source(
        mut self,
        prefix: &str,
        s: impl ToolSource<C> + 'static,
        trust: SourceTrust,
    ) -> Self {
        self.sources.push(SourceEntry {
            prefix: prefix.to_owned(),
            source: Arc::new(s),
            trust,
        });
        self
    }

    /// Adds an async closure tool.
    #[must_use]
    pub fn function<A, F, Fut>(self, spec: ToolSpec, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, ToolContext<C>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
    {
        self.with(FnTool::new(spec, f))
    }

    /// Adds an async closure tool with traits.
    #[must_use]
    pub fn function_with<A, F, Fut>(self, spec: ToolSpec, traits: ToolTraits, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, ToolContext<C>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
    {
        self.with(FnTool::new(spec, f).with_traits(traits))
    }

    /// Adds a sync closure tool, run on `spawn_blocking`.
    ///
    /// The closure takes `&C`, the app's context, where [`function`](Self::function) takes a whole
    /// `ToolContext<C>`. The closure runs on a blocking thread that cannot be stopped, so it gets no cancel
    /// token, progress sink or approver: only the app data, borrowed for the call. A call whose future is
    /// dropped (a timeout, or a cancel past the grace period) leaves the closure running to completion. Use
    /// `function` and `ToolContext::cancel` for work that must stop.
    #[must_use]
    pub fn blocking_function<A, F>(self, spec: ToolSpec, traits: ToolTraits, f: F) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, &C) -> Result<ToolOutput, ToolError> + Send + Sync + 'static,
    {
        self.with(FnTool::blocking(spec, f).with_traits(traits))
    }

    /// Adds a sync closure tool that also gets the call's cancel token, run on `spawn_blocking` (G7, D192). The
    /// closure is expected to poll the token and return early; it cannot be stopped otherwise.
    #[must_use]
    pub fn blocking_function_cancellable<A, F>(
        self,
        spec: ToolSpec,
        traits: ToolTraits,
        f: F,
    ) -> Self
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, &C, &CancelToken) -> Result<ToolOutput, ToolError> + Send + Sync + 'static,
    {
        self.with(FnTool::blocking_cancellable(spec, f).with_traits(traits))
    }

    /// Adds a typed closure tool: the schema comes from `A` (D98). Needs the `schemars` feature.
    #[cfg(feature = "schemars")]
    #[cfg_attr(docsrs, doc(cfg(feature = "schemars")))]
    #[must_use]
    pub fn typed<A, F, Fut>(self, name: &str, description: &str, f: F) -> Self
    where
        A: DeserializeOwned + llm_discovery_client::schemars::JsonSchema + Send + 'static,
        F: Fn(A, ToolContext<C>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
    {
        self.with(FnTool::new(ToolSpec::from_type::<A>(name, description), f))
    }

    /// Adds a typed closure tool with traits. Needs the `schemars` feature.
    #[cfg(feature = "schemars")]
    #[cfg_attr(docsrs, doc(cfg(feature = "schemars")))]
    #[must_use]
    pub fn typed_with<A, F, Fut>(
        self,
        name: &str,
        description: &str,
        traits: ToolTraits,
        f: F,
    ) -> Self
    where
        A: DeserializeOwned + llm_discovery_client::schemars::JsonSchema + Send + 'static,
        F: Fn(A, ToolContext<C>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
    {
        self.with(FnTool::new(ToolSpec::from_type::<A>(name, description), f).with_traits(traits))
    }

    /// The checks `AgentBuilder::build` runs on the set (BM4, D78, D80, D107). `has_approval_path` is true when
    /// the agent has an approver, inherits one, or allows unapproved marked tools.
    ///
    /// # Errors
    ///
    /// A `ConfigError` naming the tool or prefix and the fix, for: a statically registered tool that requires
    /// approval when nothing can approve it; a source prefix that is empty, invalid or used twice; a direct
    /// tool or the skill loader named like `prefix__…`; and a `SkillScoped` base that names no tool.
    pub(crate) fn check_build(
        &self,
        config: &AgentConfig,
        has_approval_path: bool,
    ) -> Result<(), ConfigError> {
        let loader = config.skills.tool_name.as_str();
        let names: Vec<String> = self.tools.iter().map(|t| t.spec().name).collect();
        self.check_prefixes(&names, loader)?;
        if config.approval.trust_tool_hints && !has_approval_path {
            for tool in &self.tools {
                if tool.traits().requires_approval {
                    return Err(ConfigError::new(
                        "approver",
                        format!(
                            "the tool '{}' requires approval and the agent has no approver; set `AgentBuilder::approver`, call `inherit_approver()` for a sub-agent, or `allow_unapproved_marked_tools()` in tests (the call is still denied at run time)",
                            echo(&tool.spec().name)
                        ),
                    ));
                }
            }
        }
        if let ToolGating::SkillScoped { base } = &config.skills.gating {
            for name in base {
                let known = name.as_str() == loader
                    || names.iter().any(|n| n == name.as_str())
                    || self.sources.iter().any(|s| {
                        name.as_str()
                            .strip_prefix(s.prefix.as_str())
                            .is_some_and(|rest| rest.starts_with("__"))
                    });
                if !known {
                    return Err(ConfigError::new(
                        "skills.gating",
                        format!(
                            "the base tool '{}' of SkillScoped gating names no tool; register it, or remove it from the base",
                            echo(name.as_str())
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_prefixes(&self, names: &[String], loader: &str) -> Result<(), ConfigError> {
        let mut seen: Vec<&str> = Vec::new();
        for entry in &self.sources {
            let prefix = entry.prefix.as_str();
            if !valid_prefix(prefix) {
                return Err(ConfigError::new(
                    "tool_source_prefix",
                    format!(
                        "the source prefix '{}' is not valid; use 1-16 ASCII letters, digits or '-' (no '_', which starts the '__' separator)",
                        echo(prefix)
                    ),
                ));
            }
            if seen.contains(&prefix) {
                return Err(ConfigError::new(
                    "tool_source_prefix",
                    format!(
                        "two sources use the prefix '{}'; give each source its own prefix",
                        echo(prefix)
                    ),
                ));
            }
            seen.push(prefix);
            let joined = format!("{prefix}__");
            let clash = names
                .iter()
                .map(String::as_str)
                .chain(std::iter::once(loader))
                .find(|name| name.starts_with(&joined));
            if let Some(name) = clash {
                return Err(ConfigError::new(
                    "tool_source_prefix",
                    format!(
                        "the tool '{}' is named like a tool of the source '{}'; rename it or change the prefix",
                        echo(name),
                        echo(prefix)
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// A source prefix (D80): 1 to 16 characters from `[A-Za-z0-9-]`, so it never holds the `__` separator.
fn valid_prefix(prefix: &str) -> bool {
    (1..=16).contains(&prefix.len())
        && prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

impl<C> ToolSet<C> {
    /// Whether a tool called `name` is registered directly, or `name` is under a registered source prefix
    /// (`prefix__…`, D80). A source's tools are only known at run time, so the prefix is what can be checked.
    pub(crate) fn provides(&self, name: &str) -> bool {
        self.tools.iter().any(|t| t.spec().name == name)
            || self.sources.iter().any(|s| {
                name.strip_prefix(s.prefix.as_str())
                    .and_then(|rest| rest.strip_prefix("__"))
                    .is_some_and(|base| !base.is_empty())
            })
    }

    /// The number of tools, sources not counted.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Whether there are no tools and no sources.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty() && self.sources.is_empty()
    }
}

impl<C> std::fmt::Debug for ToolSet<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolSet")
            .field("tools", &self.tools.len())
            .field("sources", &self.sources.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::BoxFuture;

    struct NoTools;

    impl ToolSource for NoTools {
        fn list(&self) -> BoxFuture<'_, Vec<ToolSpec>> {
            Box::pin(std::future::ready(Vec::new()))
        }

        fn get(&self, _name: &str) -> Option<Arc<dyn Tool<()>>> {
            None
        }
    }

    fn spec(name: &str) -> ToolSpec {
        ToolSpec::new(name, "d", serde_json::json!({"type": "object"}))
    }

    #[tokio::test]
    async fn the_builders_apply_their_traits_and_the_blocking_one_runs_off_the_async_thread() {
        let caller = std::thread::current().id();
        let traits = ToolTraits::new()
            .with_read_only(true)
            .with_parallel_safe(true);
        let set = ToolSet::<u32>::new()
            .function_with(
                spec("a"),
                traits.clone(),
                |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("a")) },
            )
            .blocking_function(
                spec("c"),
                traits.clone(),
                move |_: serde_json::Value, app| {
                    assert_ne!(std::thread::current().id(), caller, "on a blocking thread");
                    Ok(ToolOutput::text(format!("c{app}")))
                },
            );
        assert_eq!(set.tools[0].traits(), traits, "function_with");
        assert_eq!(set.tools[1].traits(), traits, "blocking_function");
        assert_eq!(set.tools[1].spec().name, "c");
        let out = set.tools[1]
            .call(
                llm_discovery_client::ToolCall::new("1", "c", serde_json::json!({})),
                crate::testing::tool_context(7_u32, "1"),
            )
            .await
            .unwrap();
        assert_eq!(out, ToolOutput::text("c7"));
    }

    #[test]
    fn the_builders_collect_tools_and_sources() {
        let set = ToolSet::<()>::new()
            .function(spec("a"), |_: serde_json::Value, _cx| async {
                Ok(ToolOutput::text("a"))
            })
            .function_with(
                spec("b"),
                ToolTraits::new().with_read_only(true),
                |_: serde_json::Value, _cx| async { Ok(ToolOutput::text("b")) },
            )
            .blocking_function(
                spec("c"),
                ToolTraits::default(),
                |_: serde_json::Value, _app| Ok(ToolOutput::text("c")),
            )
            .with_source("mcp", NoTools, SourceTrust::Trusted);
        assert_eq!(set.len(), 3);
        assert!(!set.is_empty());
        assert_eq!(set.sources.len(), 1);
        assert_eq!(set.sources[0].prefix, "mcp");
        assert!(ToolSet::<()>::new().is_empty());
        assert!(format!("{set:?}").contains("ToolSet"));
    }

    fn plain(name: &str) -> FnTool<()> {
        FnTool::new(spec(name), |_: serde_json::Value, _cx| async {
            Ok(ToolOutput::text("ok"))
        })
    }

    fn build_error(set: &ToolSet<()>, config: &AgentConfig, approval_path: bool) -> ConfigError {
        set.check_build(config, approval_path).unwrap_err()
    }

    #[test]
    fn a_marked_tool_needs_an_approval_path() {
        let marked = plain("wipe").with_traits(ToolTraits::new().with_requires_approval(true));
        let set = ToolSet::<()>::new().with(marked).with(plain("read"));
        let config = AgentConfig::new();
        let error = build_error(&set, &config, false);
        assert_eq!(error.option, "approver");
        assert!(error.reason.contains("'wipe'") && error.reason.contains("approver"));
        assert!(
            !error.reason.contains("'read'"),
            "only the marked tool is named"
        );
        // an approver, an inherited one or the explicit escape: fine
        assert!(set.check_build(&config, true).is_ok());
        // without the floor there is nothing to pair
        let lax = AgentConfig::new()
            .with_approval(crate::policy::ApprovalConfig::new().with_trust_tool_hints(false));
        assert!(set.check_build(&lax, false).is_ok());
        // a set with no marked tool needs no approver
        let unmarked = ToolSet::<()>::new().with(plain("read"));
        assert!(unmarked.check_build(&config, false).is_ok());
    }

    #[test]
    fn source_prefixes_are_checked_and_may_not_collide() {
        let config = AgentConfig::new();
        for bad in ["", "has space", "under_score", "a__b", &"p".repeat(17)] {
            let set = ToolSet::<()>::new().with_source(bad, NoTools, SourceTrust::Trusted);
            let error = build_error(&set, &config, true);
            assert_eq!(error.option, "tool_source_prefix", "{bad:?}");
        }
        let fine = ToolSet::<()>::new().with_source("mcp-1", NoTools, SourceTrust::Trusted);
        assert!(fine.check_build(&config, true).is_ok());
        let twice = ToolSet::<()>::new()
            .with_source("mcp", NoTools, SourceTrust::Trusted)
            .with_source("mcp", NoTools, SourceTrust::Untrusted);
        assert!(
            build_error(&twice, &config, true)
                .reason
                .contains("two sources")
        );
        // a direct tool named like a tool of the source
        let clash = ToolSet::<()>::new().with(plain("mcp__lookup")).with_source(
            "mcp",
            NoTools,
            SourceTrust::Trusted,
        );
        let error = build_error(&clash, &config, true);
        assert!(error.reason.contains("mcp__lookup") && error.reason.contains("'mcp'"));
        // so is the skill loader, when the app names it that way
        let loader = AgentConfig::new().with_skills(
            crate::skill::SkillConfig::new()
                .with_tool_name(crate::ids::ToolName::new("mcp__load").unwrap()),
        );
        let set = ToolSet::<()>::new().with_source("mcp", NoTools, SourceTrust::Trusted);
        assert!(
            build_error(&set, &loader, true)
                .reason
                .contains("mcp__load")
        );
        // the echo of a hostile prefix is sanitized and short
        let hostile = ToolSet::<()>::new().with_source(
            &format!("\u{1b}[31m{}", "x".repeat(300)),
            NoTools,
            SourceTrust::Trusted,
        );
        let error = build_error(&hostile, &config, true);
        assert!(!error.reason.contains('\u{1b}') && error.reason.len() < 400);
    }

    #[test]
    fn a_skill_scoped_base_must_name_a_tool() {
        let base = |names: &[&str]| {
            AgentConfig::new().with_skills(
                crate::skill::SkillConfig::new().with_gating(ToolGating::skill_scoped(
                    names
                        .iter()
                        .map(|n| crate::ids::ToolName::new(*n).unwrap())
                        .collect(),
                )),
            )
        };
        let set = ToolSet::<()>::new().with(plain("read")).with_source(
            "mcp",
            NoTools,
            SourceTrust::Trusted,
        );
        assert!(
            set.check_build(&base(&["read", "load_skill", "mcp__anything"]), true)
                .is_ok(),
            "a direct tool, the loader and a source's tool"
        );
        let error = build_error(&set, &base(&["read", "typo"]), true);
        assert_eq!(error.option, "skills.gating");
        assert!(error.reason.contains("'typo'"));
        // Open gating has no base to check
        assert!(set.check_build(&AgentConfig::new(), true).is_ok());
    }
}
