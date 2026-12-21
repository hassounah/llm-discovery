# Toolkits

A toolkit is a named group of tools that the model loads on demand. The model sees a short catalogue of the
toolkits, calls the loader for the one it needs, and gets that toolkit's tools from its next step. Until a toolkit
is loaded, its tools are neither offered nor callable, so a small model is not shown forty schemas it will not use.

A toolkit is code, so it is trusted: it has no `Serialize` or `Deserialize`, and its description and guide are not
fenced as untrusted text.

## Building a toolkit

`Toolkit::named` takes the name as text and fails with a `NameError` when it is not a toolkit name: a lowercase
letter, then up to 31 lowercase letters, digits, `_` or `-`. Every other limit is checked by `Toolkit::validate`,
which `AgentBuilder::build` runs for you.

```rust
use llm_discovery_agent_core::{Toolkit, ToolkitName};

let kit = Toolkit::<()>::named("git", "Read the repository")?;
assert_eq!(kit.name().as_str(), "git");
// a name that breaks the rule is refused at once
assert!(Toolkit::<()>::named("Git", "Read the repository").is_err());
// `ToolkitName::new` takes a `String` or a `&str`
assert!(ToolkitName::new("git".to_owned()).is_ok());
# Ok::<(), llm_discovery_agent_core::NameError>(())
```

A constructor that validates and can fail takes `&str`. A builder that only stores text takes `impl Into<String>`.

### The limits

| Part | Limit |
|---|---|
| description | one line, 1 to 200 bytes, no control or format character |
| tags | at most 8, each 1 to 32 bytes of `a-z`, `0-9` or `-` |
| guide | at most 1024 bytes; a newline is the only control character allowed |
| tools | 1 to 32 per toolkit |
| toolkits | at most 64 per agent |

```rust
use llm_discovery_agent_core::{Toolkit, ToolkitError};

// no tool yet: a toolkit holds 1 to 32
let kit = Toolkit::<()>::named("git", "Read the repository")?;
let error = kit.validate().unwrap_err();
assert!(matches!(error, ToolkitError::ToolCount { .. }));
// the message names the toolkit and the limit
assert_eq!(error.to_string(), "toolkit 'git' must hold 1 to 32 tools");
# Ok::<(), llm_discovery_agent_core::NameError>(())
```

## What `build()` checks

`AgentBuilder::build` refuses the agent with a `ConfigError` on the option `toolkits` when:

- a toolkit breaks a limit above;
- two toolkits share a name;
- a tool name is used in two places. The places are the base tools, each toolkit, a tool source (`prefix__name`)
  and the meta tools (the skill loader, `load_toolkit` and `find_tools`, or the names you set in
  `ToolkitConfig`). The message names both places;
- a toolkit that needs a policy has none. `Toolkit::with_requires_policy(true)` makes `build()` fail unless the
  agent's policy answers `serves_toolkit` for it. The fix is in the message: use `AgentBuilder::fs_tools(access)`,
  or wrap your policy in the toolkit's own.

An agent with no toolkit is checked as before: a tool may be named `load_toolkit` there.

### Skills and toolkit tools

A skill's `required_tools` may name a tool of a registered toolkit. The agent builds. A name that nothing provides
is still a build error.

When the model loads such a skill, `ToolPolicy::load_for_skill(skill, trust, toolkit, cx)` decides whether the
toolkit loads with it (default: a trusted skill only). If it says yes, and the toolkit does not ask for approval
(`with_load_approval`), and the per-turn load limit and the schema budget allow it, the toolkit loads with the skill's
own call (`LoadVia::Skill`) once the model has the body. Loading never skips `check` or approval: a toolkit that
asks for approval is never loaded by a skill. In every other case the body is followed by one line, after the fence
for an untrusted skill, that tells the model how to load it:
`[This skill uses toolkit fs. Call load_toolkit(name="fs") to use it.]`

A skill whose required tool belongs to a toolkit the policy hides (`toolkit_visible`), or that `RunOverrides::toolkits`
leaves out, is not offered: it is hidden with `SkillHiddenReason::ToolHidden`, which only the app sees.
`load_skill` called with a toolkit's name answers `'x' is a toolkit; call load_toolkit(name="x")`.

Under `ToolGating::SkillScoped`, the base set may not name a toolkit tool: the error says
`the tool 'x' belongs to toolkit 'y'; add 'y' to toolkits.preload instead`.

## What a toolkit costs

`Agent::toolkit_costs` reports, for each toolkit, what its tool schemas cost in tokens and how much room there is
for them on the first model of the pool. The room is the effective schema budget less the base tools and the two
toolkit meta tools; it is `None` when the model's window is not known. A toolkit with more tokens than room is
never shown to the model, and `build()` logs it.

```rust
use llm_discovery_agent_core::{Agent, ModelPool};
use llm_discovery_agent_core::mock::MockChatModel;

let agent = Agent::builder(ModelPool::single(MockChatModel::new("m"))).build()?;
// no toolkit registered: no cost
assert!(agent.toolkit_costs().is_empty());
# Ok::<(), llm_discovery_agent_core::AgentError>(())
```

## Loading

The model loads a toolkit with `load_toolkit(name="<toolkit>")`. The tools of the toolkit are offered from the
next step on, after the answer that carries the toolkit's guide. A tool of a toolkit that is not loaded never
runs: the model gets a text that names the loader, and the call is not counted as a refused one.

The offer only grows within a turn. A toolkit that is loaded adds its tools after the ones already offered, so the
tool block of a request keeps the start of the previous request's and the model's prompt cache stays valid.

Each turn can load `max_loads_per_turn` toolkits (default 4), and the loaded toolkits' schemas must fit the
schema budget. The loads of one step are checked in the order of the calls: the first that does not fit is refused
with its own text, and later calls that still fit are loaded.

## Sessions and stickiness

A toolkit the model loaded stays loaded for the session. When a turn ends, the loaded set is written on the
`turn_end` record (and carried by a `compaction` record), and the next turn of the session restores it before the
first step, with `ToolkitLoaded { via: Restored }`. Nothing is read from the record but names and idle counts: a
name that is no longer registered or is hidden is dropped (`ToolkitDropped`), and a toolkit that needs approval
to load (`with_load_approval`) is restored only while a live grant for it exists, so a session file can never
load a gated toolkit by itself. The model's next `load_toolkit` for a dropped gated toolkit asks again.

At most `max_loaded` toolkits stay loaded (preloaded ones are outside the count and never leave). When a turn ends
with more, the ones idle longest are evicted, the earliest loaded first on a tie (`ToolkitsUnloaded`). A toolkit
is idle in a turn when it was neither loaded nor called in it. A toolkit that does not fit the schema budget of a
smaller model, or that `RunOverrides::with_toolkits` narrowed away, is set dormant (`ToolkitDormant`): it is not
offered, and it is written back unchanged, so a later turn with room brings it back. `RunOutcome::toolkits`
returns the set after eviction, and a run with no session takes it back as a seed with
`TurnInput::with_toolkits`.

`toolkits.preload` is the app's own choice, so it bypasses load approval: a preloaded toolkit that was built with
`with_load_approval` loads at turn start without a grant. Its tool calls still go through the policy.

A grant is checked when a toolkit loads and when a session restores it, not on every step. If the grant of a gated
toolkit is revoked in the middle of a turn, the toolkit stays loaded until the turn ends; its tool calls still go
through the policy as before, so a revoked grant never lifts a tool's own approval floor. The next turn does not
restore it without a live grant.

Toolkits set aside because the run was narrowed or the budget was smaller do not age: they are written back
unchanged, so a turn with a smaller model or a narrowed run does not lose the set. They are bounded (a record keeps
at most 64 names) and checked again on every restore, where a name that is gone or hidden is dropped and one that
needs a grant it no longer has is dropped too.

## The catalogue and search

The model learns what it can load from a `toolkits` section of the system message, written once per turn at the
first tier that fits `catalogue_budget` in tokens: the full list (names and descriptions), then the names only,
then a count. The `toolkit-guides` section carries the guides of the toolkits that were loaded when the turn began;
a toolkit loaded during the turn gives its guide with the load answer instead, so the system message does not
change within a turn.

`find_tools(query=...)` searches the catalogue by words. `SearchOffer::Auto` offers it when there are toolkits and
the section is not the full list; `Always` offers it for any catalogue, skills included; `Never` never does. If the
fit drops the `toolkits` section, `find_tools` is added to the offer from the next step. A turn runs at most
`max_searches_per_turn` searches; past it the model gets `no more searches in this turn (limit N)`. A custom
`CatalogueSearch` runs under a timeout and `catch_unwind`; when it fails, the built-in search answers and a
`CatalogueSearchFailed` warning is emitted. Results never include hidden toolkits, narrowed-away toolkits or skills
the fit dropped.

The `name` argument of `load_toolkit` is an `enum` only when the section shows names (the full or names tier) and
there are at most 16 of them; otherwise it is free text, and an unknown name gets the not-loaded answer.

Catalogue names and descriptions are model-visible text, so they must not signal sensitive state: do not put
secrets, user data, or the presence of a restricted capability in a toolkit name or description.

## The schema budget

The budget is the smaller of `schema_budget` and `schema_window_percent` of the model's window. What the base
tools and the two toolkit meta tools cost is taken from it first. Two recipes:

- A 4K-token budget with a few small toolkits: set `with_schema_budget(4_000)`. A toolkit larger than the room is
  never offered; `Warning::ToolkitTooLarge` names it.
- An 8K-token budget on a model with a large window: set `with_schema_budget(8_000)` and keep the default
  `schema_window_percent`; the budget stays 8K until the window is small enough to make the percentage smaller.

A custom `token_counter` on the builder is asked for each toolkit once per agent and slot; without one, the
calibrated counter of the context manager is used when there is one, then the heuristic.

```rust
use llm_discovery_agent_core::ToolkitConfig;

let four_k = ToolkitConfig::new().with_schema_budget(4_000);
let eight_k = ToolkitConfig::new().with_schema_budget(8_000);
assert_ne!(format!("{four_k:?}"), format!("{eight_k:?}"));
```
