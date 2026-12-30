# llm-discovery-agent (Rust 1.97.1 or newer)

A typed agent loop for self-hosted LLMs found by
[`llm-discovery`](https://crates.io/crates/llm-discovery): tools, skills, approvals, budgets, context fitting
and durable sessions.

- Semver: the crate is 0.x. A breaking release of `llm-discovery-agent-core`, `llm-discovery-client` or
  `llm-discovery` is also a breaking release of this crate, because it re-exports their types.
- The agent opens no connection of its own. Every request goes through the client's transport.

## Install

```sh
cargo add llm-discovery-agent
cargo add tokio --features rt-multi-thread,macros
cargo add serde --features derive
cargo add serde_json
```

`serde` and `serde_json` are for tool arguments. Without an async runtime, use the `blocking` feature (see the
features table below).

## Try it without a server

```sh
cargo run -p llm-discovery-agent --example mock
```

The `mock` example runs an agent over a scripted model: one tool call, one approval, and no network. The other
examples take a server's base URL and a model id, and print how to use them when run without arguments:

| Example | What it shows |
|---|---|
| `mock` | a tool that needs approval, over a scripted model |
| `chat` | a multi-turn chat on a durable session |
| `tools` | tools (one that can fail), and an approval prompt on the terminal |
| `approval_channel` | an approver that sends its questions to another task |
| `app_context` | the app's own context type, a generic tool, a policy per principal |
| `autonomous` | an unattended run under a deadline and a budget |
| `skills` | trusted and untrusted skills, a catalogue, gated tools |
| `pool` | a pool built from a scan, requirements, fallback and refresh |
| `background` | the supervisor and background turns |
| `sub_agent` | a researcher agent called as a tool |
| `fs_tools` | the file tools over one directory, approvals for the rest, a printing grant sink (feature `fs-tools`) |
| `blocking` | the blocking API (feature `blocking`) |
| `typed` | tools with a derived schema (feature `schemars`) |

## Quick start

The code below is compiled by the crate's tests (`tests/readme_snippets/`), so it builds with the crate.

```rust,ignore
use std::io::Write;

use llm_discovery_agent::{
    Agent, AgentEvent, ApprovalDecision, ApproverFn, DiscoveredModel, ModelPool, Opened,
    ProviderId, RunContext, Session, SessionId, Skill, SkillName, SkillSet, SkillTrust, SlotOptions,
    ToolName, ToolOutput, ToolSet, ToolSpec, ToolTraits, TurnInput,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Weather {
    city: String,
}

#[derive(Deserialize)]
struct Alert {
    city: String,
    text: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A model found by `llm-discovery` (or written by hand, as here).
    let mut record = DiscoveredModel::at("http://127.0.0.1:11434", "qwen3:8b")?;
    record.endpoint = record.endpoint.with_provider(ProviderId::OLLAMA);
    // The server's num_ctx. Without it the window is assumed to be 4096 tokens.
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(32_768))?
        .build()?;

    let city = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]});
    let alert = json!({"type":"object","properties":{"city":{"type":"string"},"text":{"type":"string"}},"required":["city","text"]});
    let tools = ToolSet::new()
        .function(
            ToolSpec::new("weather", "Weather for a city", city),
            |args: Weather, _cx| async move { Ok(ToolOutput::text(format!("Sunny in {}", args.city))) },
        )
        // Marked: the library asks the approver before every call, whatever the policy says.
        .function_with(
            ToolSpec::new("send_alert", "Send a weather alert", alert),
            ToolTraits::new().with_requires_approval(true),
            |args: Alert, _cx| async move {
                Ok(ToolOutput::text(format!("alert sent for {}: {}", args.city, args.text)))
            },
        );

    // The app's own skills are trusted, so the always-loaded body goes into the system prompt.
    let skills = SkillSet::new().with_trust(SkillTrust::Trusted).with(
        Skill::new(
            SkillName::new("forecast")?,
            "Answer weather questions",
            "Call `weather` once per city; answer in one line.",
        )
        .with_triggers(vec!["weather".into()])
        .with_required_tools(vec![ToolName::new("weather")?])
        .with_always_loaded(true),
    )?;

    let agent = Agent::builder(pool)
        .system("You are terse.")
        .tools(tools)
        .skills(skills)
        .approver(ApproverFn::blocking(|request, _app: &()| {
            // `Display` and `display_arguments` are cut and cleaned of control characters; the raw call is not.
            eprintln!("approve {request}? [y/N]");
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            if line.trim() == "y" {
                ApprovalDecision::Approve
            } else {
                ApprovalDecision::deny("declined")
            }
        }))
        .build()?;

    // `agent.file_store(..)` gives the store the agent's redactor, so it scrubs what the agent knows.
    let store = std::sync::Arc::new(agent.file_store("./sessions").build()?);
    let Opened { session, report, .. } =
        Session::open_or_create(store, SessionId::new("demo")?).await?;
    if !report.is_clean() {
        eprintln!("[recovered session: {report:?}]");
    }

    let mut run = agent.run_in(&session, TurnInput::text("Weather in Oslo?"), RunContext::default());
    while let Some(event) = run.next().await {
        if let Some(text) = event.text_delta() {
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
        match &event {
            AgentEvent::SkillLoaded { name, .. } => eprintln!("[skill {}]", name.as_str()),
            AgentEvent::Finished(outcome) if !outcome.stop.is_completed() => {
                eprintln!("\n[stopped: {}]", outcome.stop)
            }
            AgentEvent::Failed(error) => eprintln!("\n[failed: {error}]"),
            _ => {}
        }
    }
    Ok(())
}
```

`ask` and `chat` exist only on `Agent<()>`, an agent without an app context. For your own context type, build the
agent with `AgentBuilder::<YourContext>::new(pool)` and start turns with `agent.run(history, input, cx)` or
`agent.run_in(&session, input, cx)`, where `cx` is a `RunContext::new(your_context)`. Your tools and policy then
receive it as `cx.app()`.

```rust,ignore
use llm_discovery_agent::{Agent, AgentBuilder, AgentError, ModelPool, RunContext, TurnInput};

struct YourContext {
    user: String,
}

async fn demo(pool: ModelPool) -> Result<(), AgentError> {
    let agent: Agent<YourContext> = AgentBuilder::<YourContext>::new(pool).build()?;
    let cx = RunContext::new(YourContext { user: "ada".into() });
    let outcome = agent
        .run(Vec::new(), TurnInput::text("hello"), cx)
        .outcome()
        .await?;
    println!("{:?}", outcome.reply_text());
    Ok(())
}
```

### From a scan

`llm-discovery` finds the models on a server. `scan`, `Providers` and `Target` are re-exported here under the same
names, so one dependency is enough:

```rust,ignore
use llm_discovery_agent::{Agent, ModelPool, Providers, SlotOptions, Target, scan};

async fn from_a_scan(host: &str) -> Result<(), Box<dyn std::error::Error>> {
    // Find the models a server offers, then put the first one in a pool.
    let records = scan(&Providers::builtin(), Target::host(host)?).await?;
    let record = records.first().ok_or("the server offers no model")?;
    let pool = ModelPool::builder()
        .record_with(record, None, SlotOptions::new().with_window(8192))?
        .build()?;
    let agent = Agent::builder(pool).build()?;
    println!("{:?}", agent.ask("hello").outcome().await?.reply_text());
    Ok(())
}
```

## Configurations

| Configuration | How |
|---|---|
| Single-shot | `agent.ask(text)`, or `agent.run(vec![], input, cx)` with `Budget::max_steps = 1` and no tools |
| Multi-turn chat | `Session::open_or_create` or `Session::transient()`, then one `chat` or `run_in` per message |
| Budgeted autonomous | `.budget(Budget::new().with_max_model_calls(n).with_max_input_tokens(n).with_max_output_tokens(n).with_max_tool_calls(n).with_deadline(d))`; the turn stops with `StopReason::Budget` |
| Human approval | mark tools `requires_approval` and set `.approver(a)` (`ApproverFn` for a closure); a custom `ToolPolicy` can add `Ask` for others |
| Background or scheduled | `Supervisor::start_background`; your scheduler decides when |
| Sub-agents | `AgentTool::new(child, spec, map)` in the parent's tool set; the child inherits the parent's approver |
| Skills | `.skills(set)` or `.skill_source(src)` with a trust level, a selector, and optional `SkillScoped` gating |

The builder's shortcuts (`.max_steps`, `.deadline`, `.budget`, `.tool_timeout`, `.parallel_tools`, `.sampling`,
`.skill_gating`, `.approval_timeout`) are applied over `.config(c)` when the agent is built, so the order of the
calls does not matter.

Which run API to use:

| You want | Use |
|---|---|
| to render events as they come (a UI) | `next()` on the run, or its `Stream` impl |
| only the result | `outcome()` |
| to watch events and still get the result | `outcome_with(f)` |
| only the reply text, if there is one | `outcome()`, then `reply_text()` |
| the reply, or an error for any stop that left no usable reply | `outcome()`, then `into_result()?` |

A run makes progress only while it is polled. In a UI, poll it from its own task and pass the events on; do not
poll it from the render loop. A run nobody polls cannot move on after an approval, and the consumer-stall timer
(`consumer_stall_timeout`) ends it.

### "Allow always"

A grant such as "allow this tool for the rest of the session" lives in your app, as a `ToolPolicy` that reads
shared state your approver writes. Do not cache approvals by `ToolCall` equality: the arguments differ from call to
call, and a cached "yes" for one set of arguments is not a "yes" for the next.

## Features

| Feature | Default | What it adds |
|---|---|---|
| `context` | yes | `StagedContext`: fits the conversation to the model's window, with summaries and token counting |
| `file-store` | yes | `FileStore`: durable sessions in a directory (unix hardening, see Security) |
| `fs-sandbox` | no | `llm_discovery_agent::fs_sandbox`: checks a model's file path against allowed folders and a fixed deny set, then reads, lists or writes through held file descriptors, refusing links |
| `fs-tools` | no | `llm_discovery_agent::fs_tools`: the `fs` toolkit (`list_files`, `find_files`, `search_text`, `read_file`, `write_file`, `edit_file`) and `AgentBuilder::fs_tools`, with approvals for paths outside the allowed folders; `FsAccess::with_delete_and_move(true)` adds the `fs_manage` toolkit (`delete_file`, `move_file`). Implies `fs-sandbox` |
| `blocking` | no | `llm_discovery_agent::blocking`: an iterator of events instead of an async stream |
| `schemars` | no | typed tools: `ToolSet::typed` and `TypedTool` derive the argument schema from a struct. Switch it on in `Cargo.toml` with `features = ["schemars"]`; `llm_discovery_agent::schemars` is the same crate, for `#[derive(JsonSchema)]` |

## Stopped is not failed

A run that was stopped (a budget ran out, the model failed after its retries, a hook said stop, you cancelled)
is an `Ok(RunOutcome)` with a `StopReason`, and keeps its steps, usage, the model and any reply. Only a run that could not
start or that broke is an `Err`. When you only want the reply, `into_result()` turns every stop that left no
usable reply into an error you can `?`, and `reply_text()` reads the reply if there is one. A turn that hit the
step limit still has a reply, because the loop makes one last call without tools. To tell the stops apart, read
`outcome.stop` and do not treat every stop as an error:

```rust,ignore
use llm_discovery_agent::{Agent, AgentError, Stopped};

// `into_result` is `Ok` for a reply you can use and `Err(Stopped)` for any other stop, so `?` works in a function
// that returns `Box<dyn std::error::Error>`.
async fn answer(agent: &Agent<()>) -> Result<String, Box<dyn std::error::Error>> {
    let outcome = agent.ask("What is 2 + 2?").outcome().await?;
    let reply = outcome.into_result()?;
    Ok(reply.text)
}

// To tell the stops apart, keep the outcome and read `stop`. A turn that reached the step limit still has a
// reply, because the loop makes one last call without tools; `reply_text` returns it.
async fn explain(agent: &Agent<()>) -> Result<(), AgentError> {
    let outcome = agent.ask("What is 2 + 2?").outcome().await?;
    match outcome.reply_text() {
        Some(text) if outcome.stop.is_completed() => println!("{text}"),
        Some(text) => println!("{text}\n[partial: {}]", outcome.stop),
        None => eprintln!("stopped with no reply: {}", outcome.stop),
    }
    Ok(())
}

fn what_went_wrong(error: &Stopped) -> String {
    format!("{} (steps: {})", error.stop, error.outcome.steps.len())
}
```

## Error handling in an app

`AgentBuilder::build`, `outcome()` and the session calls return `AgentError` (or `StoreError` for a store), and
both are `Error + Send + Sync`, so `main` can return `Result<(), AgentError>`, or `Box<dyn std::error::Error>`.
`AgentError::kind()` gives a class to match on. The text of an error says what to do next. The
[troubleshooting page](https://docs.rs/llm-discovery-agent/latest/llm_discovery_agent/troubleshooting/index.html)
lists them. A store error can name a file path, so do not show it to an end user.

In a tool, `ToolError::failed(message)` and `ToolError::from_display(&error)` make a failure the model can read.
The model sees that text, so pass only messages you are happy to show it.

## Skills

A skill is a named piece of instructions (a `Skill`: name, description, body, optional triggers and required
tools) that the model loads when it needs it.

- **Types.** `Skill`, `SkillSet` (skills you write in code), `SkillSource` (skills read at run time), and
  `SkillSelector` (which ones are listed for this question: `SelectAll`, `MatchTriggers`, or your own).
- **Trust.** The app assigns it, never the skill's content. A `SkillSet` or `ListedSkill` is `Untrusted` unless
  you say `Trusted`. A trusted skill is your own instruction: its body is not fenced, it can be always loaded into
  the system prompt, and loading it unlocks its tools. An untrusted skill is data: its metadata is checked, its
  size is capped lower, its body is fenced, it never becomes your own instruction (its catalogue line is listed in the system prompt, inside a fence), and it unlocks no tool unless your policy
  allows it. Mark a source trusted only if you would let its authors write your system prompt.
- **The catalogue.** The model sees a list of names and one-line descriptions, within `catalogue_budget`.
- **`load_skill`.** The model asks for a skill by name, and gets its body as a tool result. A skill that is hidden
  and one that does not exist get the same answer.
- **Gating is focus, not authorization.** With `ToolGating::SkillScoped`, only the base tools and the loaded
  skills' tools are offered, which keeps a small model on task. It is not a permission check: any catalogued skill
  can be loaded, including by an injected instruction. Decide what may be catalogued with `ToolPolicy`.
- **`with_always_loaded`.** For a skill a weak model needs in every turn: a trusted one goes into the system
  prompt directly. If the window is tight and the body is dropped, it falls back to a catalogue entry.
- **Loading from files is yours.** The library reads no skill files. A `SkillSource` that does must check symlinks
  and keep paths inside its folder.

## Security

The library supplies the seams; sandboxing tools and deciding who may do what stay the app's job.

What the library guarantees:

- A tool marked `requires_approval` is asked about, except that with `trust_tool_hints(false)` a local tool's own
  mark is ignored (a tool from an untrusted source is still asked). A missing or silent approver is a denial. An
  approval timeout is a denial. Approvers see sanitized arguments (`display_arguments`); a long one is cut in the
  middle, and a text that ends with the `[truncated: ...]` marker is not the whole request, so an approver should
  deny it or show the full arguments before it approves.
- The model is untrusted input: only a valid tool name is logged, arguments are never logged, and
  a hidden, gated or unknown tool is refused with the same text.
- Summaries, tool output, and sub-agent tasks are fenced, and each fence strips its own tags from what it
  encloses. A tool's output is fenced by default (`ToolTraits::untrusted_output` is on); turn it off with
  `.with_untrusted_output(false)` only for a tool that returns text it made itself, such as a calculator. A text
  document in an input from an untrusted producer is fenced too; a URL, an encoded document and media are not, so do
  not pass those from a source you do not trust.
- Overriding a fence or notice text weakens the defence: keep the tag pair, and keep the text telling the model that fenced content is data.
- Redaction. One `Redactor` holds the registered secrets (at least 8 bytes) and the built-in key patterns, and it is applied in three places, each with its own switch (the table below). Notices are your own text and file paths are not secrets, so neither is scrubbed. The built-in patterns are exactly three: `Bearer <token>`; `sk-` followed by 20 or more key characters (not preceded by a letter or digit); and `name=value` where the name ends in `token`, `password`, `passwd`, `secret`, `api_key` or `apikey` (any case). A credential written as JSON (`"password": "..."`) is not matched by a pattern: register it as a literal. A sub-agent always scrubs the text that is always scrubbed (failure and refusal text) with its parent's redactor too, so the parent's secrets stay out of the events it forwards to the parent; it also scrubs content with it when the parent has `redact_content(true)`.
- Content is never logged. `Debug` of the agent, pool, session, store and skills prints no key and no content.
- Context overflow is refused rather than cut silently, and an unknown window is treated as small.
- Records and keys: the pool takes only records you give it, a refresh is limited to known origins, and new
  origins are quarantined until you promote them. Bind each API key to one origin in the `records` closure.

What is scrubbed, and what turns it on:

| What | Scrubbed | Switch |
|---|---|---|
| a tool's refusal or failure text, a model failure's message, a `Hook` stop's code and message, and the reason of a `StoreError::Backend` that a turn reports (a third-party store can put anything in it) | always | none |
| message text and reasoning in events and outcomes, tool arguments, output and errors, and the human input a store keeps | only with `redact_content(true)` | off by default |
| session files | only when the `FileStore` is given the agent's redactor: `agent.file_store(dir)`, or `FileStore::builder(..).redactor(agent.redactor())` | off unless given |

The file store (`FileStore`):

- New files are `0600` and directories `0700`.
- The root must be owned by the user and not group- or world-writable.
- Symlinks, hard links and files that are not regular are refused on unix. On other platforms these checks are best-effort.
- On Windows the session files inherit the directory's ACL: use Windows ACLs to protect them.
- The CRC guards against a crash, not against tampering: protect the directory.
- Session ids are not secrets and must not be used as access tokens.
- The files are plain text and hold the conversation as the agent saw it. Give the store the agent's redactor (`agent.file_store(dir)`) to scrub every record before it is written; `redact_content(true)` alone scrubs the text before it reaches the store, and without either nothing is scrubbed.

What stays yours: the tools' own sandboxing, who may use which tool (`ToolPolicy`), what to show an end user,
what to log, and which skill sources are trusted.

## Troubleshooting

- context overflow on a small model: set the slot's window to the server's `num_ctx` (`SlotOptions::with_window`); without it the window is assumed to be 4096 tokens
- no model meets the requirements: `NoSuitableModel` is returned before any request, so add a record that has the features asked for, or relax `ModelRequirements`
- the session is open elsewhere: `session demo is open elsewhere (another process, or another Session in this one)`; close the other process or `Session`, then open it again
- a skill does not appear: look for `Warning::SkillHidden` (policy or missing tool) or `Warning::CatalogueTrimmed` (dropped by the catalogue budget; raise `catalogue_budget`)

The model sees the same not-found text for a skill in every one of those cases, so the app's logs and events are
the place to look.

More in the [troubleshooting page](https://docs.rs/llm-discovery-agent/latest/llm_discovery_agent/troubleshooting/index.html)
and the [session file format](https://docs.rs/llm-discovery-agent/latest/llm_discovery_agent/session_format/index.html).
