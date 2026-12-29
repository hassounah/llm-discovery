# llm-discovery-agent-core (Rust 1.97.1 or newer)

The core crate of the typed agent loop for self-hosted LLMs found by
[`llm-discovery`](https://crates.io/crates/llm-discovery). Depend on
[`llm-discovery-agent`](https://crates.io/crates/llm-discovery-agent) unless you are writing an extension.

This crate holds everything: the loop, the types, the traits, the model pool, sessions and stores, skills and the
supervisor. The facade `llm-discovery-agent` re-exports all of it and adds the README, the examples and the
feature switches; an application depends on the facade, and an extension that only implements a trait can depend
on this crate alone.

## What an extension implements

Each of these is a trait in this crate. A value and an `Arc` of it are both accepted wherever the agent takes one.

| Trait | What it is for |
|---|---|
| `Tool` and `ToolSource` | tools the model can call, written by hand or listed from another system |
| `ToolPolicy` | which tools and skills the model may see, and a verdict for each call (`Allow`, `Ask`, `Deny`) |
| `Approver` | the answer to an approval question |
| `Hook` | checkpoints in the loop (before a step, before a model call, after a tool); the place to re-check authorization |
| `PromptSource` | sections added to the system prompt |
| `SkillSource` and `SkillSelector` | where skills come from, and which are listed for a question |
| `ContextManager` and `TokenCounter` | how a conversation is fitted to the model's window |
| `HistoryStore` | where sessions are kept (the file store and the in-memory store are two of them) |
| `RecordSource` and `ModelSelector` | fresh model records for the pool, and how models are ranked |

The traits are object-safe, `Send + Sync`, and generic over the app's context type `C` where they need it, so one
implementation can serve `Agent<()>` and `Agent<YourApp>`.

## Rules for an extension

- Errors say what to do next, and carry no content from a conversation. Follow that in your own errors.
- Do not log arguments, tool output or message text. Log names and counts.
- A seam that panics stops the turn; it never allows anything. Do not rely on that: return an error instead.
- Trust is set by the app and never read from content. A source that anyone can write to lists its skills as
  untrusted. A tool's output is untrusted by default; a tool that returns only its own text opts out.
- Overriding a fence or notice text weakens the defence it gives. Keep the tag pair, and keep the text that tells
  the model fenced content is data.

## Pages

- `troubleshooting`: what each error and stop reason means, and what to do.
- `session_format`: the on-disk format of a session (format v1) that the file store reads and writes, for tools
  that read or migrate session files.
- `fs_sandbox` (feature `fs-sandbox`): turns an untrusted path from a model into a policy-side check, an
  fd-held file or directory, or an atomic write. Links are refused, a fixed deny set is enforced, and no
  syscall runs before the deny check.
- `toolkits_guide`: tool catalogues. A model finds and loads a group of tools when it needs them, within a schema
  budget; what stays loaded across turns and what asks first.
- `approvals_guide`: generic approvals and grants. A policy asks with a detail, the person answers with a scope,
  and grants live where the app decides; seeding, revoking and the "why was I asked?" recipe.
- `fs_tools_guide` (feature `fs-tools`): the fs toolkit. `list_files`, `find_files`, `search_text`, `read_file`,
  `write_file` and `edit_file` inside allowed folders, the allow-list policy that asks about the rest, and the
  session store the app must keep out of the model's reach. Opt-ins: `FsAccess::with_anchor_asks` names the
  working folder in an ask below it, and `wide_grant_refusal` says why a folder cannot carry a wide grant.
  `FsAccess::with_delete_and_move(true)` adds the `fs_manage` toolkit with `delete_file` and `move_file`; apps
  that do not opt in see no change.
  `Notices::denied_repeat` and `denied_approval_limit` give two denials a text of their own.

See the facade crate's README for the quick start, the configuration table and the security notes.
