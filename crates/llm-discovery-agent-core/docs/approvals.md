# Approvals and grants

A tool call can be allowed, denied, or put to a person. This guide covers the part that runs between "ask" and
"answered": what the person is shown, how long their answer lasts, and where it is kept.

## Approval scope and sandbox grant scope

Two things are called a scope and they are not the same. An **approval scope** (`GrantScope`: `Once`, `Turn`,
`Session`, `Always`) says how long a person's answer lasts. A **sandbox grant scope** is a set of paths a file
tool may touch (`fs_sandbox`). An approval of "Always" does not widen a sandbox; the policy that reads the grant
decides what it means.

## Build an ask

A policy returns `Verdict::ask_with(reason, detail)`. The detail names what is being approved. Every builder
escapes and caps its text and never fails; a person always sees what the policy listed, cut to fit.

```rust
use llm_discovery_agent_core::{
    AskDetail, GrantKey, GrantScope, Severity, Subject, SubjectAction, Verdict,
};

let key = GrantKey::new("notes", "dir", "/home/me/notes")?;
let subject = Subject::path("/home/me/notes", SubjectAction::Write, key);
let detail = AskDetail::single("Save a file in your notes", subject)
    .with_scopes(&[GrantScope::Turn, GrantScope::Session])
    .with_severity(Severity::Medium);
let verdict = Verdict::ask_with("write a note", detail);
assert!(matches!(verdict, Verdict::Ask { .. }));
# Ok::<(), Box<dyn std::error::Error>>(())
```

The library normalises the scopes before a person sees them: `Once` is always offered; `Session` only when the
turn has a session; `Always` only when the app set a `GrantSink`; none wider than the tool's
`max_grant_scope`; and only `Once` when any subject was cut short, because one answer covers every subject and
nobody can judge a wide grant on a label they cannot read in full.

## Use a grant in a policy

When a person approves "This session", the library holds a `Grant` under the key you gave. The next time, a
policy looks it up and answers `Verdict::granted`:

```rust
use llm_discovery_agent_core::{
    GrantKey, GrantScope, GrantsView, SubjectAction, Verdict,
};

fn verdict(view: &GrantsView) -> Option<Verdict> {
    let key = GrantKey::new("notes", "dir", "/home/me/notes").ok()?;
    view.find(&key, SubjectAction::Write).map(Verdict::granted)
}

assert!(verdict(&GrantsView::default()).is_none());
let _ = GrantScope::Session;
```

`GrantsView::find` matches an exact key, accepts a grant whose action covers the call (write covers read), and
prefers the widest scope. The dispatcher checks that the grant you name is still live and that its key is the
one you return; a stale or invented grant becomes an ask again.

## Where grants live

Grants are held **in memory only** (OD-18). `Once` and `Turn` grants end with the turn. `Session` grants live as
long as the `Session` object, and are shared by its clones. `Always` grants are standing: the library hands
each one to the app's `GrantSink`, which files it where the app wants (a per-user store, a file), and the app
seeds them back with `AgentBuilder::grants` at the next start. A new `Session` object holds none until the app
calls `Agent::seed_session_grants`.

If the sink fails, times out or panics, the grant is kept for the session instead (or for the turn when there is
no session), the call goes on, and the app gets `Warning::GrantNotSaved`. The sink calls of one admission share
a single `sink_timeout`, and no lock is held while the sink runs.

## Seeding is checked

A seed is never trusted. Each one is checked for its scope, its owner (the library checks `agent` keys itself;
the policy's `accept_grant` checks every other owner), duplicates and the cap, and each accepted grant gets a
fresh id. The report lists what was held and, for each refusal, which field was wrong. A seed that would pass a
cap is refused (`GrantRefusal::OverCap`); nothing already held is dropped to make room. Under
`StandingGrants::PerSession` an Always approval is held in the session's own set, and a run with no session is not
offered Always at all, so one user's approval never reaches another's.

## What the approver is asked

A tool marked `requires_approval` (and every tool of an untrusted source) is asked about even when the policy
allows it. When your policy gives no detail, the library asks about the tool itself: one subject, offering the
scopes the tool allows (`ToolTraits::max_grant_scope`) that the run can hold. When your policy does give a
detail, the approver sees yours, checked again: an invalid detail, or one that uses an `agent` key, is replaced
by a plain ask and the app gets `Warning::DetailRefused`. The library, never the policy, sets `untrusted` and
`changed` on a subject, last.

The approver answers with `ApprovalDecision`:

- `approve` runs this call and holds nothing.
- `approve_for(scope)` also records a grant for each subject of the ask. A scope that was not on offer is not
  refused: the call is approved once and the app gets `Warning::GrantScopeRefused`.
- `approve_with(arguments)` runs the rewritten call. Your policy sees the rewritten call again; a grant it names
  covers it, and an ask over it records `Once` grants only, whatever the approver would have picked.
- `deny(reason)` records nothing.

A `Session` grant needs a `Session`; with none (a run over bare history) it is held for the turn. An `Always`
grant is saved with the sink first, and held only if it can be: under `StandingGrants::PerSession` a run with no
session cannot hold one, and the approval counts as `Once`. A cap of 0 holds nothing of that scope.

## Why was I asked?

Three things ask. The policy asked (`Verdict::Ask`). The tool is marked, or its source is untrusted, so the floor
asks whatever the policy says. Or the policy named a grant that is gone: a `Granted` is checked by id and by key
against the grants that are live now, and a stale one becomes an ask with the reason "the earlier approval is no
longer valid". The ask carries the reason text in `ApprovalRequest::reason`.

The floor of a tool is lifted only by a grant of that tool's **own** key. A grant your policy recorded under its
own key does not lift it, even for a tool of the same name. For a tool of an untrusted source the key includes a
digest of its definition (name, description and parameters), so an approval covers that definition only: if the
source changes the tool, it is asked again, and the old grants of it are removed when the new one is approved
for a wider scope (`AgentEvent::GrantRevoked` with `RevokeReason::Rekeyed`). A tool the library could not pin to a
definition is asked every time, and offered `Once` only.

## Texts the model sees for a denial

A denied call reaches the model as `Notices::denied` with the reason filled in. Two reasons can have a text of their own:
`Notices::denied_repeat` for a call that repeats one that was denied, and `Notices::denied_approval_limit` for a
turn that used all its approvals. Both default to `None`, which keeps the `denied` text with its reason. Once set
(`with_denied_repeat`, `with_denied_approval_limit`), the text is sent **as it is**: there are no placeholders, and a
`{reason}` in it stays as written.

## Events and labels

`AgentEvent::GrantRecorded` follows every recorded grant, `GrantRevoked` every one that left a set (a cap drop,
a re-key, a revocation), each with whether the sink was told (`saved`). Show a scope to a person with
`GrantScope::label()`, which is the same text everywhere.

Revoking the grant that let a gated toolkit load does not unload it in the middle of the turn: the toolkit stays
loaded until the turn ends, its calls are still checked by the policy, and the next turn restores it only while a
live grant for it exists.

With `redact_content` on, the approver gets the raw label and covers of each subject, which it needs to decide,
and a scrubbed summary. The copies that leave in events (`ApprovalRequested`, `GrantRecorded`, `GrantRevoked`)
have the summary, label and covers scrubbed. A grant's **key is never scrubbed**, because it is what a grant
matches on: keep secrets out of keys. The grant held in memory keeps its raw label.

## Seeds, sessions and a run

`TurnInput::with_grants` seeds one run. A run seed may have any scope, `Once` included, and it covers that run
only: it is held in the turn's own set and is never handed to the sink or to the next run. A `Once` seed is held
but never shows in `TurnContext::grants()`, so it never answers `Granted`. Each refusal is reported as
`Warning::GrantRefused` with a fixed text that names the field. Seeds for a session go in with
`Agent::seed_session_grants`, and standing ones with `AgentBuilder::grants`.

A `Session` object holds its own grants, shared by its clones. Use the same object across the turns of one
conversation; opening a second object for the same id starts with none.

## Delete and move

With `FsAccess::with_delete_and_move(true)` the fs policy also decides `delete_file` (one path) and `move_file`
(two paths). The sides of a call that are not inside a read+write folder are the ones that need approval.

**Subjects.** A delete has one subject. A move has two, **always in the order `from`, then `to`**, even when one
side is inside an allowed folder, so the person sees both paths. A subject carries `covers` whenever "this turn"
is offered and its side is not inside a read+write folder (with `ask_writes` on, on every side), because a "this
turn" answer records a grant for every subject. Severity is high, and the summary is library text that holds no path.

**What a prompt offers.**

| Ask | Scopes offered |
|---|---|
| delete of a file, a folder or a link | once |
| move of a file, nothing replaced, every approving side fit for a wide grant | once, this turn |
| move of a file that replaces a file | once |
| move of a folder or a link | once |
| any subject cut short | once |

"Session" and "always" are never offered for these tools, and the tools' own cap (`max_grant_scope`) holds even if
an app's policy lists them. A delete is final, so each one is asked.

**What an earlier grant covers** (no prompt):

| Later call in a folder covered by | a move's "this turn" | a `write_file` or `edit_file` grant |
|---|---|---|
| `write_file`, `edit_file` | granted | granted |
| move of a file, nothing replaced | granted | granted |
| move of a file onto a file (`overwrite`) | granted | granted |
| delete of a file | **asked** | granted |
| delete or move of a folder or a link | asked | asked |

A delete ignores every grant that a move recorded: one harmless rename answered with "this turn" never lets later
deletes go through unasked. The prompt says what "this turn" covers for a move, including that it lets files in
the covered folders be changed and replaced. An earlier wide write grant covers deletes and moves in its folder,
like any other write there.

**`ask_writes`.** With `FsAccess::with_ask_writes(true)` every side needs approval, one inside a read+write folder
too, so a grant that covers only the outside side never makes a mixed move granted while the other side is
unasked, and the prompt's `covers` rows name everything that "this turn" would record.

A refusal never asks: a path that is secret, auto-run, protected, or a link below an entry is denied with the
sandbox's text. State (a missing source, an existing destination) is judged before the prompt only for a path
inside an allowed folder, so an outside path never tells the model what is there before a person says yes.

## See also

The fs toolkit is the first user of all of this: its policy asks with a detail, keys its grants by folder, and
refuses a grant it cannot honour. The `fs_tools_guide` page (feature `fs-tools`) shows the asks it makes and how its
grants are keyed. The facade crate's `fs_tools` example is a terminal approver that prints each ask with its scope labels,
and a grant sink that prints what the person chose to keep.
