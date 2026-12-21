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

<!-- STUB(0008): the second half (the approver, events, revocation, untrusted tools) is written in AP2 -->
