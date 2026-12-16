# Troubleshooting

What the agent returns when something goes wrong, and what to do about it. The headings are the texts the errors
print (`Display`), so you can search this page for the message you saw. A `{…}` stands for a value that varies.

There are two ways a run goes wrong, and they look different:

- **A run that stopped.** The model, a budget, a hook or you ended it. This is `Ok(RunOutcome)` with a
  `StopReason` other than `Completed`. Stopped is not failed: the outcome still holds the steps, the usage and the
  history up to the stop.
- **A run that could not start, or that broke.** This is an `Err(AgentError)` from a builder, from `outcome()`,
  or an `AgentEvent::Failed` in the stream.

## Stop reasons

Each of these is a `StopReason`, read from `outcome.stop`.

### the turn completed

`StopReason::Completed`. The model answered. Nothing to fix.

### the step limit was reached after {steps} steps; raise Budget::max_steps or ask for a narrower task

`StopReason::StepLimit`. The model kept calling tools until `Budget::max_steps` ran out. The loop ran one more,
forced step so that the turn ends with a reply. Raise the limit, or give the model a narrower task.

### the {kind} budget ran out; raise the limit in Budget or split the task

`StopReason::Budget`. A limit in `Budget` was reached: model calls, input or output tokens, tool calls, or the
deadline. `kind` says which one.

### the turn was cancelled: {reason}

`StopReason::Cancelled`. Your code cancelled the turn (a `StopHandle`, dropping the run, a cancelled token), the
turn timed out, or the supervisor shut down. The reason says which.

### the conversation needs {tokens} tokens but the limit is {limit}

`StopReason::ContextOverflow`. The prompt does not fit the model's window, and the context manager could not make
it fit. When the window was assumed (the server did not report one), the text tells you to set the real window with
`SlotOptions::with_window`; without that the window is assumed to be 4096 tokens. Otherwise shorten the input or
start a new session.

### the model call failed ({kind}): {message}

`StopReason::ModelFailed`. The model was called and failed, after the retries and fallbacks the pool allows. This
is an `Ok` stop: the attempts happened and are in `outcome.steps`. Compare `NoSuitableModel` below, which is an
`Err` before any request is sent.

### the input was refused: {reason}

`StopReason::InputRejected`. The message was over the record size limit, its idempotency key was used before, or a
retry named a record that does not exist. The reason names the rule.

### a hook stopped the turn ({code}): {message}

`StopReason::Hook`. A `Hook` you registered returned a stop. The code and message are yours.

### the reply was {bytes} bytes, over the {limit}-byte record limit, and was cut; ask for a shorter reply

`StopReason::ReplyTooLarge`. The model's reply was over the size one history record may hold, so it was cut. Ask
for a shorter reply.

### the {seam} panicked, so the turn was stopped; fix the panic in your code

`StopReason::SeamPanicked`. A seam you implemented (a prompt source or a context manager) panicked. The
library caught it and stopped the turn rather than carry on with a guess. The panic text is not echoed.

### a reason this version does not know

`StopReason::Unknown`. A stored record was written by a newer version with a reason this one cannot read. It still
closes its turn. Update the library.

## Errors

Each of these is an `AgentError`. Its class is `AgentError::kind()`, an `AgentErrorKind`.

### no model in the pool meets the requirements ({requirements}); add a record or relax them

`AgentError::NoSuitableModel`, class `AgentErrorKind::NoModel`. The pool had no slot that meets the turn's
`ModelRequirements` (a feature such as tools, a minimum window, a trust level). It is an `Err` returned before
any request is sent. Add a record that has what is needed, or relax the requirements.

How it differs from `ModelFailed`: `NoSuitableModel` means nothing was tried, and is a configuration problem.
`ModelFailed` means models were tried and every attempt failed, and is usually the server.

### a Failed event can be the first event

An `AgentEvent::Failed` can be the first and only event of a run, with no `TurnStarted` before it. That happens
when the run could not begin: admission was refused, the pool had no suitable model, or the session could not be
read. Code that reads the stream must not assume that `TurnStarted` comes first. `outcome()` turns this event into
the `Err` it carries.

### invalid option {option}: {reason}

`AgentError::Config`, class `AgentErrorKind::Config`. A builder refused a value, such as a fraction outside
`0..=1` or a redaction secret shorter than 8 bytes. The text names the option. It never contains a registered
secret.

### session {id} is open elsewhere (another process, or another Session in this one)

`AgentError::Store`, class `AgentErrorKind::Store`, with `StoreErrorKind::Locked`. A `FileStore` session holds a lock while it is open. Close the
other process or the other `Session`, then open it again.

### {op} {path} failed: {source}

`AgentError::Store` with `StoreErrorKind::Io`. A file operation failed. The text names the file, so do not show it
to an end user.

### record of {bytes} bytes is over the {limit}-byte limit

`AgentError::Store` with `StoreErrorKind::TooLarge`. One history record was larger than a store accepts.

### {path} is unsafe: {why}

`AgentError::Store` with `StoreErrorKind::Unsafe`. The store refused a path: a symlink, a hard link, a file that is
not regular, or a root that is not owned by you or that other users can write to (on unix).

### the session already has a turn running; wait for it to finish or cancel it

`AgentError::Admission`, class `AgentErrorKind::Admission`. A session takes one turn at a time. Wait for the
running turn, or cancel it.

### no slot is free for this turn; try again later

`AgentError::Admission`. The supervisor is running as many turns as it was configured for. Try again later, or
raise the limit.

### the supervisor is shutting down; start the turn on a new supervisor

`AgentError::Admission`. `stop_all` or `drain` was called.

### a name rule was broken

`AgentError::Name`, class `AgentErrorKind::Name`. A tool, skill, session or similar name was empty, too long, or
held a character that is not allowed. The text says which rule.

### a skill was refused

`AgentError::Skill`, class `AgentErrorKind::Skill`. A skill was malformed: a name clash, a body over
`MAX_SKILL_BYTES`, or a bad trigger. A skill that is merely not shown to the model is not an error: look for
`Warning::SkillHidden` (policy or a missing tool) or `Warning::CatalogueTrimmed` (dropped by the catalogue
budget; raise `catalogue_budget`).

### the client failed

`AgentError::Client`, class `AgentErrorKind::Client`. Building a model for a record failed, for example because of
a bad TLS setting. The client's error is inside.

### an endpoint record was refused

`AgentError::Record`, class `AgentErrorKind::Record`. A record's URL was not acceptable: a bad scheme,
credentials in the URL, or a host that is not allowed.

### internal error: {reason}; please report it

`AgentError::Internal`, class `AgentErrorKind::Internal`. A bug in the library, or a panic in a supervised task.
The reason holds no content from your conversation. Please report it.
