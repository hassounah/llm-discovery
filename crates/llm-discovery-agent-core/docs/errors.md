# Troubleshooting

What the agent returns when something goes wrong, and what to do about it. A heading is the text the error prints
(`Display`) where it has one, so you can search this page for the message you saw; a few variants print nothing of
their own, and their headings describe them instead. A `{…}` stands for a value that varies. Every entry begins
with the name of the variant it explains, so you can also search for the type you matched on.

There are two ways a run goes wrong, and they look different:

- **A run that stopped.** The model, a budget, a hook or you ended it. This is `Ok(RunOutcome)` with a
  `StopReason` other than `Completed`. Stopped is not failed: the outcome still holds the steps, the usage and the
  history up to the stop.
- **A run that could not start, or that broke.** This is an `Err(AgentError)` from a builder, from `outcome()`,
  or an `AgentEvent::Failed` in the stream.

Besides those, a run can go well and still tell you something: see [Warnings](#warnings).

## Stop reasons

Each of these is a `StopReason`, read from `outcome.stop`.

### the turn completed

`StopReason::Completed`. The model answered. Nothing to fix.

### the step limit was reached after {steps} steps; raise Budget::max_steps or ask for a narrower task

`StopReason::StepLimit`. The model kept calling tools until `Budget::max_steps` ran out. The loop ran one more,
forced step so that the turn ends with a reply. Raise the limit, or give the model a narrower task.

### the {kind} budget ran out; raise Budget::{field} or split the task

`StopReason::Budget`. A limit in `Budget` was reached: model calls, input or output tokens, tool calls, or the
deadline. `kind` is a [`BudgetKind`](#which-budget-ran-out) and says which one, and `{field}` is the `Budget` field
to raise (`max_model_calls`, `max_input_tokens`, `max_output_tokens`, `max_tool_calls` or `deadline`).

### the turn was cancelled: {reason}

`StopReason::Cancelled`. Your code cancelled the turn (a `StopHandle`, dropping the run, a cancelled token), the
turn timed out, or the supervisor shut down. The reason is a [`CancelReason`](#why-a-turn-was-cancelled) and says
which.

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
retry named a record that does not exist. The reason is an [`InputRejection`](#why-an-input-was-refused) and names
the rule.

### a hook stopped the turn ({code}): {message}

`StopReason::Hook`. A `Hook` you registered returned a stop. The code and message are yours.

### the reply was {bytes} bytes, over the {limit}-byte record limit, and was cut; ask for a shorter reply

`StopReason::ReplyTooLarge`. The model's reply was over the size one history record may hold, so it was cut. Ask
for a shorter reply.

### the {seam} panicked, so the turn was stopped; fix the panic in your code

`StopReason::SeamPanicked`. A seam you implemented (a prompt source or a context manager) panicked. The
library caught it and stopped the turn rather than carry on with a guess. The panic text is not echoed. The seam is
a [`Seam`](#which-seam-panicked).

### a reason this version does not know

`StopReason::Unknown`. A stored record was written by a newer version with a reason this one cannot read. It still
closes its turn. Update the library.

## Which budget ran out

`BudgetKind`, inside `StopReason::Budget`.

- `BudgetKind::ModelCalls`: `max_model_calls`. The turn made as many model calls as it was allowed.
- `BudgetKind::InputTokens`: `max_input_tokens`. The prompts of the turn added up to the limit.
- `BudgetKind::OutputTokens`: `max_output_tokens`. The replies of the turn added up to the limit.
- `BudgetKind::ToolCalls`: `max_tool_calls`. The model asked for more tool calls than the turn allows.
- `BudgetKind::Deadline`: `deadline`. The turn ran out of time. A tool that was running when it passed is
  cancelled and its outcome is reported as unknown.
- `BudgetKind::Unknown`: a budget a newer version wrote into a stored record. Update the library.

## Why a turn was cancelled

`CancelReason`, inside `StopReason::Cancelled`.

- `CancelReason::User`: your code cancelled it (a `StopHandle`, dropping the run, a cancelled token).
- `CancelReason::Timeout`: the turn timeout (`turn_timeout`) passed.
- `CancelReason::Watchdog`: the supervisor's watchdog aborted a turn that did not stop when asked. Look for a tool
  or a seam that blocks without checking its cancel token.
- `CancelReason::Shutdown`: the process or the supervisor is shutting down (`stop_all` or `drain`).
- `CancelReason::Revoked`: the caller's authorization was revoked. Your code sets this reason.
- `CancelReason::Interrupted`: a session's last turn was found open when the next turn was admitted, so it was
  closed. A crash or a dropped run leaves a turn open; this is ordinary.
- `CancelReason::ConsumerStalled`: nobody read the event stream for too long, so the turn was stopped rather than
  held in memory. Read events as they arrive, or use `outcome()`.
- `CancelReason::Other`: a reason your code gave, with a stable code of its own.
- `CancelReason::Unknown`: a reason a newer version wrote into a stored record. Update the library.

## Why an input was refused

`InputRejection`, inside `StopReason::InputRejected`.

- `InputRejection::TooLarge`: the message was over the record cap. Shorten it.
- `InputRejection::Duplicate`: the idempotency key was used before. The earlier input is in the record the error
  names; the turn was not run twice.
- `InputRejection::NoSuchRecord`: a retry named a record that does not exist in the session. Check the id.
- `InputRejection::Unknown`: a rejection a newer version wrote into a stored record. Update the library.

## Which seam panicked

`Seam`, inside `StopReason::SeamPanicked`.

- `Seam::PromptSource`: a `PromptSource` panicked. Fix it; the library stops the turn rather than guess.
- `Seam::ContextManager`: a `ContextManager` panicked. Same.
- `Seam::Unknown`: a seam a newer version wrote into a stored record. Update the library.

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

### a store failed

`AgentError::Store`, class `AgentErrorKind::Store`. A session store could not do what was asked. The store's own
error is inside, a `StoreError` with a `StoreErrorKind`; see the next section.

### a name rule was broken

`AgentError::Name`, class `AgentErrorKind::Name`. A tool, skill, session or similar name was empty, too long, or
held a character that is not allowed. The text says which rule.

### a skill was refused

`AgentError::Skill`, class `AgentErrorKind::Skill`. A skill was malformed. The error inside is a `SkillError`; see
[Skill errors](#skill-errors). A skill that is merely not shown to the model is not an error: look for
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

### turn admission was refused

`AgentError::Admission`, class `AgentErrorKind::Admission`. The turn was not started. The error inside is an
`AdmissionError`; see the next section.

## Admission

`AdmissionError`, inside `AgentError::Admission`. The turn did not start, and nothing was written.

### the session already has a turn running; wait for it to finish or cancel it

`AdmissionError::SessionBusy`. A session takes one turn at a time. Wait for the running turn, or cancel it.

### no slot is free for this turn; try again later

`AdmissionError::NoSlot`. The supervisor is running as many turns as it was configured for. Try again later, or
raise the limit.

### the supervisor is shutting down; start the turn on a new supervisor

`AdmissionError::Closed`. `stop_all` or `drain` was called.

## Stores

`StoreError`, inside `AgentError::Store`. Its class is `StoreError::kind()`, a `StoreErrorKind` with the same
variant names.

### {op} {path} failed: {source}

`StoreError::Io` (`StoreErrorKind::Io`). A file operation failed. The text names the file, so do not show it to
an end user.

### {path} line {line} is corrupt ({why}); repair the file or restore it from a backup

`StoreError::Corrupt` (`StoreErrorKind::Corrupt`). A line of a session file failed its checksum or did not parse.
Only a store opened with `Recovery::Strict` returns it (it also refuses a missing or invalid head). Restore the
file from a backup, or fix the line. With the default `Recovery::Tolerant` the damaged line is skipped instead, and
you see `Warning::StoreSkipped` and the `LoadReport`.

### session {id} is open elsewhere (another process, or another Session in this one)

`StoreError::Locked` (`StoreErrorKind::Locked`). A `FileStore` session holds a lock while it is open. Close the
other process or the other `Session`, then open it again.

### record of {bytes} bytes is over the {limit}-byte limit

`StoreError::TooLarge` (`StoreErrorKind::TooLarge`). One history record was larger than a store accepts.

### {path} is unsafe: {why}

`StoreError::Unsafe` (`StoreErrorKind::Unsafe`). The store refused a path: a symlink, a hard link, a file that is
not regular, or a root that is not owned by you or that other users can write to (on unix).

### {reason}

`StoreError::Backend` (`StoreErrorKind::Backend`). A store written by you or by a third party failed, and said why
in its own words. The agent does not interpret it. A third-party store can put anything in the reason, so when a
turn reports it, in `Failed` or in `outcome()`, the agent scrubs it with its redactor. A reason returned from
`Session::open`, `open_or_create`, `seed` or `reset` (or the blocking versions) is not scrubbed, because there is no
agent redactor on those paths.

## Skill errors

`SkillError`, inside `AgentError::Skill` or, for a skill that a source listed during a turn, reported as
`Warning::SkillRejected` and left out of the turn.

- `SkillError::Name`: the skill's name broke the name rules. The text says which.
- `SkillError::Description`: the description is empty, too long or holds control or format characters. The limit
  depends on the skill's trust. Shorten or clean it.
- `SkillError::Triggers`: more than 16 triggers, or a trigger that is empty, too long or holds control characters.
- `SkillError::TooLarge`: the body is over the size limit for its trust: 16 KiB for an untrusted skill, and at
  most `MAX_SKILL_BYTES` (64 KiB) for a trusted one. Shorten the body or split the skill.
- `SkillError::Duplicate`: two skills have one name. Rename one, or drop it.
- `SkillError::MissingTool`: the skill requires a tool that is not registered. Register the tool or remove it from
  the skill's tools.
- `SkillError::TrustMismatch`: two `SkillSet`s of different trust were merged. Give both the same trust with
  `with_trust`.
- `SkillError::Source`: a `SkillSource` failed. The reason is what the source said. The turn goes on without that
  source's skills.

## Tool errors

`ToolError` is what a tool call ends with when it did not produce output. The model sees a fixed text for most of
them, never your tool's internals; your code sees the variant in the `ToolFinished` event.

- `ToolError::UnknownTool`: the model named a tool that is not offered in this step, or one that is hidden or
  gated. The model gets the same text for all three, with the names that are offered, so it cannot tell which.
- `ToolError::InvalidArguments`: the arguments did not match the tool's schema (or did not parse). The reason says
  what is wrong. The model can try again.
- `ToolError::Denied`: the call was refused before it ran. The reason is a [`DenyReason`](#why-a-call-was-denied).
- `ToolError::Timeout`: the call ran longer than `tool_timeout` allows. The tool is cancelled, and the model is
  told the outcome is unknown.
- `ToolError::Failed`: the tool itself returned an error. The message is what your tool said; it is shown to the
  model, so keep secrets out of it.
- `ToolError::Cancelled`: the turn was cancelled while the call ran. The model sees the outcome-unknown text.

## Why a call was denied

`DenyReason`, inside `ToolError::Denied`. A denial is an answer to the model, not a failure of the turn.

- `DenyReason::Policy`: your `ToolPolicy::check` said no. The message is yours.
- `DenyReason::Approver`: your approver said no. The message is yours.
- `DenyReason::NoApprover`: the tool is marked as needing approval and the agent has no approver. The library
  fails closed. Set one with `AgentBuilder::approver`.
- `DenyReason::ApprovalTimedOut`: the approver did not answer within `approval.timeout`. A timeout is a denial.
- `DenyReason::Hidden`: the tool is hidden or gated this turn. The model gets the unknown-tool text.
- `DenyReason::TooManyCalls`: the step had more calls than `max_tool_calls_per_step`. The extra calls are denied.
- `DenyReason::RepeatDenied`: the call repeats one that was already denied in this turn.
- `DenyReason::ApprovalLimit`: the turn used all the approvals `max_approvals_per_turn` allows.
- `DenyReason::ApproverFailed`: the approver failed or panicked. The library fails closed.
- `DenyReason::SubAgentLimit`: the turn used all the sub-agent calls it may make.

## Warnings

A `Warning` is an `AgentEvent::Warning`: the run went on, and something is worth knowing. None of them is an error.

- `Warning::PromptTruncated`: the server reported far fewer prompt tokens than the estimate, so it probably cut
  the prompt. Set the real window with `SlotOptions::with_window`, and check the server's context size.
- `Warning::StoreSkipped`: loading a session skipped lines, rebuilt a head or closed an open turn. The `report`
  says what.
- `Warning::ToolCallsDropped`: the final, forced step returned tool calls anyway, and they were dropped.
- `Warning::ToolCallsTruncated`: a reply hit the token limit, so its tool calls were not run. Raise the output
  limit or ask for less.
- `Warning::ReplyTruncated`: a reply was cut, by the token limit or the record size cap.
- `Warning::WindowAssumed`: the server did not report the model's window, so a small one is assumed. Set the real
  one with `SlotOptions::with_window`.
- `Warning::SkillRejected`: a listed skill failed validation and was left out. The reason is the
  [`SkillError`](#skill-errors) text.
- `Warning::SkillHidden`: a skill was not put in the catalogue, because a required tool is missing or hidden, or
  the policy hides the skill. The model is never told which. See [`SkillHiddenReason`](#why-a-skill-is-hidden).
- `Warning::SkillDemoted`: an untrusted skill that was marked always-loaded became a catalogue entry. Only a
  trusted skill is put in the prompt.
- `Warning::SkillSourceFailed`: a skill source failed, and the turn went on without it.
- `Warning::CatalogueTrimmed`: the skill catalogue did not fit its budget, so triggers or descriptions were cut or
  entries dropped. Raise `catalogue_budget`.
- `Warning::SourceFailed`: a tool source failed to list its tools, and the turn went on without them.
- `Warning::SourceToolsDropped`: a tool source listed more tools than the limit, and the extra ones were dropped.
- `Warning::RecordRejected`: a refreshed record was outside the refresh scope and was ignored.
- `Warning::RecordQuarantined`: a refreshed record is for a new origin. It is kept out of use until you promote
  it.
- `Warning::ToolkitTooLarge`: a toolkit's tool schemas cost more than the room this turn, so it is not in the
  catalogue. The model sees nothing about it. See `Agent::toolkit_costs`.
- `Warning::ToolBudgetExceeded`: loading a toolkit would pass the schema budget, so it was not loaded. The model
  is told the toolkit is over budget.
- `Warning::CatalogueSearchFailed`: the app's catalogue search failed or panicked, and word matching answered
  instead.
- `Warning::ToolkitDropped`: a toolkit saved in the session was not restored. See
  [`ToolkitDropReason`](#why-a-toolkit-was-dropped).
- `Warning::ToolkitDormant`: a loaded toolkit is kept but not offered this turn. See
  [`DormantReason`](#why-a-toolkit-is-dormant).
- `Warning::SnapshotDropped`: the record that held the saved toolkits could not be used, so none was restored.
- `Warning::GrantScopeRefused`: an approval asked for a wider scope than the tool or the policy allows, and it
  was narrowed.
- `Warning::GrantNotSaved`: the grant sink did not save a grant, so it holds for this process only.
- `Warning::GrantNotRevoked`: the grant sink did not confirm a revoke. The grant is gone from memory.
- `Warning::GrantDropped`: a grant was dropped, for example when the policy no longer accepts it.
- `Warning::GrantRefused`: a seeded grant was refused. The reason says why.
- `Warning::DetailRefused`: a policy's approval detail was refused, and the call asks without it.

## Toolkit errors

`ToolkitError`, returned when a toolkit is built or registered. Each message names the toolkit and the rule.

- `ToolkitError::Name`: the toolkit's name broke the name rule.
- `ToolkitError::Description`: the description is empty or too long.
- `ToolkitError::Tags`: more than 8 tags, or a tag that breaks the rule.
- `ToolkitError::Guide`: the guide is too long.
- `ToolkitError::ToolCount`: a toolkit holds 1 to 32 tools.
- `ToolkitError::DuplicateTool`: two tools of the toolkit, or a tool and one of the agent, share a name.
- `ToolkitError::Duplicate`: two toolkits share a name.
- `ToolkitError::PolicyMissing`: the toolkit requires a policy, and none is set at `build()`.

A call to a tool of a toolkit that is not loaded is recorded as a policy denial with a failure text, not as a new
kind of denial. Key on the decision, not on the text of the result.

## Why a toolkit was dropped

`ToolkitDropReason`, inside `Warning::ToolkitDropped`. Only the app sees it.

- `ToolkitDropReason::Unregistered`: the agent no longer registers the toolkit.
- `ToolkitDropReason::Hidden`: the policy hides the toolkit or all its tools.
- `ToolkitDropReason::NeedsApproval`: the toolkit needs approval to load, and no live grant covers it.

## Why a toolkit is dormant

`DormantReason`, inside `Warning::ToolkitDormant`.

- `DormantReason::Narrowed`: the run's `RunOverrides::with_toolkits` left it out.
- `DormantReason::OverBudget`: it does not fit this turn's schema budget, for example after a switch to a smaller
  model.

## Why a grant was revoked

`RevokeReason`, inside `AgentEvent::GrantRevoked`.

- `RevokeReason::Revoked`: the app or a person revoked it.
- `RevokeReason::Cap`: the oldest grant of its scope was dropped at the cap.
- `RevokeReason::Rekeyed`: a wider approval of a changed tool replaced it.
- `RevokeReason::Replaced`: a new approval with the same key, action and scope replaced it. The sink is asked to revoke the old grant before it saves the new one.

## Why a skill is hidden

`SkillHiddenReason`, inside `Warning::SkillHidden`. Only the app sees these reasons.

- `SkillHiddenReason::MissingTool`: a tool the skill requires is not registered.
- `SkillHiddenReason::ToolHidden`: a tool the skill requires is hidden from this turn by the policy.
- `SkillHiddenReason::PolicyHidden`: the policy hides the skill itself.

## Why a line of a session file was skipped

`SkipReason`, inside `StoreError::Corrupt` (strict recovery) and in each `SkippedLine` of a `LoadReport`
(tolerant recovery, reported as `Warning::StoreSkipped`).

- `SkipReason::Checksum`: the line's checksum did not match.
- `SkipReason::Parse`: the line did not parse.
- `SkipReason::SeqOutOfOrder`: the sequence number did not rise.
- `SkipReason::UnknownType`: a record type from a newer version of the library.
- `SkipReason::TooLong`: the line was over the cap.
- `SkipReason::TornTail`: the last line was cut short, as by a crash during a write.
- `SkipReason::MissingGeneration`: the head names a generation that is missing.
- `SkipReason::Head`: the head was missing or invalid.

## Which name was refused

`NameKind`, the `kind` field of the `NameError` inside `AgentError::Name`. The message reads
`invalid {kind} name '{value}': {rule}`, and the rule says the fix.

- `NameKind::Session`: a session id.
- `NameKind::Tool`: a tool name.
- `NameKind::Skill`: a skill name.
- `NameKind::IdempotencyKey`: an idempotency key.
- `NameKind::SourcePrefix`: a tool-source prefix.
- `NameKind::Toolkit`: a toolkit name.

## Why a step started again

`ResetReason`, in `AgentEvent::StepReset`. Text streamed in the failed attempt is dropped, and the step begins again.

- `ResetReason::Retry`: the stream failed and the same model is tried again.
- `ResetReason::Refit`: the server said the request does not fit its window, so the view is fitted again.
- `ResetReason::Fallback`: the turn moved to another model after the first one used up its retries.

## The client's errors

`AgentError::Client` and `ModelFailure` carry the client's error class, `ErrorKind`. Its variants and what to do
about each are documented in the `llm-discovery-client` crate, on `ErrorKind`; they are not repeated here.
