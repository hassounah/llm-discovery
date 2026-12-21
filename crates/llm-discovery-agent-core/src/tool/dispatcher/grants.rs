//! Grants in admission (§5, TRD 3.18): the library floor, a `Granted` verdict, the asked detail, recording what
//! an approval grants, and the redacted copies of it that leave in events (P-SEC-H4).

use super::*;
use crate::event::RevokeReason;
use crate::policy::grant::{cell_remove, floor_subject, fresh_id, now_ms};
use crate::policy::{GrantsView, Severity, SinkContext, StandingGrants, SubjectKind};

/// The result of admission's approval step: how the call is admitted, with what arguments, and which grants
/// admitted it.
pub(super) struct Cleared {
    pub(super) decision: Decision,
    pub(super) run_arguments: serde_json::Value,
    pub(super) grants: Vec<Grant>,
}

/// What the floor of D78/D80 or a gated toolkit load asks about: the library's own subject (D219).
struct Floor {
    subject: Subject,
    summary: String,
    /// Whether a grant may cover it at all: false for an untrusted tool the library could not pin.
    grantable: bool,
}

impl<C: Send + Sync + 'static> ToolDispatcher<C> {
    /// The floor subject of this call, when one applies: a marked tool (D78), a tool of an untrusted source
    /// (D80), or the load of a toolkit that asks first (§3.14).
    fn floor_for(
        &self,
        entry: &ToolEntry<C>,
        arguments: &serde_json::Value,
        state: &TurnState,
    ) -> Option<Floor> {
        let approval = &self.config.approval;
        if entry.traits.requires_approval && (approval.trust_tool_hints || entry.untrusted_source())
        {
            let (source, bare) = entry.key_parts();
            let subject = floor_subject(source, bare, &entry.trust);
            return Some(Floor {
                summary: format!("run {}", subject.label()),
                grantable: entry.trust.grantable(source),
                subject,
            });
        }
        if matches!(entry.origin, ToolOrigin::Local)
            && entry.spec.name == self.config.toolkit_loader
        {
            let store = state.toolkit_store()?;
            let name = requested_name(arguments).and_then(|requested| store.gated(&requested))?;
            let subject = Subject::library(
                SubjectKind::Toolkit,
                name.as_str(),
                SubjectAction::Other,
                GrantKey::toolkit(&name),
            );
            return Some(Floor {
                summary: format!("load toolkit {}", subject.label()),
                grantable: true,
                subject,
            });
        }
        None
    }

    /// The library's own ask detail for a floor (D219): one subject, severity by trust, every scope on offer
    /// before normalisation. A tool whose definition changed since a wider grant is marked `changed` (D252).
    fn library_detail(floor: &Floor, entry: &ToolEntry<C>, view: Option<&GrantsView>) -> AskDetail {
        let mut subject = floor.subject.clone();
        let mut summary = floor.summary.clone();
        let (source, bare) = entry.key_parts();
        if let (Some(source), Some(view), true) = (
            source,
            view,
            matches!(entry.trust, crate::policy::ToolTrust::Untrusted(_)),
        ) {
            let prefix = format!("{source}/{bare}#");
            let older = view.iter().any(|grant| {
                let key = grant.key();
                key.owner() == "agent"
                    && key.kind() == "tool"
                    && key.value().starts_with(&prefix)
                    && key != subject.key()
            });
            if older {
                subject.set_changed(true);
                summary = format!("run {bare} (its definition changed since it was approved)");
            }
        }
        let severity = if subject.untrusted() {
            Severity::High
        } else {
            Severity::Medium
        };
        AskDetail::single(summary, subject)
            .with_scopes(&[
                GrantScope::Once,
                GrantScope::Turn,
                GrantScope::Session,
                GrantScope::Always,
            ])
            .with_severity(severity)
    }

    /// A policy's detail, re-validated: an invalid one, or one with an `agent` key, is dropped to a string ask
    /// with `Warning::DetailRefused` (D242).
    fn accept_detail(detail: AskDetail, env: &Env<'_, C>) -> Option<AskDetail> {
        let reason = if detail.validate().is_err() {
            Some("the detail did not pass its checks")
        } else if detail
            .subjects()
            .iter()
            .any(|subject| subject.key().owner() == "agent")
        {
            Some("a policy may not use a key of the agent")
        } else {
            None
        };
        match reason {
            Some(reason) => {
                obs::detail_refused();
                env.sink
                    .emit(AgentEvent::Warning(Warning::detail_refused(reason)));
                None
            }
            None => Some(detail),
        }
    }

    /// Sets what only the library may set, last, and normalises the scopes (D212, D242, D253).
    fn normalised(
        &self,
        mut detail: AskDetail,
        library: bool,
        entry: &ToolEntry<C>,
        has_session: bool,
    ) -> AskDetail {
        let Some(grants) = &self.grants else {
            return detail;
        };
        let untrusted = entry.untrusted_source();
        for subject in detail.subjects_mut() {
            // a subject of the library's own (an `agent` key, added from the floor) keeps what the library set
            if !library && subject.key().owner() != "agent" {
                subject.set_untrusted(untrusted);
                subject.set_changed(false);
            }
        }
        let truncated = detail.subjects().iter().any(Subject::truncated);
        let scopes = grants.offer_scopes(
            detail.scopes(),
            truncated,
            has_session,
            entry.traits.max_grant_scope,
        );
        detail.set_scopes(scopes);
        detail
    }

    /// The detail the approver is asked about: the policy's, validated, or the library's own for a floor.
    fn asked_detail(
        &self,
        detail: Option<AskDetail>,
        floor: Option<&Floor>,
        view: Option<&GrantsView>,
        entry: &ToolEntry<C>,
        env: &Env<'_, C>,
    ) -> Option<AskDetail> {
        self.grants.as_ref()?;
        let has_session = env.state.session.get().is_some();
        let mut asked = match (detail, floor) {
            (Some(detail), _) => Self::accept_detail(detail, env).map(|mut detail| {
                // the library's floor subject (its key and its `changed` marker) rides along with the policy's
                // subjects, so an approval also records the floor key and the next call is covered by it
                if let Some(floor) = floor.filter(|floor| floor.grantable) {
                    let library = Self::library_detail(floor, entry, view);
                    if let Some(subject) = library.subjects().first() {
                        detail.push_library_subject(subject.clone());
                    }
                }
                self.normalised(detail, false, entry, has_session)
            }),
            (None, Some(floor)) => Some(self.normalised(
                Self::library_detail(floor, entry, view),
                true,
                entry,
                has_session,
            )),
            (None, None) => None,
        };
        // a floor no grant can ever lift is asked Once only: a wider grant would only fill the caps
        if let (Some(detail), Some(floor)) = (asked.as_mut(), floor)
            && !floor.grantable
        {
            detail.set_scopes(vec![GrantScope::Once]);
        }
        asked
    }

    /// The grants that are live now for this call's turn and session, `None` when the agent has no grant state.
    fn live_view(&self, env: &Env<'_, C>) -> Option<GrantsView> {
        self.grants
            .as_ref()
            .map(|grants| grants.live_view(env.state.session.get(), Some(&env.state.turn_grants)))
    }

    /// The grant a `Granted` verdict names, when a live one has this id and this key (D222).
    fn live_grant(view: &GrantsView, id: crate::policy::GrantId, key: &GrantKey) -> Option<Grant> {
        if view.is_live(id, key) {
            view.get(id).cloned()
        } else {
            None
        }
    }

    /// Everything between the policy's verdict and the run: `check` with the live grants, the floor, `Granted`,
    /// the ask, and the grants an approval records (§5, items 2-6).
    #[allow(clippy::result_large_err)] // the `Err` is the finished exchange, built once per denied call
    pub(super) async fn approve(
        &self,
        call: &ToolCall,
        entry: &ToolEntry<C>,
        key: &str,
        env: &Env<'_, C>,
    ) -> Result<Cleared, ToolExchange> {
        let cx = env.cx;
        let floor = self.floor_for(entry, &call.arguments, env.state);
        // a live library grant for the floor's own key covers it, so a granted tool still runs at the limit
        let library_grant_of = |view: &Option<GrantsView>| match (&floor, view) {
            (Some(floor), Some(view)) if floor.grantable => view
                .find(floor.subject.key(), SubjectAction::Other)
                .cloned(),
            _ => None,
        };
        let early = self.live_view(env);
        if floor.is_some() && library_grant_of(&early).is_none() && self.approval_limit_reached(env)
        {
            // a call that must be asked and cannot be: the policy's code does not run (D79)
            return Err(unrun(call.clone(), DenyReason::ApprovalLimit));
        }
        let mut verdict = self.check(call, &entry.spec, cx).await;
        // `check` can await, and a grant can be revoked or dropped meanwhile: the verdict and the library grant
        // are resolved against the grants that are live now, never against the view from before the check
        let view = self.live_view(env);
        let library_grant = library_grant_of(&view);
        let mut admitting: Vec<Grant> = Vec::new();
        let mut covered = false;
        if let Verdict::Granted { grant, key: held } = &verdict {
            match view
                .as_ref()
                .and_then(|view| Self::live_grant(view, *grant, held))
            {
                // a floor is lifted only by a grant of its own key (source and digest for an untrusted tool), and
                // only where the tool is grantable; a grant of the same tool name never lifts it (D219, OD-17)
                Some(live)
                    if floor.as_ref().is_none_or(|floor| {
                        floor.grantable && live.key() == floor.subject.key()
                    }) =>
                {
                    obs::grant_used(live.scope(), live.key());
                    admitting.push(live);
                    covered = true;
                }
                Some(_) => verdict = Verdict::ask(FLOOR_REASON),
                None => verdict = Verdict::ask(STALE_GRANT_REASON),
            }
        }
        if !covered
            && matches!(verdict, Verdict::Allow)
            && let Some(grant) = library_grant
        {
            obs::grant_used(grant.scope(), grant.key());
            admitting.push(grant);
            covered = true;
        }
        if !covered && floor.is_some() {
            verdict = verdict.at_least(Verdict::ask(FLOOR_REASON));
        }

        let mut decision = if covered {
            Decision::Approved
        } else {
            Decision::Allowed
        };
        let mut run_arguments = call.arguments.clone();
        if covered {
            return Ok(Cleared {
                decision,
                run_arguments,
                grants: admitting,
            });
        }
        match verdict {
            Verdict::Deny { reason, .. } => {
                env.state.remember_denied(key.to_owned());
                return Err(unrun(call.clone(), DenyReason::policy(&reason)));
            }
            Verdict::Ask { reason, detail } => {
                // a child turn that inherits its parent's approver asks it first (D107)
                let Some(approver) = env.cx.inherited_approver().or(self.approver.as_ref()) else {
                    obs::no_approver();
                    return Err(unrun(call.clone(), DenyReason::NoApprover));
                };
                let detail = self.asked_detail(detail, floor.as_ref(), view.as_ref(), entry, env);
                let (answer, approval_id) = self
                    .ask(approver, call, &reason, detail.as_ref(), entry, env)
                    .await?;
                match answer {
                    ApprovalDecision::Approve => {
                        decision = Decision::Approved;
                        admitting = self
                            .record(detail.as_ref(), GrantScope::Once, &approval_id, entry, env)
                            .await;
                    }
                    ApprovalDecision::ApproveFor { scope } => {
                        decision = Decision::Approved;
                        let offered = scope == GrantScope::Once
                            || detail
                                .as_ref()
                                .is_some_and(|detail| detail.scopes().contains(&scope));
                        let scope = if offered {
                            scope
                        } else {
                            // never widened, never denied for it (D213)
                            obs::grant_scope_refused(scope);
                            env.sink
                                .emit(AgentEvent::Warning(Warning::grant_scope_refused(
                                    approval_id.clone(),
                                    scope,
                                )));
                            GrantScope::Once
                        };
                        admitting = self
                            .record(detail.as_ref(), scope, &approval_id, entry, env)
                            .await;
                    }
                    ApprovalDecision::ApproveWith { arguments, .. } => {
                        // the policy sees the rewritten call; an `Ask` there counts as approved (D79)
                        let rewritten =
                            ToolCall::new(call.id.clone(), call.name.clone(), arguments.clone());
                        let after = self.check(&rewritten, &entry.spec, cx).await;
                        // read again: the check can await, and the approver took time too
                        let view = self.live_view(env);
                        match after {
                            Verdict::Deny { reason, .. } => {
                                env.state.remember_denied(key.to_owned());
                                return Err(unrun(call.clone(), DenyReason::policy(&reason)));
                            }
                            // an existing grant that covers the rewritten call admits it (S-L4)
                            Verdict::Granted { grant, key: held } => {
                                if let Some(live) = view
                                    .as_ref()
                                    .and_then(|view| Self::live_grant(view, grant, &held))
                                {
                                    obs::grant_used(live.scope(), live.key());
                                    admitting = vec![live];
                                }
                            }
                            // its subjects get Once grants, never wider ones, whatever the approver picked
                            Verdict::Ask {
                                detail: Some(detail),
                                ..
                            } => {
                                let rewritten_detail = Self::accept_detail(detail, env).map(|d| {
                                    self.normalised(
                                        d,
                                        false,
                                        entry,
                                        env.state.session.get().is_some(),
                                    )
                                });
                                admitting = self
                                    .record(
                                        rewritten_detail.as_ref(),
                                        GrantScope::Once,
                                        &approval_id,
                                        entry,
                                        env,
                                    )
                                    .await;
                            }
                            _ => {}
                        }
                        // the floor is read again from the rewritten arguments: an approval of one toolkit is
                        // not an approval of another. A floor the first approval did not cover is asked once
                        // more with its own detail, and a second rewrite is denied.
                        let wider = self.floor_for(entry, &arguments, env.state).filter(|new| {
                            floor
                                .as_ref()
                                .is_none_or(|old| old.subject.key() != new.subject.key())
                        });
                        if let Some(new_floor) = wider {
                            let covered = new_floor.grantable
                                && (admitting.iter().any(|g| g.key() == new_floor.subject.key())
                                    || view.as_ref().is_some_and(|view| {
                                        view.find(new_floor.subject.key(), SubjectAction::Other)
                                            .is_some()
                                    }));
                            if covered {
                                if let Some(live) = view.as_ref().and_then(|view| {
                                    view.find(new_floor.subject.key(), SubjectAction::Other)
                                }) && admitting.is_empty()
                                {
                                    obs::grant_used(live.scope(), live.key());
                                    admitting = vec![live.clone()];
                                }
                            } else {
                                let again = self.asked_detail(
                                    None,
                                    Some(&new_floor),
                                    view.as_ref(),
                                    entry,
                                    env,
                                );
                                let (second, second_id) = self
                                    .ask(
                                        approver,
                                        &rewritten,
                                        FLOOR_REASON,
                                        again.as_ref(),
                                        entry,
                                        env,
                                    )
                                    .await?;
                                match second {
                                    ApprovalDecision::Approve
                                    | ApprovalDecision::ApproveFor { .. } => {
                                        // a wider answer is narrowed to Once, and says so as the first ask does
                                        if let ApprovalDecision::ApproveFor { scope } = &second
                                            && *scope != GrantScope::Once
                                        {
                                            obs::grant_scope_refused(*scope);
                                            env.sink.emit(AgentEvent::Warning(
                                                Warning::grant_scope_refused(
                                                    second_id.clone(),
                                                    *scope,
                                                ),
                                            ));
                                        }
                                        admitting = self
                                            .record(
                                                again.as_ref(),
                                                GrantScope::Once,
                                                &second_id,
                                                entry,
                                                env,
                                            )
                                            .await;
                                    }
                                    ApprovalDecision::Deny { reason, .. } => {
                                        env.state.remember_denied(key.to_owned());
                                        return Err(unrun(
                                            call.clone(),
                                            DenyReason::approver(&reason),
                                        ));
                                    }
                                    _ => {
                                        env.state.remember_denied(key.to_owned());
                                        return Err(unrun(
                                            call.clone(),
                                            DenyReason::policy(
                                                "the rewritten call needs another approval",
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                        decision = Decision::rewritten(arguments.clone());
                        run_arguments = arguments;
                    }
                    ApprovalDecision::Deny { reason, .. } => {
                        env.state.remember_denied(key.to_owned());
                        return Err(unrun(call.clone(), DenyReason::approver(&reason)));
                    }
                    // an answer a later version adds is not known to be safe: refuse it
                    #[allow(unreachable_patterns)]
                    _ => {
                        env.state.remember_denied(key.to_owned());
                        return Err(unrun(call.clone(), DenyReason::policy("the policy failed")));
                    }
                }
            }
            Verdict::Allow => {}
            // a verdict a later version adds is not known to be safe: refuse it
            #[allow(unreachable_patterns)]
            _ => {
                env.state.remember_denied(key.to_owned());
                return Err(unrun(call.clone(), DenyReason::policy("the policy failed")));
            }
        }
        Ok(Cleared {
            decision,
            run_arguments,
            grants: admitting,
        })
    }

    /// Records a grant on every subject of `detail` for `scope` (D213, D214): saved first when it goes to the
    /// sink (D216), held where its scope lives, and reported. Returns the grants that admit this call, each with
    /// the scope it is really held under.
    async fn record(
        &self,
        detail: Option<&AskDetail>,
        scope: GrantScope,
        approval_id: &crate::ids::ApprovalId,
        entry: &ToolEntry<C>,
        env: &Env<'_, C>,
    ) -> Vec<Grant> {
        let (Some(detail), Some(grants)) = (detail, self.grants.as_ref()) else {
            return Vec::new();
        };
        let (scrub, redactor) = self.scrubber(env.state);
        let session = env.state.session.get();
        let has_session = session.is_some();
        let sink_cx = SinkContext::new(env.cx.session().cloned(), Some(env.cx.turn_id().clone()));
        // one deadline for every sink call of this admission (BE-M7)
        let budget = SinkBudget::new(grants.limits().sink_timeout);
        let cancel = env.cx.cancel();
        let mut admitting = Vec::new();
        for subject in detail.subjects() {
            if scope != GrantScope::Once && subject.changed() {
                self.rekey(subject, grants, session, &sink_cx, &budget, env)
                    .await;
            }
            let wanted = Grant::recorded(fresh_id(), subject, scope, &entry.spec.name, now_ms());
            // a grant of the same key, action and scope is replaced: the sink hears the revoke of the old one
            // first, so a store keyed by key (not id) ends with the new entry
            let mut replaced = Vec::new();
            if matches!(scope, GrantScope::Session | GrantScope::Always)
                && let Some(view) = self.live_view(env)
            {
                let same: Vec<Grant> = view
                    .iter()
                    .filter(|g| {
                        g.scope() == scope
                            && g.key() == wanted.key()
                            && g.action() == wanted.action()
                    })
                    .cloned()
                    .collect();
                for old in same {
                    let revoked = grants
                        .unsave_grant(&old, &sink_cx, &budget, Some(cancel))
                        .await;
                    self.report_revoked(&old, RevokeReason::Replaced, revoked, env);
                    replaced.push(old.id());
                }
            }
            let saved = grants
                .save_grant(wanted, has_session, &sink_cx, &budget, Some(cancel))
                .await;
            if let Some(error) = &saved.error {
                env.sink.emit(AgentEvent::Warning(Warning::grant_not_saved(
                    approval_id.clone(),
                    &self.sink_text(env, &error.to_string()),
                )));
            }
            let mut held = saved.grant;
            let added = match held.scope() {
                GrantScope::Once => Added::Held(Vec::new()),
                GrantScope::Turn => grants.hold_turn(&env.state.turn_grants, held.clone()),
                GrantScope::Session => session.map_or(Added::NotHeld, |session| {
                    grants.hold_session(session, held.clone())
                }),
                GrantScope::Always => grants.hold_always(session, held.clone()),
            };
            match added {
                Added::NotHeld => {
                    // nowhere to hold it (a cap of 0): it admits this call only, and is never held wider
                    held = held.with_scope(GrantScope::Once);
                }
                Added::Held(dropped) => {
                    for old in dropped {
                        if replaced.contains(&old.id()) {
                            continue; // already revoked, before the save
                        }
                        let same = old.scope() == held.scope()
                            && old.key() == held.key()
                            && old.action() == held.action();
                        let revoked = grants
                            .unsave_grant(&old, &sink_cx, &budget, Some(cancel))
                            .await;
                        let reason = if same {
                            RevokeReason::Replaced
                        } else {
                            RevokeReason::Cap
                        };
                        self.report_revoked(&old, reason, revoked, env);
                    }
                }
            }
            obs::grant_recorded(held.scope(), held.key(), saved.saved);
            let shown = if scrub {
                held.scrubbed(redactor)
            } else {
                held.clone()
            };
            env.sink.emit(AgentEvent::GrantRecorded {
                grant: shown,
                saved: saved.saved,
            });
            admitting.push(held);
        }
        admitting
    }

    /// A wider approval of a changed tool definition replaces the old grants of that tool: they leave their set
    /// and go to the sink's `revoke`, so the app's store ends with one current entry (D252).
    async fn rekey(
        &self,
        subject: &Subject,
        grants: &GrantState,
        session: Option<&crate::session::Session>,
        sink_cx: &SinkContext,
        budget: &SinkBudget,
        env: &Env<'_, C>,
    ) {
        let key = subject.key();
        let Some(slash) = key.value().rfind('#') else {
            return;
        };
        let prefix = &key.value()[..=slash];
        let view = grants.live_view(session, Some(&env.state.turn_grants));
        let olds: Vec<Grant> = view
            .iter()
            .filter(|g| {
                let held = g.key();
                held.owner() == "agent"
                    && held.kind() == "tool"
                    && held.value().starts_with(prefix)
                    && held != key
            })
            .cloned()
            .collect();
        for old in olds {
            let removed = match old.scope() {
                GrantScope::Once => None,
                GrantScope::Turn => cell_remove(&env.state.turn_grants, old.id()),
                GrantScope::Session => session.and_then(|s| cell_remove(s.grants_cell(), old.id())),
                GrantScope::Always => match (grants.mode(), session) {
                    (StandingGrants::PerSession, Some(s)) => cell_remove(s.grants_cell(), old.id()),
                    _ => grants.remove_standing_now(old.id()),
                },
            };
            if let Some(gone) = removed {
                let revoked = grants
                    .unsave_grant(&gone, sink_cx, budget, Some(env.cx.cancel()))
                    .await;
                self.report_revoked(&gone, RevokeReason::Rekeyed, revoked, env);
            }
        }
    }

    /// Text the app's sink wrote (an error reason): scrubbed always, whatever `redact_content` says, because it
    /// can hold a path or a token, and the start of a secret that the sink's 256-byte cap cut is dropped.
    fn sink_text(&self, env: &Env<'_, C>, text: &str) -> String {
        let redactor = self.scrubber(env.state).1;
        let mut clean = redactor.scrub(text).into_owned();
        trim_cut_secret(redactor, &mut clean);
        clean
    }

    /// The event and the warning for a grant that left its set.
    fn report_revoked(
        &self,
        grant: &Grant,
        reason: RevokeReason,
        result: Result<(), crate::policy::GrantSinkError>,
        env: &Env<'_, C>,
    ) {
        let (scrub, redactor) = self.scrubber(env.state);
        let saved = result.is_ok();
        obs::grant_revoked(grant.scope(), grant.key(), reason, saved);
        if let Err(error) = &result {
            env.sink
                .emit(AgentEvent::Warning(Warning::grant_not_revoked(
                    grant.id(),
                    &self.sink_text(env, &error.to_string()),
                )));
        }
        if matches!(reason, RevokeReason::Cap) {
            env.sink.emit(AgentEvent::Warning(Warning::grant_dropped(
                "the cap of its scope was reached",
            )));
        }
        let shown = if scrub {
            grant.scrubbed(redactor)
        } else {
            grant.clone()
        };
        env.sink.emit(AgentEvent::GrantRevoked {
            grant: shown,
            reason,
            saved,
        });
    }
}
