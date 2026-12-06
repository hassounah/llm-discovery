//! Captures `tracing` output so a test can assert that a value was never logged.
//!
//! The capture is installed for the current thread with [`capture`] and lasts as long as the
//! returned guard. `#[tokio::test]` runs on one thread, so it covers everything the test awaits.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::subscriber::DefaultGuard;
use tracing::{Event, Metadata, Subscriber};

/// Everything logged so far, spans and events, as text.
#[derive(Debug, Clone, Default)]
pub(crate) struct Captured(Arc<Mutex<String>>);

impl Captured {
    /// The captured text.
    pub(crate) fn text(&self) -> String {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn push(&self, line: &str) {
        let mut text = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        text.push_str(line);
        text.push('\n');
    }
}

struct Line(String);

impl Visit for Line {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        // Writing to a String cannot fail.
        let _ = write!(self.0, " {}={value:?}", field.name());
    }
}

struct Collector(Captured);

impl Subscriber for Collector {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        let mut line = Line(format!("span {}", attrs.metadata().name()));
        attrs.record(&mut line);
        self.0.push(&line.0);
        Id::from_u64(1)
    }

    fn record(&self, _: &Id, values: &Record<'_>) {
        let mut line = Line("record".to_owned());
        values.record(&mut line);
        self.0.push(&line.0);
    }

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut line = Line(format!(
            "{} {}",
            event.metadata().level(),
            event.metadata().target()
        ));
        event.record(&mut line);
        self.0.push(&line.0);
    }

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}
}

/// Installs a capturing subscriber for this thread until the guard drops.
pub(crate) fn capture() -> (DefaultGuard, Captured) {
    let captured = Captured::default();
    let guard = tracing::subscriber::set_default(Collector(captured.clone()));
    (guard, captured)
}

/// Installs a capturing subscriber for the whole process, once, and returns what it collects.
/// For a test binary that checks every thread (the black-box canary); later calls share it.
#[allow(dead_code)] // used by `tests/canary.rs`, which includes this file by path
pub(crate) fn capture_global() -> Captured {
    static CAPTURED: OnceLock<Captured> = OnceLock::new();
    CAPTURED
        .get_or_init(|| {
            let captured = Captured::default();
            // Another subscriber may already be set; then nothing is collected here and the
            // caller's assertions on the captured text would be vacuous, so say so loudly.
            assert!(
                tracing::subscriber::set_global_default(Collector(captured.clone())).is_ok(),
                "a global tracing subscriber was already installed"
            );
            captured
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_and_their_fields_are_captured() {
        let (_guard, captured) = capture();
        tracing::warn!(target: "probe", token = "canary-value", "something happened");
        let text = captured.text();
        assert!(text.contains("WARN probe"), "{text}");
        assert!(
            text.contains("canary-value") && text.contains("something happened"),
            "{text}"
        );
    }

    #[test]
    fn the_capture_ends_with_its_guard() {
        let captured = {
            let (_guard, captured) = capture();
            captured
        };
        tracing::warn!("after the guard");
        assert!(captured.text().is_empty());
    }
}
