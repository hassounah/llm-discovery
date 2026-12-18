//! A hand-written TRACE capture subscriber (no `tracing-subscriber` dependency): it records every event and
//! span field of the thread that installed it, so a test can look for text that must never be logged.

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

/// One captured record.
#[derive(Debug, Clone)]
pub struct Entry {
    pub target: String,
    pub level: String,
    pub text: String,
}

/// Every event and span of the installing thread.
#[derive(Clone, Default)]
pub struct Capture {
    records: Arc<Mutex<Vec<Entry>>>,
    spans: Arc<Mutex<HashMap<u64, &'static Metadata<'static>>>>,
    next_span: Arc<AtomicU64>,
}

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        let _ = write!(self.0, "{}={value:?} ", field.name());
    }
}

impl Capture {
    /// Installs the capture for this thread; the guard removes it.
    pub fn install() -> (Self, tracing::subscriber::DefaultGuard) {
        let capture = Self::default();
        let guard = tracing::subscriber::set_default(capture.clone());
        (capture, guard)
    }

    fn push(&self, metadata: &Metadata<'_>, fields: String) {
        self.records
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Entry {
                target: metadata.target().to_owned(),
                level: metadata.level().to_string(),
                text: format!("{} {fields}", metadata.name()),
            });
    }

    /// Every record so far.
    pub fn all(&self) -> Vec<Entry> {
        self.records
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Whether `needle` is in any record.
    pub fn contains(&self, needle: &str) -> bool {
        self.all().iter().any(|e| e.text.contains(needle))
    }

    /// The WARN records that contain `needle`.
    pub fn warns(&self, needle: &str) -> Vec<Entry> {
        self.all()
            .into_iter()
            .filter(|e| e.level == "WARN" && e.text.contains(needle))
            .collect()
    }
}

impl Subscriber for Capture {
    /// Always interested: a thread of the same test binary that has no subscriber must not cache a callsite as
    /// disabled for the thread that has this one.
    fn register_callsite(&self, _: &'static Metadata<'static>) -> tracing::subscriber::Interest {
        tracing::subscriber::Interest::always()
    }
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, attributes: &Attributes<'_>) -> Id {
        let mut fields = Fields(String::new());
        attributes.record(&mut fields);
        self.push(attributes.metadata(), fields.0);
        let id = self.next_span.fetch_add(1, Ordering::SeqCst) + 1;
        self.spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id, attributes.metadata());
        Id::from_u64(id)
    }
    fn record(&self, id: &Id, values: &Record<'_>) {
        let metadata = self
            .spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id.into_u64())
            .copied();
        if let Some(metadata) = metadata {
            let mut fields = Fields(String::new());
            values.record(&mut fields);
            self.push(metadata, fields.0);
        }
    }
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        self.push(event.metadata(), fields.0);
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}
