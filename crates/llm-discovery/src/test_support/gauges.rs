//! Counters for asserting concurrency in tests: how many operations are in flight, and the peak.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// An in-flight counter that remembers its peak.
#[derive(Debug, Default)]
pub(crate) struct Gauge {
    current: AtomicUsize,
    peak: AtomicUsize,
}

/// Decrements the gauge when dropped.
#[derive(Debug)]
pub(crate) struct GaugeGuard {
    gauge: Arc<Gauge>,
}

impl Gauge {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Marks one operation as started, until the guard is dropped.
    pub(crate) fn enter(self: &Arc<Self>) -> GaugeGuard {
        let now = self.current.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        GaugeGuard {
            gauge: Arc::clone(self),
        }
    }

    pub(crate) fn current(&self) -> usize {
        self.current.load(Ordering::SeqCst)
    }

    pub(crate) fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

impl Drop for GaugeGuard {
    fn drop(&mut self) {
        self.gauge.current.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_current_and_peak() {
        let g = Gauge::new();
        let a = g.enter();
        let b = g.enter();
        assert_eq!((g.current(), g.peak()), (2, 2));
        drop(a);
        assert_eq!((g.current(), g.peak()), (1, 2));
        drop(b);
        let _c = g.enter();
        assert_eq!((g.current(), g.peak()), (1, 2));
    }
}
