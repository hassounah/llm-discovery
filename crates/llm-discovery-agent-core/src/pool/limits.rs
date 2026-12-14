//! Per-origin limits (TRD 4.10, D63, D94). Data only in step 2.1; the priority limiter is step 2.4.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use llm_discovery_client::Url;

/// How many calls may run against one origin at a time. Shareable across pools; no global state (D94).
///
/// # Example
///
/// ```
/// use std::num::NonZeroUsize;
/// use llm_discovery_agent_core::OriginLimits;
///
/// let limits = OriginLimits::new().with_default(NonZeroUsize::new(2).unwrap());
/// assert_eq!(limits.default_permits().get(), 2);
/// ```
#[derive(Debug, Clone)]
pub struct OriginLimits {
    shared: Arc<Shared>,
}

#[derive(Debug)]
struct Shared {
    default: NonZeroUsize,
    per_origin: BTreeMap<String, NonZeroUsize>,
}

impl OriginLimits {
    /// One permit per origin (D63).
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                default: NonZeroUsize::MIN,
                per_origin: BTreeMap::new(),
            }),
        }
    }

    /// Sets the default permits per origin.
    #[must_use]
    pub fn with_default(self, permits: NonZeroUsize) -> Self {
        Self {
            shared: Arc::new(Shared {
                default: permits,
                per_origin: self.shared.per_origin.clone(),
            }),
        }
    }

    /// Sets the permits of one origin.
    #[must_use]
    pub fn with_limit(self, origin: &Url, permits: NonZeroUsize) -> Self {
        let mut per_origin = self.shared.per_origin.clone();
        per_origin.insert(origin.as_str().to_owned(), permits);
        Self {
            shared: Arc::new(Shared {
                default: self.shared.default,
                per_origin,
            }),
        }
    }

    /// The default permits.
    #[must_use]
    pub fn default_permits(&self) -> NonZeroUsize {
        self.shared.default
    }

    /// The permits of `origin`.
    #[must_use]
    pub fn permits_for(&self, origin: &Url) -> NonZeroUsize {
        self.shared
            .per_origin
            .get(origin.as_str())
            .copied()
            .unwrap_or(self.shared.default)
    }
}

impl Default for OriginLimits {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_one_permit_and_overrides_apply_per_origin() {
        let a = Url::parse("http://a:1/").unwrap();
        let b = Url::parse("http://b:1/").unwrap();
        let limits = OriginLimits::new();
        assert_eq!(limits.permits_for(&a).get(), 1);
        let limits = limits
            .with_limit(&a, NonZeroUsize::new(3).unwrap())
            .with_default(NonZeroUsize::new(2).unwrap());
        assert_eq!(limits.permits_for(&a).get(), 3);
        assert_eq!(limits.permits_for(&b).get(), 2);
        assert_eq!(OriginLimits::default().default_permits().get(), 1);
    }
}
