//! The catalogue's leaf types (TRD 3.3): one row per toolkit or skill, the hit a search returns and its error.
//!
//! B6 writes the catalogue model and the tier renderers; step 0 freezes the types.

use crate::error::echo;

/// The longest search failure reason, in bytes.
const MAX_REASON_BYTES: usize = 256;

/// What a catalogue row names.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatalogueKind {
    /// A toolkit.
    Toolkit,
    /// A skill.
    Skill,
}

/// One row of the catalogue that `find_tools` searches. Relevance, not authorization: the rows hold only what
/// may be shown to the model.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogueItem {
    /// A toolkit or a skill.
    pub kind: CatalogueKind,
    /// The toolkit or skill name.
    pub name: String,
    /// One line about it.
    pub description: String,
    /// Toolkit tags, or skill triggers.
    pub tags: Vec<String>,
    /// A toolkit's tool names; empty for a skill.
    pub tools: Vec<String>,
    /// Whether it is loaded now.
    pub loaded: bool,
    /// An untrusted skill: the result shows it inside the catalogue fence.
    pub untrusted: bool,
}

impl CatalogueItem {
    /// A row with no tags, no tools, not loaded and trusted. The library builds the real rows (B6).
    #[allow(dead_code)]
    pub(crate) fn new(kind: CatalogueKind, name: &str, description: &str) -> Self {
        Self {
            kind,
            name: name.to_owned(),
            description: description.to_owned(),
            tags: Vec::new(),
            tools: Vec::new(),
            loaded: false,
            untrusted: false,
        }
    }
}

/// One match: the index into the items a search was given, and a score (higher is better).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogueHit {
    /// The index into `items`.
    pub index: usize,
    /// The relevance score.
    pub score: u32,
}

impl CatalogueHit {
    /// A hit on `items[index]`.
    #[must_use]
    pub fn new(index: usize, score: u32) -> Self {
        Self { index, score }
    }
}

/// A catalogue search that failed. The reason is sanitized and capped.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::SearchError;
///
/// let error = SearchError::new("index offline");
/// assert_eq!(error.to_string(), "the catalogue search failed: index offline");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("the catalogue search failed: {reason}")]
pub struct SearchError {
    reason: String,
}

impl SearchError {
    /// A failure with `reason`, sanitized and capped at 256 bytes, like `SkillError::source`.
    #[must_use]
    pub fn new(reason: &str) -> Self {
        let mut clean = echo(reason);
        if clean.len() > MAX_REASON_BYTES {
            let mut end = MAX_REASON_BYTES;
            while !clean.is_char_boundary(end) {
                end -= 1;
            }
            clean.truncate(end);
        }
        Self { reason: clean }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::*;

        #[test]
        fn c01_item_defaults() {
            let item = CatalogueItem::new(CatalogueKind::Toolkit, "fs", "files");
            assert!(
                item.tags.is_empty() && item.tools.is_empty() && !item.loaded && !item.untrusted
            );
        }

        #[test]
        fn c02_search_error_is_sanitized() {
            let error = SearchError::new("bad\u{202E}\nthing");
            assert!(!error.to_string().contains('\n'));
            assert!(!error.to_string().contains('\u{202E}'));
            assert_eq!(CatalogueHit::new(2, 7), CatalogueHit { index: 2, score: 7 });
        }
    }
}
