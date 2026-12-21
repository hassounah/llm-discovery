//! The catalogue's leaf types (TRD 3.3): one row per toolkit or skill, the hit a search returns and its error.
//!
//! B6 writes the catalogue model and the tier renderers; step 0 freezes the types.

#![allow(dead_code)] // A4 is the first caller of the renderers

use crate::config::Notices;
use crate::error::echo;
use crate::fence::fence;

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

    /// The sanitized reason, for the warning.
    pub(crate) fn reason(&self) -> &str {
        &self.reason
    }
}

/// The three renderings of the toolkits section, widest first (D182). The turn takes the first that fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tier {
    /// Every toolkit with its description and tools.
    Full,
    /// The loaded names, then the other names up to a cap.
    Names,
    /// The loaded names, then how many more there are.
    Count,
}

impl Tier {
    /// The tiers in the order that the turn tries them.
    pub(crate) const ALL: [Tier; 3] = [Tier::Full, Tier::Names, Tier::Count];
}

/// The most names that tier 2 lists before it counts the rest.
const NAMES_SHOWN: usize = 8;

/// The turn's catalogue: the toolkits that may be shown, and the skills that are still loadable (TRD 3.10). It
/// is the one item list behind the section renderers and the search. Built once per turn; the items are
/// already filtered, so nothing in it is hidden.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Catalogue {
    items: Vec<CatalogueItem>,
}

impl Catalogue {
    /// A catalogue over `items`, in registration order.
    pub(crate) fn new(items: Vec<CatalogueItem>) -> Self {
        Self { items }
    }

    /// The rows, for the search.
    pub(crate) fn items(&self) -> &[CatalogueItem] {
        &self.items
    }

    /// Whether any toolkit is catalogued.
    pub(crate) fn has_toolkits(&self) -> bool {
        self.toolkits().next().is_some()
    }

    /// Whether anything at all is catalogued.
    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn toolkits(&self) -> impl Iterator<Item = &CatalogueItem> {
        self.items
            .iter()
            .filter(|item| item.kind == CatalogueKind::Toolkit)
    }

    /// The toolkits, the loaded ones first, then in registration order.
    fn ordered_toolkits(&self) -> Vec<&CatalogueItem> {
        let (loaded, rest): (Vec<_>, Vec<_>) = self.toolkits().partition(|item| item.loaded);
        loaded.into_iter().chain(rest).collect()
    }

    /// The toolkits section at `tier`, from validated fields (never fenced). It is ASCII except the ellipsis tier 2 writes when it cuts a list. `loader` and
    /// `search` are the meta-tool names; `search_offered` says whether `find_tools` is offered this turn, which
    /// adds the search wording and, in tier 1, ends the instruction with the line about skills (UX-L4). Empty
    /// when there is no toolkit.
    pub(crate) fn render(
        &self,
        tier: Tier,
        loader: &str,
        search: &str,
        search_offered: bool,
    ) -> String {
        let kits = self.ordered_toolkits();
        if kits.is_empty() {
            return String::new();
        }
        let loaded: Vec<&str> = kits
            .iter()
            .filter(|k| k.loaded)
            .map(|k| k.name.as_str())
            .collect();
        let available: Vec<&str> = kits
            .iter()
            .filter(|k| !k.loaded)
            .map(|k| k.name.as_str())
            .collect();
        let loaded_line = if loaded.is_empty() {
            "none".to_owned()
        } else {
            loaded.join(", ")
        };
        match tier {
            Tier::Full => {
                let mut out = format!(
                    "## Toolkits\nTools are grouped in toolkits, and only the tools of loaded toolkits can be called. Load one with {loader}(name=\"<toolkit>\"); its tools are offered from your next step and stay loaded in later turns."
                );
                if search_offered {
                    out.push_str(&format!(" {search} also finds skills."));
                }
                for kit in kits {
                    out.push_str(&format!(
                        "\n- {}{}: {} Tools: {}.",
                        kit.name,
                        if kit.loaded { " (loaded)" } else { "" },
                        sentence(&kit.description),
                        kit.tools.join(", ")
                    ));
                }
                out
            }
            Tier::Names => {
                let how = if search_offered {
                    format!(
                        "Find one with {search}(query=\"<words>\"), then load it with {loader}(name=\"<toolkit>\")."
                    )
                } else {
                    format!("Load one with {loader}(name=\"<toolkit>\").")
                };
                let mut out = format!(
                    "## Toolkits\nTools are grouped in toolkits, and only the tools of loaded toolkits can be called. {how}\nLoaded: {loaded_line}."
                );
                if !available.is_empty() {
                    let shown = available.len().min(NAMES_SHOWN);
                    out.push_str(&format!(" Available: {}", available[..shown].join(", ")));
                    if available.len() > shown {
                        out.push_str(&format!(", … (+{} more)", available.len() - shown));
                    }
                    out.push('.');
                }
                out
            }
            Tier::Count => {
                let mut out =
                    format!("## Toolkits\nTools are grouped in toolkits. Loaded: {loaded_line}.");
                if !available.is_empty() {
                    out.push_str(&format!(" {} more are available", available.len()));
                    if search_offered {
                        out.push_str(&format!(": find them with {search}(query=\"<words>\")"));
                    }
                    out.push('.');
                }
                out
            }
        }
    }

    /// The `find_tools` result for `hits` (TRD 3.10): a fixed format that never echoes the query. Trusted rows
    /// first, then the untrusted skills inside the catalogue fence, as in D96. Hits that point outside the
    /// items are skipped.
    pub(crate) fn render_results(
        &self,
        hits: &[CatalogueHit],
        loader: &str,
        skill_tool: &str,
        notices: &Notices,
    ) -> String {
        let rows: Vec<&CatalogueItem> = hits
            .iter()
            .filter_map(|hit| self.items.get(hit.index))
            .collect();
        if rows.is_empty() {
            return NO_MATCH.to_owned();
        }
        let line = |item: &CatalogueItem| match item.kind {
            CatalogueKind::Toolkit if item.loaded => format!(
                "- toolkit {} (loaded): {} Tools: {}.",
                item.name,
                sentence(&item.description),
                item.tools.join(", ")
            ),
            CatalogueKind::Toolkit => format!(
                "- toolkit {}: {} Load: {loader}(name=\"{}\")",
                item.name,
                sentence(&item.description),
                item.name
            ),
            CatalogueKind::Skill => format!(
                "- skill {}: {} Load: {skill_tool}(name=\"{}\")",
                item.name,
                sentence(&item.description),
                item.name
            ),
        };
        let (untrusted, trusted): (Vec<&CatalogueItem>, Vec<&CatalogueItem>) =
            rows.iter().partition(|item| item.untrusted);
        let noun = if rows.len() == 1 { "match" } else { "matches" };
        let mut out = format!("{} {noun}:", rows.len());
        for item in trusted {
            out.push('\n');
            out.push_str(&line(item));
        }
        if !untrusted.is_empty() {
            let body: Vec<String> = untrusted.into_iter().map(line).collect();
            out.push('\n');
            out.push_str(&fence(
                &notices.fence_catalogue,
                &notices.fences(),
                &body.join("\n"),
            ));
        }
        out
    }
}

/// The result when nothing matched (TRD 3.10).
pub(crate) const NO_MATCH: &str =
    "no match; try other words, or a single word such as \"file\" or \"web\"";

/// `text` with one line's worth of whitespace, ending in a full stop, so that a following sentence reads on.
fn sentence(text: &str) -> String {
    let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.ends_with(['.', '!', '?']) {
        one_line
    } else {
        format!("{one_line}.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::*;

        #[test]
        fn leaf_item_defaults() {
            let item = CatalogueItem::new(CatalogueKind::Toolkit, "fs", "files");
            assert!(
                item.tags.is_empty() && item.tools.is_empty() && !item.loaded && !item.untrusted
            );
        }

        #[test]
        fn leaf_search_error_is_sanitized() {
            let error = SearchError::new("bad\u{202E}\nthing");
            assert!(!error.to_string().contains('\n'));
            assert!(!error.to_string().contains('\u{202E}'));
            assert_eq!(CatalogueHit::new(2, 7), CatalogueHit { index: 2, score: 7 });
        }

        /// A catalogue with a loaded `fs`, two more toolkits and a trusted and an untrusted skill.
        pub(crate) fn sample() -> Catalogue {
            let mut fs = CatalogueItem::new(
                CatalogueKind::Toolkit,
                "fs",
                "List, find, read, search and edit files in the allowed folders.",
            );
            fs.loaded = true;
            fs.tags = vec!["files".into(), "edit".into()];
            fs.tools = ["list_files", "find_files", "read_file"]
                .map(String::from)
                .to_vec();
            let mut git =
                CatalogueItem::new(CatalogueKind::Toolkit, "git", "Read the repository history");
            git.tags = vec!["history".into(), "commits".into()];
            git.tools = ["git_log", "git_show"].map(String::from).to_vec();
            let mut http = CatalogueItem::new(CatalogueKind::Toolkit, "http", "Fetch web pages.");
            http.tools = vec!["http_get".into()];
            let review = CatalogueItem::new(CatalogueKind::Skill, "code-review", "Review a diff.");
            let mut outside =
                CatalogueItem::new(CatalogueKind::Skill, "from-afar", "Something imported.");
            outside.untrusted = true;
            Catalogue::new(vec![git, fs, http, review, outside])
        }

        #[test]
        fn c01_tier_texts_are_pinned() {
            let cat = sample();
            for (tier, search, name) in [
                (Tier::Full, false, "tier1"),
                (Tier::Full, true, "tier1_search"),
                (Tier::Names, true, "tier2"),
                (Tier::Names, false, "tier2_no_search"),
                (Tier::Count, true, "tier3"),
                (Tier::Count, false, "tier3_no_search"),
            ] {
                let text = cat.render(tier, "load_toolkit", "find_tools", search);
                assert!(text.is_ascii(), "{name} is ASCII except the ellipsis");
                insta::assert_snapshot!(format!("c01_{name}"), text);
            }
        }

        #[test]
        fn c01_each_tier_is_shorter_and_within_the_budget() {
            let cat = sample();
            let sizes: Vec<usize> = Tier::ALL
                .iter()
                .map(|t| cat.render(*t, "load_toolkit", "find_tools", true).len())
                .collect();
            assert!(sizes[0] > sizes[1] && sizes[1] > sizes[2]);
            // about four bytes a token: the 512-token budget holds the widest tier of this sample
            assert!(sizes[0] / 4 <= 512);
        }

        #[test]
        fn c01_tier_two_caps_the_names_and_loaded_come_first() {
            let items: Vec<CatalogueItem> = (0..20)
                .map(|n| CatalogueItem::new(CatalogueKind::Toolkit, &format!("kit{n}"), "x"))
                .collect();
            let text = Catalogue::new(items).render(Tier::Names, "l", "s", true);
            assert!(text.contains("Loaded: none."));
            assert!(text.contains("kit0, kit1"));
            assert!(text.contains("… (+12 more)"));
            assert!(!text.contains("kit8"));
            let loaded = sample().render(Tier::Full, "l", "s", false);
            let fs_at = loaded.find("- fs (loaded)").unwrap();
            assert!(fs_at < loaded.find("- git").unwrap());
        }

        #[test]
        fn c01_no_toolkits_renders_nothing() {
            let skills = Catalogue::new(vec![CatalogueItem::new(CatalogueKind::Skill, "s", "d")]);
            assert!(!skills.has_toolkits() && !skills.is_empty());
            assert_eq!(skills.render(Tier::Full, "l", "s", true), "");
            assert!(Catalogue::default().is_empty());
        }

        #[test]
        fn c10_untrusted_skill_results_are_inside_the_fence() {
            let cat = sample();
            let notices = Notices::default();
            let hits = [
                CatalogueHit::new(4, 3),
                CatalogueHit::new(1, 9),
                CatalogueHit::new(3, 2),
                CatalogueHit::new(99, 1),
            ];
            let text = cat.render_results(&hits, "load_toolkit", "load_skill", &notices);
            assert!(text.starts_with("3 matches:"));
            let open = text.find("from-afar").unwrap();
            let fenced = fence(&notices.fence_catalogue, &notices.fences(), "x");
            let (before, _) = fenced.split_once('x').unwrap();
            assert!(text[..open].contains(before.trim()));
            assert!(text.find("code-review").unwrap() < open);
            assert!(text.contains("- toolkit fs (loaded): List, find, read, search and edit files in the allowed folders. Tools: list_files, find_files, read_file."));
            assert!(text.contains("Load: load_skill(name=\"code-review\")"));
        }

        #[test]
        fn c10_results_for_one_and_none() {
            let cat = sample();
            let notices = Notices::default();
            let one = cat.render_results(
                &[CatalogueHit::new(0, 1)],
                "load_toolkit",
                "load_skill",
                &notices,
            );
            assert_eq!(
                one,
                "1 match:\n- toolkit git: Read the repository history. Load: load_toolkit(name=\"git\")"
            );
            let none = cat.render_results(&[], "load_toolkit", "load_skill", &notices);
            assert_eq!(none, NO_MATCH);
        }
    }
}
