//! The catalogue search seam (TRD 3.3, 3.11) and its built-in word matcher.
//!
//! `WordMatch` is pure and deterministic. [`search_with_fallback`] runs an app's own search under a timeout,
//! the cancel token and `catch_unwind`, narrows its hits, and falls back to `WordMatch` when it fails (D184).

#![allow(dead_code)] // A4 is the first caller of the crate-private parts

use std::collections::HashSet;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use futures_util::FutureExt;

use super::catalogue::{CatalogueHit, CatalogueItem, CatalogueKind, SearchError};
use crate::agent::TurnContext;
use crate::ids::BoxFuture;

/// The longest query `find_tools` accepts, in bytes (X09).
pub(crate) const MAX_QUERY_BYTES: usize = 200;

/// The most words of a query that are used.
const MAX_QUERY_WORDS: usize = 16;

/// How long an app's own search may run (D184).
pub(crate) const SEARCH_TIMEOUT: Duration = Duration::from_secs(10);

/// Words that never help a search.
const STOP_WORDS: [&str; 24] = [
    "a", "an", "the", "to", "of", "in", "on", "for", "and", "or", "with", "my", "me", "i", "is",
    "it", "this", "that", "please", "can", "you", "use", "tool", "tools",
];

/// The weight of a word that matches a name, a tag, a tool name and a description.
const WEIGHT_NAME: u32 = 6;
const WEIGHT_TAG: u32 = 4;
const WEIGHT_TOOL: u32 = 3;
const WEIGHT_DESCRIPTION: u32 = 2;

/// The shortest word that may match as a prefix.
const MIN_PREFIX: usize = 3;

/// Searches the catalogue for `find_tools` (D184). Return indices into `items`; the library keeps only valid,
/// distinct ones, in order, at most `limit`. Relevance, not authorization: `items` holds only what may be shown.
///
/// The library runs a search under a 10 s timeout, the turn's cancel token and `catch_unwind`, and falls back to
/// [`WordMatch`] when it fails. Two limits of that: a search that blocks its thread without ever yielding cannot
/// be timed out, so do blocking work with `spawn_blocking`; and a panic is caught, but the process panic hook
/// still runs and may print the message.
pub trait CatalogueSearch<C = ()>: Send + Sync {
    /// The hits for `query`, best first.
    fn search<'a>(
        &'a self,
        query: &'a str,
        items: &'a [CatalogueItem],
        limit: usize,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>>;
}

impl<C, T: CatalogueSearch<C> + ?Sized> CatalogueSearch<C> for Arc<T> {
    fn search<'a>(
        &'a self,
        query: &'a str,
        items: &'a [CatalogueItem],
        limit: usize,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>> {
        (**self).search(query, items, limit, cx)
    }
}

/// The built-in word matcher (TRD 3.11). Deterministic, with no dependency.
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::{CatalogueSearch, WordMatch};
///
/// fn is_a_search<C>(_: &impl CatalogueSearch<C>) {}
/// is_a_search::<()>(&WordMatch);
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct WordMatch;

impl<C> CatalogueSearch<C> for WordMatch {
    fn search<'a>(
        &'a self,
        query: &'a str,
        items: &'a [CatalogueItem],
        limit: usize,
        _cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>> {
        Box::pin(async move { Ok(word_match(query, items, limit)) })
    }
}

/// Whether `query` is short enough for `find_tools` (X09). The tool answers `InvalidArguments` when not.
pub(crate) fn query_fits(query: &str) -> bool {
    query.len() <= MAX_QUERY_BYTES
}

/// A heuristic, not a stemmer: `databases` and `database` meet only through the prefix rule (half weight).
/// Folds a plural or a participle: `ies` to `y`, then `ing` (over 5 letters), `ed` (over 4), `es` after a
/// sibilant (over 3), or a plain `s` (over 3). `files` and `file` meet at `file`, `boxes` and `box` at `box`.
fn fold(word: &str) -> String {
    let len = word.chars().count();
    if let Some(stem) = word.strip_suffix("ies").filter(|_| len > 3) {
        return format!("{stem}y");
    }
    if len > 5
        && let Some(stem) = word.strip_suffix("ing")
    {
        return stem.to_owned();
    }
    if len > 4
        && let Some(stem) = word.strip_suffix("ed")
    {
        return stem.to_owned();
    }
    if len > 3
        && let Some(stem) = word.strip_suffix("es")
        && ["s", "x", "z", "ch", "sh"]
            .iter()
            .any(|e| stem.ends_with(e))
    {
        return stem.to_owned();
    }
    if len > 3
        && !word.ends_with("ss")
        && let Some(stem) = word.strip_suffix('s')
    {
        return stem.to_owned();
    }
    word.to_owned()
}

/// The words of `text`: lowercased, split on every character that is not alphanumeric, those under two
/// characters and the stop words dropped, then folded.
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 2 && !STOP_WORDS.contains(w))
        .map(fold)
        .collect()
}

/// The weight a query word earns in one field: the full weight for an exact word, half for a prefix either way
/// (the shorter side at least three characters), and nothing otherwise.
fn field_score(query: &str, field: &[String], weight: u32) -> u32 {
    let mut best = 0;
    for word in field {
        if word == query {
            return weight;
        }
        // the cheap test first: most pairs share no prefix
        if best == 0 {
            let (short, long) = if word.len() <= query.len() {
                (word.as_str(), query)
            } else {
                (query, word.as_str())
            };
            if long.starts_with(short) && short.chars().count() >= MIN_PREFIX {
                best = weight / 2;
            }
        }
    }
    best
}

/// The built-in ranking (TRD 3.11): the hits for `query`, best first, at most `limit`.
pub(crate) fn word_match(query: &str, items: &[CatalogueItem], limit: usize) -> Vec<CatalogueHit> {
    let mut seen = HashSet::new();
    let mut wanted: Vec<String> = words(query)
        .into_iter()
        .filter(|w| seen.insert(w.clone()))
        .collect();
    wanted.truncate(MAX_QUERY_WORDS);
    if wanted.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut scored: Vec<(u32, &CatalogueItem, usize)> = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let name = words(&item.name);
        let tags: Vec<String> = item.tags.iter().flat_map(|t| words(t)).collect();
        let tools: Vec<String> = item.tools.iter().flat_map(|t| words(t)).collect();
        let description = words(&item.description);
        let score: u32 = wanted
            .iter()
            .map(|q| {
                field_score(q, &name, WEIGHT_NAME)
                    + field_score(q, &tags, WEIGHT_TAG)
                    + field_score(q, &tools, WEIGHT_TOOL)
                    + field_score(q, &description, WEIGHT_DESCRIPTION)
            })
            .sum();
        if score > 0 {
            scored.push((score, item, index));
        }
    }
    let kind_rank = |item: &CatalogueItem| u8::from(item.kind != CatalogueKind::Toolkit);
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| kind_rank(a.1).cmp(&kind_rank(b.1)))
            .then_with(|| a.1.name.cmp(&b.1.name))
            .then_with(|| a.2.cmp(&b.2))
    });
    scored
        .into_iter()
        .take(limit)
        .map(|(score, _, index)| CatalogueHit::new(index, score))
        .collect()
}

/// What a search run produced: the hits, and why the app's own search was not used, when it was not.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SearchRun {
    /// The valid, distinct hits, at most `limit`.
    pub(crate) hits: Vec<CatalogueHit>,
    /// The failure of the app's search, for `Warning::CatalogueSearchFailed`. `None`: it answered, or there was
    /// none.
    pub(crate) failure: Option<SearchError>,
}

/// Keeps the hits that point into `items`, the first of each index, up to `limit` (X11).
pub(crate) fn narrow(
    hits: Vec<CatalogueHit>,
    items: &[CatalogueItem],
    limit: usize,
) -> Vec<CatalogueHit> {
    let mut seen = HashSet::new();
    hits.into_iter()
        .filter(|hit| hit.index < items.len() && seen.insert(hit.index))
        .take(limit)
        .collect()
}

/// Runs `custom` when there is one, within `timeout`, the turn's cancel token and `catch_unwind`. An error, a
/// timeout, a cancel or a panic gives the built-in matcher's hits and the failure. The query is never echoed in
/// the failure (C11); the app's own reason is sanitized by [`SearchError`].
pub(crate) async fn search_with_fallback<C>(
    custom: Option<&dyn CatalogueSearch<C>>,
    query: &str,
    items: &[CatalogueItem],
    limit: usize,
    cx: &TurnContext<C>,
    timeout: Duration,
) -> SearchRun {
    let Some(custom) = custom else {
        return SearchRun {
            hits: word_match(query, items, limit),
            failure: None,
        };
    };
    // the call itself is inside the async block, so a search that panics before it returns a future is caught too
    let work =
        AssertUnwindSafe(async { custom.search(query, items, limit, cx).await }).catch_unwind();
    let outcome = tokio::select! {
        outcome = tokio::time::timeout(timeout, work) => outcome,
        () = cx.cancel().cancelled() => {
            return fallback(query, items, limit, SearchError::new("the turn was cancelled"));
        }
    };
    match outcome {
        Ok(Ok(Ok(hits))) => SearchRun {
            hits: narrow(hits, items, limit),
            failure: None,
        },
        Ok(Ok(Err(error))) => fallback(query, items, limit, error),
        Ok(Err(_panic)) => fallback(query, items, limit, SearchError::new("the search panicked")),
        Err(_elapsed) => fallback(
            query,
            items,
            limit,
            SearchError::new("the search did not answer in time"),
        ),
    }
}

fn fallback(query: &str, items: &[CatalogueItem], limit: usize, error: SearchError) -> SearchRun {
    SearchRun {
        hits: word_match(query, items, limit),
        failure: Some(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Notices;
    use crate::toolkit::catalogue::Catalogue;

    fn kit(name: &str, description: &str, tags: &[&str], tools: &[&str]) -> CatalogueItem {
        let mut item = CatalogueItem::new(CatalogueKind::Toolkit, name, description);
        item.tags = tags.iter().map(|t| (*t).to_owned()).collect();
        item.tools = tools.iter().map(|t| (*t).to_owned()).collect();
        item
    }

    fn items() -> Vec<CatalogueItem> {
        vec![
            kit(
                "git",
                "Read the repository history.",
                &["history", "commits"],
                &["git_log", "git_show", "git_diff"],
            ),
            kit(
                "fs",
                "List, find, read, search and edit files in the allowed folders.",
                &["files", "edit"],
                &[
                    "list_files",
                    "find_files",
                    "search_text",
                    "read_file",
                    "edit_file",
                ],
            ),
            kit("http", "Fetch web pages.", &["web"], &["http_get"]),
            CatalogueItem::new(
                CatalogueKind::Skill,
                "code-review",
                "Review a diff for bugs.",
            ),
        ]
    }

    fn names(hits: &[CatalogueHit], items: &[CatalogueItem]) -> Vec<String> {
        hits.iter().map(|h| items[h.index].name.clone()).collect()
    }

    mod rows {
        use super::*;

        #[test]
        fn c06_word_match_ranks() {
            let items = items();
            let top = |q: &str| names(&word_match(q, &items, 5), &items).first().cloned();
            assert_eq!(top("edit files").as_deref(), Some("fs"));
            assert_eq!(top("read_file").as_deref(), Some("fs"));
            assert_eq!(top("git history").as_deref(), Some("git"));
            assert_eq!(top("fetching web page").as_deref(), Some("http"));
        }

        #[test]
        fn c06_stop_words_only_match_nothing() {
            let items = items();
            assert!(word_match("please can you use the tools", &items, 5).is_empty());
            assert!(word_match("", &items, 5).is_empty());
            assert!(word_match("edit", &items, 0).is_empty());
        }

        #[test]
        fn c06_plurals_and_ing_fold() {
            assert_eq!(fold("files"), "file");
            assert_eq!(fold("boxes"), "box");
            assert_eq!(fold("histories"), "history");
            assert_eq!(fold("editing"), "edit");
            assert_eq!(fold("edited"), "edit");
            assert_eq!(fold("class"), "class");
            assert_eq!(fold("git"), "git");
            let items = items();
            let a = word_match("commit history", &items, 5);
            let b = word_match("committing histories", &items, 5);
            assert_eq!(names(&a, &items), names(&b, &items));
            assert!(!a.is_empty());
        }

        #[test]
        fn c06_weights_and_prefixes() {
            let items = vec![kit("alpha", "zzz", &["beta"], &["gamma_tool"])];
            let score = |q: &str| word_match(q, &items, 1).first().map_or(0, |h| h.score);
            assert_eq!(score("alpha"), WEIGHT_NAME);
            assert_eq!(score("beta"), WEIGHT_TAG);
            assert_eq!(score("gamma"), WEIGHT_TOOL);
            assert_eq!(score("zzz"), WEIGHT_DESCRIPTION);
            // a prefix of three or more characters earns half
            assert_eq!(score("alp"), WEIGHT_NAME / 2);
            assert_eq!(score("al"), 0);
            // a word counts once per field however often it repeats
            assert_eq!(score("alpha alpha"), WEIGHT_NAME);
        }

        #[test]
        fn c07_order_is_deterministic_under_shuffling() {
            let base: Vec<CatalogueItem> = (0..6)
                .map(|n| kit(&format!("kit{n}"), "Handles files.", &[], &[]))
                .chain([CatalogueItem::new(
                    CatalogueKind::Skill,
                    "aaa",
                    "Handles files.",
                )])
                .collect();
            let ranked = |items: &[CatalogueItem]| names(&word_match("files", items, 10), items);
            let first = ranked(&base);
            assert_eq!(first, ranked(&base));
            let mut shuffled = base.clone();
            shuffled.reverse();
            shuffled.swap(1, 4);
            assert_eq!(first, ranked(&shuffled));
            // equal scores: toolkits before skills, then by name
            assert_eq!(first[0], "kit0");
            assert_eq!(first[6], "aaa");
        }

        #[test]
        fn c11_the_query_is_never_echoed() {
            let items = items();
            let canary = "zzcanaryzz";
            let hits = word_match(&format!("edit {canary}"), &items, 5);
            let catalogue = Catalogue::new(items.clone());
            let text =
                catalogue.render_results(&hits, "load_toolkit", "load_skill", &Notices::default());
            assert!(!text.contains(canary));
            let none = catalogue.render_results(
                &word_match(canary, &items, 5),
                "load_toolkit",
                "load_skill",
                &Notices::default(),
            );
            assert!(!none.contains(canary));
        }

        #[test]
        fn x09_query_length_and_control_characters() {
            let items = items();
            let controls = "\u{1}".repeat(200);
            assert!(query_fits(&controls));
            assert!(word_match(&controls, &items, 5).is_empty());
            assert!(!query_fits(&"x".repeat(201)));
            assert!(query_fits(&"x".repeat(200)));
        }

        struct Scripted(Result<Vec<CatalogueHit>, SearchError>);
        impl CatalogueSearch<()> for Scripted {
            fn search<'a>(
                &'a self,
                _: &'a str,
                _: &'a [CatalogueItem],
                _: usize,
                _: &'a TurnContext<()>,
            ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>> {
                Box::pin(async { self.0.clone() })
            }
        }

        struct Hangs;
        impl CatalogueSearch<()> for Hangs {
            fn search<'a>(
                &'a self,
                _: &'a str,
                _: &'a [CatalogueItem],
                _: usize,
                _: &'a TurnContext<()>,
            ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>> {
                Box::pin(std::future::pending())
            }
        }

        struct Panics;
        impl CatalogueSearch<()> for Panics {
            fn search<'a>(
                &'a self,
                _: &'a str,
                _: &'a [CatalogueItem],
                _: usize,
                _: &'a TurnContext<()>,
            ) -> BoxFuture<'a, Result<Vec<CatalogueHit>, SearchError>> {
                panic!("the search blew up")
            }
        }

        async fn run(custom: &dyn CatalogueSearch<()>) -> SearchRun {
            let cx = crate::testing::turn_context(());
            search_with_fallback(
                Some(custom),
                "edit files",
                &items(),
                5,
                &cx,
                Duration::from_millis(50),
            )
            .await
        }

        #[tokio::test]
        async fn c08_failures_fall_back_to_word_match() {
            let expected = names(&word_match("edit files", &items(), 5), &items());
            let failing: [&dyn CatalogueSearch<()>; 3] = [
                &Scripted(Err(SearchError::new("index offline"))),
                &Hangs,
                &Panics,
            ];
            for custom in failing {
                let got = run(custom).await;
                assert!(got.failure.is_some());
                assert_eq!(names(&got.hits, &items()), expected);
            }
            let reason = run(&Hangs).await.failure.unwrap().to_string();
            assert!(reason.contains("in time") && !reason.contains("edit files"));
            let reason = run(&Panics).await.failure.unwrap().to_string();
            assert!(!reason.contains("blew up"));
        }

        #[tokio::test]
        async fn c08_cancel_falls_back() {
            let cx = crate::testing::turn_context(());
            cx.cancel().cancel();
            let got = search_with_fallback(
                Some(&Hangs as &dyn CatalogueSearch<()>),
                "edit files",
                &items(),
                5,
                &cx,
                Duration::from_secs(30),
            )
            .await;
            assert!(got.failure.is_some() && !got.hits.is_empty());
        }

        #[tokio::test]
        async fn c08_hits_are_narrowed() {
            let hits = vec![
                CatalogueHit::new(1, 9),
                CatalogueHit::new(1, 8),
                CatalogueHit::new(99, 7),
                CatalogueHit::new(2, 6),
                CatalogueHit::new(0, 5),
            ];
            let got = run(&Scripted(Ok(hits))).await;
            assert!(got.failure.is_none());
            let indices: Vec<usize> = got.hits.iter().map(|h| h.index).collect();
            assert_eq!(indices, [1, 2, 0]);
            let none = search_with_fallback::<()>(
                None,
                "git",
                &items(),
                5,
                &crate::testing::turn_context(()),
                Duration::from_secs(1),
            )
            .await;
            assert!(none.failure.is_none() && !none.hits.is_empty());
        }

        #[tokio::test]
        async fn x11_a_search_that_returns_everything_stays_inside_items() {
            let everything: Vec<CatalogueHit> =
                (0..1000).map(|n| CatalogueHit::new(n, 1)).collect();
            let got = run(&Scripted(Ok(everything))).await;
            assert!(got.hits.len() <= 4.min(5));
            assert!(got.hits.iter().all(|h| h.index < items().len()));
        }
    }

    #[test]
    fn perf_wordmatch() {
        let items: Vec<CatalogueItem> = (0..128)
            .map(|n| {
                kit(
                    &format!("toolkit-{n}"),
                    "Does several useful things with files, pages and records.",
                    &["alpha", "beta", "gamma"],
                    &["do_one", "do_two", "do_three", "do_four"],
                )
            })
            .collect();
        let query =
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi";
        // The median of 100 runs, against the 5 ms CI bound (the target is 1 ms in a release build). A round
        // that a loaded machine slowed down is measured again, up to five times; the best median counts.
        let median_of_100 = || {
            let mut times: Vec<Duration> = (0..100)
                .map(|_| {
                    let start = std::time::Instant::now();
                    let hits = word_match(query, &items, 5);
                    let took = start.elapsed();
                    assert!(!hits.is_empty());
                    took
                })
                .collect();
            times.sort();
            times[50]
        };
        let best = (0..5).map(|_| median_of_100()).min().unwrap();
        assert!(
            best < Duration::from_millis(5),
            "best median {best:?} is over the 5 ms CI bound"
        );
    }
}
