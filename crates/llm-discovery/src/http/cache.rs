//! The per-endpoint response cache (TRD 3.6.9).
//!
//! Bodies are parsed at most once and shared. Each entry holds a [`MemPermit`], so the cache's bytes
//! count against the scan's memory budget, and dropping the cache (the end of Identify) releases them.
//! The cache is an optimisation only: evicting an entry can cost a refetch and nothing else.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use serde_json::Value;

use crate::pipeline::limits::{CannotFit, MemPermit, MemoryBudget};

/// A response body that is decoded and parsed lazily, once.
///
/// `serde_json` stops at 128 levels of nesting with an error, so a hostile body cannot overflow the
/// stack; such a body parses to `None`.
#[derive(Debug)]
pub(crate) struct CachedBody {
    text: Option<Arc<str>>,
    json: OnceLock<Option<Arc<Value>>>,
    parses: AtomicUsize,
}

impl CachedBody {
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            text: String::from_utf8(bytes).ok().map(Arc::from),
            json: OnceLock::new(),
            parses: AtomicUsize::new(0),
        }
    }

    /// The body as text, when it is valid UTF-8.
    pub(crate) fn text(&self) -> Option<&Arc<str>> {
        self.text.as_ref()
    }

    /// The body as JSON. Parsed on first use; every caller shares the same `Arc<Value>`.
    pub(crate) fn json(&self) -> Option<Arc<Value>> {
        self.json
            .get_or_init(|| {
                self.parses.fetch_add(1, Ordering::Relaxed);
                self.text
                    .as_deref()
                    .and_then(|t| serde_json::from_str::<Value>(t).ok())
                    .map(Arc::new)
            })
            .clone()
    }

    /// How many times the body has been parsed (0 or 1).
    pub(crate) fn parse_count(&self) -> usize {
        self.parses.load(Ordering::Relaxed)
    }
}

#[derive(Debug)]
struct Entry {
    key: String,
    body: Arc<CachedBody>,
    permit: MemPermit,
}

/// An LRU cache of parsed responses, limited to `limit_bytes` of charged memory.
#[derive(Debug)]
pub(crate) struct ResponseCache {
    budget: MemoryBudget,
    limit_bytes: usize,
    charged: usize,
    /// Front is the least recently used.
    entries: VecDeque<Entry>,
}

impl ResponseCache {
    pub(crate) fn new(budget: MemoryBudget, limit_bytes: usize) -> Self {
        Self {
            budget,
            limit_bytes,
            charged: 0,
            entries: VecDeque::new(),
        }
    }

    /// Bytes currently charged by cached entries.
    pub(crate) fn charged_bytes(&self) -> usize {
        self.charged
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Looks up `key`, marking it most recently used.
    pub(crate) fn get(&mut self, key: &str) -> Option<Arc<CachedBody>> {
        let pos = self.entries.iter().position(|e| e.key == key)?;
        let entry = self.entries.remove(pos)?;
        let body = Arc::clone(&entry.body);
        self.entries.push_back(entry);
        Some(body)
    }

    /// Caches `body` under `key`, taking over `permit` (the bytes already charged for it).
    ///
    /// Older entries are evicted, least recently used first, until the new one fits. An entry
    /// bigger than the whole limit is not cached; its permit is released. Returns whether it was kept.
    pub(crate) fn insert(&mut self, key: String, body: Arc<CachedBody>, permit: MemPermit) -> bool {
        self.remove(&key);
        let bytes = permit.bytes();
        if bytes > self.limit_bytes {
            return false;
        }
        while self.charged.saturating_add(bytes) > self.limit_bytes {
            if !self.evict_oldest() {
                break;
            }
        }
        self.charged = self.charged.saturating_add(bytes);
        self.entries.push_back(Entry { key, body, permit });
        true
    }

    fn remove(&mut self, key: &str) {
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            if let Some(e) = self.entries.remove(pos) {
                self.charged = self.charged.saturating_sub(e.permit.bytes());
            }
        }
    }

    fn evict_oldest(&mut self) -> bool {
        match self.entries.pop_front() {
            Some(e) => {
                self.charged = self.charged.saturating_sub(e.permit.bytes());
                true
            }
            None => false,
        }
    }

    /// Drops every entry, releasing their memory permits.
    pub(crate) fn evict_all(&mut self) {
        self.entries.clear();
        self.charged = 0;
    }

    /// Acquires `bytes` of memory without hold-and-wait (rule P5): try without waiting; if that
    /// fails, evict this cache (it holds byte permits, and the cache is only an optimisation) and
    /// then wait holding none.
    ///
    /// # Errors
    ///
    /// [`CannotFit`] when `bytes` exceeds the whole budget.
    pub(crate) async fn acquire(&mut self, bytes: usize) -> Result<MemPermit, CannotFit> {
        if !self.budget.fits(bytes) {
            return Err(CannotFit);
        }
        if let Some(p) = self.budget.try_charge(bytes) {
            return Ok(p);
        }
        self.evict_all();
        self.budget.charge(bytes).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::limits::BYTES_PER_UNIT;

    const KIB: usize = BYTES_PER_UNIT;

    fn body(text: &str) -> Arc<CachedBody> {
        Arc::new(CachedBody::from_bytes(text.as_bytes().to_vec()))
    }

    #[test]
    fn json_is_parsed_once_and_shared() {
        let b = body(r#"{"data":[{"id":"m"}]}"#);
        assert_eq!(b.parse_count(), 0);
        let first = b.json().unwrap();
        let second = b.json().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(b.parse_count(), 1);
        assert_eq!(first.pointer("/data/0/id"), Some(&Value::from("m")));
        assert_eq!(&**b.text().unwrap(), r#"{"data":[{"id":"m"}]}"#);
    }

    #[test]
    fn a_failed_parse_is_also_counted_once() {
        let b = body("not json");
        assert!(b.json().is_none());
        assert!(b.json().is_none());
        assert_eq!(b.parse_count(), 1);
        let bin = CachedBody::from_bytes(vec![0xff, 0xfe]);
        assert!(bin.text().is_none());
        assert!(bin.json().is_none());
    }

    #[test]
    fn nesting_beyond_128_levels_is_a_parse_error_not_a_stack_overflow() {
        let deep = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        assert!(body(&deep(100)).json().is_some());
        assert!(body(&deep(129)).json().is_none());
        // Far deeper than any stack could take if recursion were unbounded.
        assert!(body(&deep(200_000)).json().is_none());
        let objects = format!("{}1{}", r#"{"a":"#.repeat(500), "}".repeat(500));
        assert!(body(&objects).json().is_none());
    }

    fn cache(total_kib: usize, limit_kib: usize) -> (MemoryBudget, ResponseCache) {
        let budget = MemoryBudget::new(total_kib * KIB);
        let cache = ResponseCache::new(budget.clone(), limit_kib * KIB);
        (budget, cache)
    }

    fn put(c: &mut ResponseCache, b: &MemoryBudget, key: &str, kib: usize) -> bool {
        let permit = b.try_charge(kib * KIB).unwrap();
        c.insert(key.to_owned(), body("{}"), permit)
    }

    #[test]
    fn lru_eviction_keeps_charges_within_the_limit() {
        let (budget, mut c) = cache(100, 10);
        assert!(put(&mut c, &budget, "a", 4));
        assert!(put(&mut c, &budget, "b", 4));
        assert_eq!(c.charged_bytes(), 8 * KIB);
        assert!(c.get("a").is_some()); // a is now the most recently used
        assert!(put(&mut c, &budget, "c", 4)); // evicts b, the least recently used
        assert!(c.get("b").is_none());
        assert!(c.get("a").is_some());
        assert!(c.get("c").is_some());
        assert_eq!(c.charged_bytes(), 8 * KIB);
        assert_eq!(
            budget.available_bytes(),
            92 * KIB,
            "evicted bytes are released"
        );
    }

    #[test]
    fn the_limit_is_never_exceeded_over_many_inserts() {
        let (budget, mut c) = cache(1000, 10);
        for i in 0..200 {
            put(&mut c, &budget, &format!("k{}", i % 17), 1 + i % 4);
            assert!(c.charged_bytes() <= 10 * KIB);
            assert_eq!(budget.available_bytes(), 1000 * KIB - c.charged_bytes());
        }
    }

    #[test]
    fn an_entry_over_the_limit_is_not_cached_and_releases_its_permit() {
        let (budget, mut c) = cache(100, 10);
        assert!(!put(&mut c, &budget, "big", 11));
        assert_eq!(c.len(), 0);
        assert_eq!(budget.available_bytes(), 100 * KIB);
    }

    #[test]
    fn replacing_a_key_releases_the_old_charge() {
        let (budget, mut c) = cache(100, 10);
        assert!(put(&mut c, &budget, "a", 6));
        assert!(put(&mut c, &budget, "a", 3));
        assert_eq!(c.len(), 1);
        assert_eq!(c.charged_bytes(), 3 * KIB);
        assert_eq!(budget.available_bytes(), 97 * KIB);
    }

    #[test]
    fn dropping_the_cache_releases_every_permit() {
        let (budget, mut c) = cache(100, 50);
        put(&mut c, &budget, "a", 10);
        put(&mut c, &budget, "b", 10);
        assert_eq!(budget.available_bytes(), 80 * KIB);
        drop(c);
        assert_eq!(budget.available_bytes(), 100 * KIB);
    }

    #[tokio::test]
    async fn acquire_takes_free_memory_without_evicting() {
        let (budget, mut c) = cache(10, 10);
        put(&mut c, &budget, "a", 4);
        let p = c.acquire(5 * KIB).await.unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(p.bytes(), 5 * KIB);
    }

    #[tokio::test]
    async fn acquire_evicts_its_own_entries_instead_of_deadlocking() {
        // 10 KiB budget, 6 KiB cached: asking for 8 KiB would wait forever if it kept its entries.
        let (budget, mut c) = cache(10, 10);
        put(&mut c, &budget, "a", 6);
        let p = c.acquire(8 * KIB).await.unwrap();
        assert_eq!(c.len(), 0);
        assert_eq!(p.bytes(), 8 * KIB);
    }

    #[tokio::test]
    async fn acquire_never_waits_while_holding_cached_bytes() {
        let (budget, mut c) = cache(10, 10);
        let other = budget.try_charge(8 * KIB).unwrap();
        // 2 KiB left; the cache takes it.
        put(&mut c, &budget, "a", 2);
        assert_eq!(budget.available_bytes(), 0);
        let waiter = tokio::spawn(async move {
            let got = c.acquire(6 * KIB).await.map(|p| p.bytes());
            // The cache was emptied before the wait began.
            (got, c.len(), c.charged_bytes())
        });
        tokio::task::yield_now().await;
        tokio::task::yield_now().await;
        assert!(
            !waiter.is_finished(),
            "must be waiting for the other holder"
        );
        drop(other);
        assert_eq!(waiter.await.unwrap(), (Ok(6 * KIB), 0, 0));
    }

    #[tokio::test]
    async fn acquire_refuses_what_can_never_fit() {
        let (_budget, mut c) = cache(10, 10);
        assert_eq!(c.acquire(11 * KIB).await.unwrap_err(), CannotFit);
    }
}
