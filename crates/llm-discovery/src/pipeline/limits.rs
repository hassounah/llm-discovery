//! File-descriptor budget, permit pools and the memory semaphore (TRD 3.6.3, 3.6.9).
//!
//! The memory semaphore counts bytes in units of [`BYTES_PER_UNIT`], so that a 4 GiB budget fits the
//! `u32` permit counts tokio takes. Charges round up.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// File descriptors kept back for DNS, ICMP, idle pooled connections and the process itself.
pub(crate) const FD_RESERVE: u64 = 64;
/// The smallest a pool is allowed to be, whatever the budget says.
pub(crate) const POOL_FLOOR: usize = 16;
/// The soft limit asked for with `raise_fd_limit(true)` (clamped to the hard limit). Windows has
/// no such limit.
#[cfg(unix)]
pub(crate) const RAISED_NOFILE_CAP: u64 = 8192;
/// Bytes per memory-semaphore permit.
pub(crate) const BYTES_PER_UNIT: usize = 1024;
/// Charged per structural token to approximate the size of the parsed `Value`.
pub(crate) const TOKEN_CHARGE: usize = 48;

/// `soft - open_now - 64`, never below zero.
pub(crate) fn fd_budget(soft: u64, open_now: u64) -> u64 {
    soft.saturating_sub(open_now).saturating_sub(FD_RESERVE)
}

/// The sizes of the two pools for one scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoolSizes {
    pub(crate) connect: usize,
    pub(crate) http: usize,
    /// A pool was made smaller than configured, so `FdLimitClamped` applies.
    pub(crate) clamped: bool,
}

fn to_usize(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// Splits `budget` 3/4 to connects and 1/4 to HTTP, with a floor of 16 on each cap.
///
/// A configured value below the floor is kept as configured; the floor only protects against a tiny
/// budget.
pub(crate) fn pool_sizes(budget: u64, connect_conc: usize, identify_conc: usize) -> PoolSizes {
    let http_cap = to_usize(budget / 4).max(POOL_FLOOR);
    let connect_cap = to_usize(budget - budget / 4).max(POOL_FLOOR);
    let connect = connect_conc.min(connect_cap);
    let http = identify_conc.min(http_cap);
    PoolSizes {
        connect,
        http,
        clamped: connect < connect_conc || http < identify_conc,
    }
}

/// Pool sizes from the limits as measured. `soft` is `None` where there is no fd limit to read
/// (Windows): the configured values are used as they are. An unreadable `open_now` is taken as
/// `soft / 2`.
pub(crate) fn plan(
    soft: Option<u64>,
    open_now: Option<u64>,
    connect_conc: usize,
    identify_conc: usize,
) -> PoolSizes {
    let Some(soft) = soft else {
        return PoolSizes {
            connect: connect_conc,
            http: identify_conc,
            clamped: false,
        };
    };
    let open = open_now.unwrap_or(soft / 2);
    pool_sizes(fd_budget(soft, open), connect_conc, identify_conc)
}

/// Counts the entries of the first readable directory in `dirs`. The directory handle used to
/// read it is itself listed, so one is subtracted.
pub(crate) fn open_fd_count_in(dirs: &[&Path]) -> Option<u64> {
    dirs.iter().find_map(|dir| {
        let n = std::fs::read_dir(dir).ok()?.count();
        Some(u64::try_from(n).unwrap_or(u64::MAX).saturating_sub(1))
    })
}

/// The number of open descriptors: `/proc/self/fd` (Linux), else `/dev/fd` (macOS). `None` where
/// neither is readable.
pub(crate) fn open_fd_count() -> Option<u64> {
    open_fd_count_in(&[Path::new("/proc/self/fd"), Path::new("/dev/fd")])
}

/// The soft `NOFILE` limit, or `None` where it cannot be read or does not exist.
#[cfg(unix)]
pub(crate) fn soft_fd_limit() -> Option<u64> {
    rlimit::Resource::NOFILE.get().ok().map(|(soft, _)| soft)
}

/// The soft `NOFILE` limit, or `None` where it cannot be read or does not exist.
#[cfg(not(unix))]
pub(crate) fn soft_fd_limit() -> Option<u64> {
    None
}

/// Raises the soft limit to `min(hard, 8192)`. Returns the new soft limit.
#[cfg(unix)]
pub(crate) fn raise_fd_limit() -> Option<u64> {
    rlimit::increase_nofile_limit(RAISED_NOFILE_CAP).ok()
}

/// Raises the soft limit to `min(hard, 8192)`. Returns the new soft limit.
#[cfg(not(unix))]
pub(crate) fn raise_fd_limit() -> Option<u64> {
    None
}

/// Shrinks a pool by 10% after `EMFILE`, never below the floor, by forgetting available permits.
/// Returns how many were forgotten. `size` tracks the pool's nominal size.
pub(crate) fn shrink_pool(pool: &Semaphore, size: &AtomicUsize) -> usize {
    let current = size.load(Ordering::Acquire);
    let want = (current / 10)
        .max(1)
        .min(current.saturating_sub(POOL_FLOOR));
    if want == 0 {
        return 0;
    }
    let forgotten = pool.forget_permits(want);
    size.fetch_sub(forgotten, Ordering::AcqRel);
    forgotten
}

/// Bytes held against the memory budget. Dropping releases them.
#[derive(Debug)]
pub(crate) struct MemPermit {
    _permit: OwnedSemaphorePermit,
    bytes: usize,
}

impl MemPermit {
    /// The bytes this permit was charged for, as requested (before rounding to units).
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

/// The per-scan, byte-weighted memory semaphore for in-flight response data.
#[derive(Debug, Clone)]
pub(crate) struct MemoryBudget {
    sem: Arc<Semaphore>,
    total_units: usize,
    /// The fewest units that were ever free: the high-water mark of the charge.
    low_water: Arc<AtomicUsize>,
}

fn units(bytes: usize) -> usize {
    bytes.div_ceil(BYTES_PER_UNIT).max(1)
}

impl MemoryBudget {
    pub(crate) fn new(total_bytes: usize) -> Self {
        let total_units = units(total_bytes);
        Self {
            sem: Arc::new(Semaphore::new(total_units)),
            total_units,
            low_water: Arc::new(AtomicUsize::new(total_units)),
        }
    }

    /// The most bytes that were charged at any one moment since the budget was made.
    #[cfg(test)]
    pub(crate) fn peak_charged_bytes(&self) -> usize {
        self.total_units
            .saturating_sub(self.low_water.load(Ordering::Acquire))
            .saturating_mul(BYTES_PER_UNIT)
    }

    fn note_charge(&self) {
        self.low_water
            .fetch_min(self.sem.available_permits(), Ordering::AcqRel);
    }

    /// The budget in bytes (rounded up to units).
    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_units.saturating_mul(BYTES_PER_UNIT)
    }

    /// The bytes not currently charged.
    #[cfg(test)]
    pub(crate) fn available_bytes(&self) -> usize {
        self.sem.available_permits().saturating_mul(BYTES_PER_UNIT)
    }

    /// Whether `bytes` could ever be granted, that is, whether it fits an empty budget.
    pub(crate) fn fits(&self, bytes: usize) -> bool {
        let u = units(bytes);
        u <= self.total_units && u32::try_from(u).is_ok()
    }

    /// Charges `bytes` if that is possible without waiting.
    pub(crate) fn try_charge(&self, bytes: usize) -> Option<MemPermit> {
        let n = u32::try_from(units(bytes)).ok()?;
        let permit = Arc::clone(&self.sem).try_acquire_many_owned(n).ok()?;
        self.note_charge();
        Some(MemPermit {
            _permit: permit,
            bytes,
        })
    }

    /// Raises `permit` to cover `new_total` bytes if that is possible without waiting. Only the
    /// units beyond those it already holds are taken, so growing in small steps costs no more than
    /// one charge of the total. On failure the permit is unchanged.
    pub(crate) fn try_grow(&self, permit: &mut MemPermit, new_total: usize) -> bool {
        let have = units(permit.bytes);
        let need = units(new_total);
        if need > have {
            let Ok(extra) = u32::try_from(need - have) else {
                return false;
            };
            let Ok(more) = Arc::clone(&self.sem).try_acquire_many_owned(extra) else {
                return false;
            };
            self.note_charge();
            permit._permit.merge(more);
        }
        permit.bytes = new_total.max(permit.bytes);
        true
    }
}

/// The charge for parsing `body`: its length plus 48 bytes per structural token (`{ [ , :`), an
/// O(n) pre-scan that approximates the inflated size of the `serde_json::Value`.
pub(crate) fn parse_charge(body: &[u8]) -> usize {
    let tokens = body
        .iter()
        .filter(|b| matches!(**b, b'{' | b'[' | b',' | b':'))
        .count();
    body.len()
        .saturating_add(tokens.saturating_mul(TOKEN_CHARGE))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_is_soft_minus_open_minus_reserve() {
        assert_eq!(fd_budget(1024, 100), 860);
        assert_eq!(fd_budget(100, 90), 0);
        assert_eq!(fd_budget(10, 100), 0);
    }

    #[test]
    fn pools_split_three_quarters_to_connects_and_a_quarter_to_http() {
        let p = pool_sizes(800, 10_000, 10_000);
        assert_eq!((p.connect, p.http, p.clamped), (600, 200, true));
        let roomy = pool_sizes(100_000, 500, 64);
        assert_eq!((roomy.connect, roomy.http, roomy.clamped), (500, 64, false));
    }

    #[test]
    fn a_tiny_limit_gives_the_floor_not_zero() {
        // soft 100, 90 open: budget 0.
        let p = plan(Some(100), Some(90), 500, 64);
        assert_eq!((p.connect, p.http), (POOL_FLOOR, POOL_FLOOR));
        assert!(p.clamped);
        // A configured value under the floor is kept.
        let p = plan(Some(100), Some(90), 4, 4);
        assert_eq!((p.connect, p.http, p.clamped), (4, 4, false));
    }

    #[test]
    fn an_unreadable_proc_assumes_half_the_soft_limit_is_in_use() {
        // soft 1024, open assumed 512: budget 448, connects 336, http 112.
        let p = plan(Some(1024), None, 10_000, 10_000);
        assert_eq!((p.connect, p.http), (336, 112));
    }

    #[test]
    fn without_a_limit_the_configured_values_stand() {
        let p = plan(None, None, 500, 64);
        assert_eq!((p.connect, p.http, p.clamped), (500, 64, false));
    }

    #[test]
    fn an_unlimited_soft_limit_does_not_overflow() {
        let p = plan(Some(u64::MAX), Some(0), 500, 64);
        assert_eq!((p.connect, p.http, p.clamped), (500, 64, false));
    }

    #[test]
    fn counting_open_fds_reads_the_first_readable_directory() {
        let dir = std::env::temp_dir().join(format!("llmd-fds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..5 {
            std::fs::write(dir.join(format!("f{i}")), b"").unwrap();
        }
        let missing = Path::new("/definitely/not/here");
        // 5 entries, minus the one for the directory handle itself.
        assert_eq!(open_fd_count_in(&[missing, &dir]), Some(4));
        assert_eq!(open_fd_count_in(&[missing]), None);
        assert_eq!(open_fd_count_in(&[]), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_real_count_and_limit_are_plausible_on_linux() {
        let open = open_fd_count().unwrap();
        assert!(open >= 3, "{open}");
        assert!(soft_fd_limit().unwrap() > open);
    }

    #[cfg(unix)]
    #[test]
    fn raising_never_lowers_the_limit() {
        let before = soft_fd_limit().unwrap();
        let after = raise_fd_limit().unwrap();
        assert!(after >= before.min(RAISED_NOFILE_CAP));
        assert!(soft_fd_limit().unwrap() >= before.min(RAISED_NOFILE_CAP));
    }

    #[test]
    fn shrinking_forgets_ten_percent_and_stops_at_the_floor() {
        let sem = Semaphore::new(100);
        let size = AtomicUsize::new(100);
        assert_eq!(shrink_pool(&sem, &size), 10);
        assert_eq!(size.load(Ordering::SeqCst), 90);
        assert_eq!(sem.available_permits(), 90);
        // Close to the floor, the step is clamped.
        let sem = Semaphore::new(18);
        let size = AtomicUsize::new(18);
        assert_eq!(shrink_pool(&sem, &size), 1);
        assert_eq!(shrink_pool(&sem, &size), 1);
        assert_eq!(shrink_pool(&sem, &size), 0);
        assert_eq!(size.load(Ordering::SeqCst), POOL_FLOOR);
        assert_eq!(sem.available_permits(), POOL_FLOOR);
    }

    #[test]
    fn shrinking_only_forgets_permits_that_are_free() {
        let sem = Arc::new(Semaphore::new(100));
        let size = AtomicUsize::new(100);
        let held = sem.try_acquire_many(95).unwrap();
        assert_eq!(shrink_pool(&sem, &size), 5);
        assert_eq!(size.load(Ordering::SeqCst), 95);
        drop(held);
    }

    #[test]
    fn parse_charge_is_length_plus_48_per_structural_token() {
        assert_eq!(parse_charge(b""), 0);
        assert_eq!(parse_charge(b"abc"), 3);
        // `{`, `:`, `,`, `:` and `[`, `]` is not counted.
        let body = br#"{"a":[1],"b":2}"#;
        let tokens = 5; // { : [ , :
        assert_eq!(parse_charge(body), body.len() + tokens * 48);
    }

    #[tokio::test]
    async fn a_four_mib_array_of_zeros_cannot_fit_the_default_budget() {
        let mut body = vec![b'['];
        while body.len() < 4 * 1024 * 1024 - 1 {
            body.extend_from_slice(b"0,");
        }
        body.push(b']');
        let budget = MemoryBudget::new(64 * 1024 * 1024);
        let charge = parse_charge(&body);
        assert!(charge > budget.total_bytes(), "{charge}");
        assert!(!budget.fits(charge));
        assert!(budget.try_charge(charge).is_none());
    }

    #[test]
    fn charges_round_up_and_release_on_drop() {
        let b = MemoryBudget::new(10 * BYTES_PER_UNIT);
        assert_eq!(b.total_bytes(), 10 * BYTES_PER_UNIT);
        let p = b.try_charge(1).unwrap();
        assert_eq!(p.bytes(), 1);
        assert_eq!(b.available_bytes(), 9 * BYTES_PER_UNIT);
        let q = b.try_charge(BYTES_PER_UNIT + 1).unwrap();
        assert_eq!(b.available_bytes(), 7 * BYTES_PER_UNIT);
        drop((p, q));
        assert_eq!(b.available_bytes(), 10 * BYTES_PER_UNIT);
        assert!(b.try_charge(11 * BYTES_PER_UNIT).is_none());
        assert!(b.fits(10 * BYTES_PER_UNIT));
        assert!(!b.fits(10 * BYTES_PER_UNIT + 1));
    }

    #[test]
    fn a_full_budget_refuses_without_waiting_and_growth_reuses_the_last_unit() {
        let b = MemoryBudget::new(4 * BYTES_PER_UNIT);
        let mut held = b.try_charge(10).unwrap();
        assert!(b.try_grow(&mut held, 20), "still inside the first unit");
        assert_eq!(b.available_bytes(), 3 * BYTES_PER_UNIT);
        assert!(b.try_grow(&mut held, 3 * BYTES_PER_UNIT));
        assert_eq!(held.bytes(), 3 * BYTES_PER_UNIT);
        assert_eq!(b.available_bytes(), BYTES_PER_UNIT);
        assert!(
            !b.try_grow(&mut held, 5 * BYTES_PER_UNIT),
            "refused, not queued"
        );
        assert_eq!(held.bytes(), 3 * BYTES_PER_UNIT, "unchanged on failure");
        drop(held);
        assert_eq!(b.available_bytes(), 4 * BYTES_PER_UNIT);
    }
}
