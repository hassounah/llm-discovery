//! Time, injectable so "last seen N days ago" is testable (UX M-1).

use std::time::{SystemTime, UNIX_EPOCH};

/// A source of the current time as seconds since the Unix epoch.
// The clock sources are wired to `App::now_unix` with the hint cache in plan step 4.4.
#[allow(dead_code)]
pub trait Clock {
    /// Now, in seconds since the Unix epoch.
    fn now_unix(&self) -> u64;
}

/// The real clock.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }
}

/// A clock that always says the same thing.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct FixedClock(pub u64);

impl Clock for FixedClock {
    fn now_unix(&self) -> u64 {
        self.0
    }
}

const MINUTE: u64 = 60;
const HOUR: u64 = 60 * MINUTE;
const DAY: u64 = 24 * HOUR;

/// How long ago `then` was, rounded down: under one hour "N minutes ago", under 48 hours
/// "N hours ago", otherwise "N days ago". A time in the future counts as "0 minutes ago".
#[must_use]
pub fn ago(now: u64, then: u64) -> String {
    let secs = now.saturating_sub(then);
    let (n, unit) = if secs < HOUR {
        (secs / MINUTE, "minute")
    } else if secs < 48 * HOUR {
        (secs / HOUR, "hour")
    } else {
        (secs / DAY, "day")
    };
    let plural = if n == 1 { "" } else { "s" };
    format!("{n} {unit}{plural} ago")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_boundaries() {
        let cases = [
            (0, "0 minutes ago"),
            (59, "0 minutes ago"),
            (60, "1 minute ago"),
            (119, "1 minute ago"),
            (59 * 60 + 59, "59 minutes ago"),
            (3600, "1 hour ago"),
            (3600 * 47 + 3599, "47 hours ago"),
            (3600 * 48 - 1, "47 hours ago"),
            (3600 * 48, "2 days ago"),
            (86_400 * 3 + 5, "3 days ago"),
            (86_400 * 30, "30 days ago"),
        ];
        for (secs, want) in cases {
            assert_eq!(ago(1_000_000_000 + secs, 1_000_000_000), want, "{secs} s");
        }
    }

    #[test]
    fn the_future_is_zero_minutes() {
        assert_eq!(ago(100, 200), "0 minutes ago");
    }

    #[test]
    fn clocks_report_their_time() {
        assert_eq!(FixedClock(42).now_unix(), 42);
        assert!(SystemClock.now_unix() > 1_700_000_000);
    }
}
