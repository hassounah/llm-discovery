//! The retry schedule (D27): exponential backoff with jitter, and the server's `Retry-After` capped.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::time::Duration;

use llm_discovery_client::ClientError;

use crate::config::RetryPolicy;

/// A random fraction in `[0, 1)` from the standard library's per-process hash keys.
fn unit_random(salt: u32) -> f64 {
    let bits = RandomState::new().hash_one(salt) >> 11;
    #[allow(clippy::cast_precision_loss)] // 53 bits fit an f64 exactly
    let fraction = bits as f64 / (1_u64 << 53) as f64;
    fraction
}

/// The wait before the attempt that follows failed attempt number `failed` (1-based) with `error`.
///
/// The server's `Retry-After` wins when the policy honours it, capped at `retry_after_cap`; otherwise the delay
/// is `base_delay * 2^(failed - 1)`, capped at `max_delay`, with the jitter applied.
pub(crate) fn backoff(policy: &RetryPolicy, failed: u32, error: Option<&ClientError>) -> Duration {
    backoff_with(policy, failed, error, unit_random(failed))
}

/// [`backoff`] with the random fraction given, for tests.
pub(crate) fn backoff_with(
    policy: &RetryPolicy,
    failed: u32,
    error: Option<&ClientError>,
    fraction: f64,
) -> Duration {
    if policy.honour_retry_after
        && let Some(after) = error.and_then(ClientError::retry_after)
    {
        return after.min(policy.retry_after_cap);
    }
    let doubling = 2_u32.saturating_pow(failed.saturating_sub(1));
    let exponential = policy
        .base_delay
        .saturating_mul(doubling)
        .min(policy.max_delay);
    // NaN would make `mul_f64` panic, so a non-finite jitter or fraction counts as none
    let jitter = if policy.jitter.is_finite() {
        f64::from(policy.jitter.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let fraction = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let factor = 1.0 + jitter * (2.0 * fraction - 1.0);
    exponential.mul_f64(factor).min(policy.max_delay)
}

/// Whether `error` is worth another attempt.
pub(crate) fn is_retryable(error: &ClientError) -> bool {
    error.is_transient()
}

#[cfg(test)]
mod tests {
    use llm_discovery_client::mock::{MockChatModel, MockFailure};
    use llm_discovery_client::{ChatModel, ChatRequest};

    use super::*;

    async fn rate_limited(secs: u64) -> ClientError {
        let model = MockChatModel::new("m").fail(MockFailure::RateLimited {
            retry_after_secs: secs,
        });
        model.chat(ChatRequest::default()).await.unwrap_err()
    }

    #[test]
    fn the_schedule_doubles_and_is_capped() {
        let policy = RetryPolicy::default().with_jitter(0.0);
        let secs = |failed| backoff_with(&policy, failed, None, 0.5).as_secs_f64();
        assert!((secs(1) - 1.0).abs() < 1e-9);
        assert!((secs(2) - 2.0).abs() < 1e-9);
        assert!((secs(3) - 4.0).abs() < 1e-9);
        assert!((secs(10) - 10.0).abs() < 1e-9, "capped at max_delay");
        assert!((secs(100) - 10.0).abs() < 1e-9, "a huge exponent saturates");
    }

    #[test]
    fn a_nan_jitter_or_fraction_does_not_panic() {
        let nan = RetryPolicy::default().with_jitter(f32::NAN);
        let plain = backoff_with(&nan, 2, None, 0.3);
        assert!((plain.as_secs_f64() - 2.0).abs() < 1e-9);
        let policy = RetryPolicy::default();
        let any = backoff_with(&policy, 2, None, f64::NAN);
        assert!((any.as_secs_f64() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn jitter_stays_within_twenty_percent() {
        let policy = RetryPolicy::default();
        let low = backoff_with(&policy, 2, None, 0.0).as_secs_f64();
        let high = backoff_with(&policy, 2, None, 1.0).as_secs_f64();
        assert!(
            (low - 1.6).abs() < 1e-6 && (high - 2.4).abs() < 1e-6,
            "{low} {high}"
        );
        for failed in 1..6 {
            let real = backoff(&policy, failed, None);
            assert!(real <= policy.max_delay);
        }
    }

    #[tokio::test]
    async fn retry_after_wins_and_is_capped() {
        let policy = RetryPolicy::default();
        assert_eq!(
            backoff_with(&policy, 1, Some(&rate_limited(3).await), 0.5),
            Duration::from_secs(3)
        );
        assert_eq!(
            backoff_with(&policy, 1, Some(&rate_limited(u64::MAX).await), 0.5),
            policy.retry_after_cap
        );
        let ignoring = policy
            .clone()
            .with_honour_retry_after(false)
            .with_jitter(0.0);
        assert_eq!(
            backoff_with(&ignoring, 1, Some(&rate_limited(3).await), 0.5),
            Duration::from_secs(1)
        );
    }

    #[tokio::test]
    async fn only_transient_errors_are_retryable() {
        assert!(is_retryable(&rate_limited(1).await));
        let model = MockChatModel::new("m").fail(MockFailure::Unauthorized);
        let auth = model.chat(ChatRequest::default()).await.unwrap_err();
        assert!(!is_retryable(&auth));
    }
}
