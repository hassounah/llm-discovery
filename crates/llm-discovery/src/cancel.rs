//! Cooperative cancellation.

use tokio_util::sync::CancellationToken;

/// A cloneable cancellation handle.
///
/// Cancelling a token cancels every [`child`](CancelToken::child) of it, never its parent.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(CancellationToken);

impl CancelToken {
    /// Creates a fresh, uncancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancels this token and all of its children.
    pub fn cancel(&self) {
        self.0.cancel();
    }

    /// Whether the token has been cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }

    /// Creates a child token. Cancelling the parent cancels the child; the reverse does not hold.
    #[must_use]
    pub fn child(&self) -> Self {
        Self(self.0.child_token())
    }

    /// Completes when the token is cancelled, or at once if it already is.
    ///
    /// The returned future is `Send` (a documented promise, not an accident of the implementation), and
    /// cancel-safe: dropping it loses nothing.
    ///
    /// ```
    /// # async fn demo() {
    /// use llm_discovery::CancelToken;
    ///
    /// fn assert_send<T: Send>(_: &T) {}
    ///
    /// let token = CancelToken::new();
    /// let fut = token.cancelled();
    /// assert_send(&fut);
    /// drop(fut);
    ///
    /// let remote = token.clone();
    /// tokio::spawn(async move { remote.cancel() });
    /// tokio::select! {
    ///     () = token.cancelled() => {}
    ///     () = tokio::time::sleep(std::time::Duration::from_secs(30)) => panic!("not cancelled"),
    /// }
    /// # }
    /// # tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap().block_on(demo());
    /// ```
    pub fn cancelled(&self) -> impl std::future::Future<Output = ()> + Send + '_ {
        self.0.cancelled()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_cancels_child_but_not_reverse() {
        let parent = CancelToken::new();
        let child = parent.child();
        child.cancel();
        assert!(child.is_cancelled());
        assert!(!parent.is_cancelled());

        let child2 = parent.child();
        parent.cancel();
        assert!(child2.is_cancelled());
    }

    #[tokio::test]
    async fn cancelled_future_completes_after_cancel() {
        let token = CancelToken::new();
        let clone = token.clone();
        clone.cancel();
        token.cancelled().await;
        assert!(token.is_cancelled());
    }
}
