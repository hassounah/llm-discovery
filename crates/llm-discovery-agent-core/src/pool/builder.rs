//! `ModelPoolBuilder` (TRD 4.10). Declared in step 2.1; its methods and `build` are step 2.4.

/// Builds a [`ModelPool`](super::ModelPool) of several models.
#[derive(Default)]
pub struct ModelPoolBuilder {
    _private: (),
}

impl ModelPoolBuilder {
    /// An empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for ModelPoolBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelPoolBuilder").finish_non_exhaustive()
    }
}
