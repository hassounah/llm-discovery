//! The grant calls of a `Session` (TRD 3.18.5, D272). A grant lives in memory for the life of the `Session`
//! object and nowhere else (OD-18): it is never written to a record, and a `Session` opened again starts with
//! none until the app seeds them with `Agent::seed_session_grants`.

use super::Session;
use crate::policy::Grant;
use crate::policy::grant::cell_snapshot;

impl Session {
    /// The live grants of this object, oldest first (a snapshot): the Session-scope grants, and under
    /// `StandingGrants::PerSession` the user's Always grants for this session. Clones of a `Session` share one
    /// set. Empty for a session that holds none.
    #[must_use]
    pub fn grants(&self) -> Vec<Grant> {
        cell_snapshot(self.grants_cell()).to_vec()
    }
}
