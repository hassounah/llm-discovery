//! The grant calls of a `Session` (TRD 3.18.5, D272). A grant lives in memory for the life of the `Session`
//! object and nowhere else (OD-18); AP1 writes the set and these bodies.

use super::Session;
use crate::policy::Grant;

impl Session {
    /// The live Session-scope grants of this object (a snapshot). Empty for a session that holds none.
    #[must_use]
    pub fn grants(&self) -> Vec<Grant> {
        // STUB(0008): AP1 reads the set. Fail closed: empty.
        Vec::new()
    }
}
