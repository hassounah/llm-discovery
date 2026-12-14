//! The file-backed history store (TRD 4.12, section 6). Filled in step 3.2.

mod envelope;
mod generation;
mod recover;
#[cfg(unix)]
mod unix;
