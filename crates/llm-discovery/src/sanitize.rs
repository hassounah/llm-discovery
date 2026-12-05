//! Sanitizing of untrusted, server-supplied strings.
//!
//! The Cc/Cf filter, length caps and the checked-in `Cf` table land in plan step 1.6.

use std::borrow::Cow;

/// Strips control (`Cc`) and format (`Cf`) characters, then caps the result at 1024 bytes.
///
/// The cap is applied on a UTF-8 boundary and marked with `…`. This is the sanitizer the library
/// applies to server-supplied strings, exposed for callers that render them.
#[must_use]
pub fn sanitize_display(s: &str) -> Cow<'_, str> {
    let _ = s;
    unimplemented!("sanitize_display lands in plan step 1.6")
}
