//! Tools (TRD 4.8, D4, D78, D80, D82, D98). Step 2.1 declares the data and the traits; dispatch, caps and the
//! typed adapters are step 2.3.

mod cap;
pub(crate) mod dispatcher;
mod fn_tool;
mod set;
mod source;
mod traits;
#[cfg(feature = "schemars")]
mod typed;

pub use fn_tool::FnTool;
pub use set::ToolSet;
pub use source::{SourceTrust, ToolSource};
pub use traits::{
    CallAdmission, Tool, ToolContext, ToolError, ToolExchange, ToolResult, ToolTraits,
};
pub(crate) use traits::{decode_arguments, render};
#[cfg(feature = "schemars")]
pub use typed::{Typed, TypedTool};
