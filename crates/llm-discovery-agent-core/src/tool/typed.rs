//! Typed tools (TRD 4.8, D98; the `schemars` feature).

use std::future::Future;

use llm_discovery_client::schemars::JsonSchema;
use llm_discovery_client::{ToolCall, ToolOutput, ToolSpec};
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::traits::decode_arguments;
use super::{Tool, ToolContext, ToolError, ToolTraits};
use crate::ids::BoxFuture;

/// A tool whose arguments are a typed struct with a derived schema.
pub trait TypedTool<C = ()>: Send + Sync + 'static {
    /// The arguments.
    type Args: DeserializeOwned + JsonSchema + Send;
    /// The output; a `String` becomes `ToolOutput::Text`.
    type Output: Serialize;
    /// The tool's name.
    const NAME: &'static str;

    /// The description the model sees.
    fn description(&self) -> String;

    /// What the loop may assume about the tool.
    fn traits(&self) -> ToolTraits {
        ToolTraits::default()
    }

    /// Runs one call.
    fn call(
        &self,
        args: Self::Args,
        cx: ToolContext<C>,
    ) -> impl Future<Output = Result<Self::Output, ToolError>> + Send;
}

/// Adapts a [`TypedTool`] to `Tool` (no blanket impl: coherence).
#[derive(Debug, Clone)]
pub struct Typed<T>(pub T);

impl<C: Send + Sync + 'static, T: TypedTool<C>> Tool<C> for Typed<T> {
    fn spec(&self) -> ToolSpec {
        ToolSpec::from_type::<T::Args>(T::NAME, self.0.description())
    }

    fn traits(&self) -> ToolTraits {
        TypedTool::traits(&self.0)
    }

    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            let args = decode_arguments::<T::Args>(&call)?;
            let output = self.0.call(args, cx).await?;
            match serde_json::to_value(output) {
                Ok(serde_json::Value::String(text)) => Ok(ToolOutput::text(text)),
                Ok(value) => Ok(ToolOutput::json(value)),
                Err(_) => Err(ToolError::failed("the tool's output could not be encoded")),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;
    use crate::testing::tool_context;
    use crate::tool::ToolSet;

    #[derive(Deserialize, JsonSchema)]
    #[schemars(crate = "llm_discovery_client::schemars")]
    struct Args {
        city: String,
    }

    struct Weather;

    impl TypedTool<()> for Weather {
        type Args = Args;
        type Output = serde_json::Value;
        const NAME: &'static str = "weather";

        fn description(&self) -> String {
            "The weather".to_owned()
        }

        fn traits(&self) -> ToolTraits {
            ToolTraits::new().with_read_only(true)
        }

        async fn call(&self, args: Args, _cx: ToolContext<()>) -> Result<Self::Output, ToolError> {
            Ok(serde_json::json!({"city": args.city, "sunny": true}))
        }
    }

    struct Echo;

    impl TypedTool<()> for Echo {
        type Args = Args;
        type Output = String;
        const NAME: &'static str = "echo";

        fn description(&self) -> String {
            "Echoes".to_owned()
        }

        async fn call(&self, args: Args, _cx: ToolContext<()>) -> Result<String, ToolError> {
            Ok(args.city)
        }
    }

    #[tokio::test]
    async fn a_typed_tool_derives_its_schema_decodes_and_encodes() {
        let tool = Typed(Weather);
        let spec = Tool::<()>::spec(&tool);
        assert_eq!(spec, ToolSpec::from_type::<Args>("weather", "The weather"));
        assert!(Tool::<()>::traits(&tool).read_only);
        let out = tool
            .call(
                ToolCall::new("1", "weather", serde_json::json!({"city": "Oslo"})),
                tool_context((), "1"),
            )
            .await
            .unwrap();
        assert_eq!(
            out,
            ToolOutput::json(serde_json::json!({"city": "Oslo", "sunny": true}))
        );
        // a String output is text; arguments as JSON text still decode
        let echo = Typed(Echo)
            .call(
                ToolCall::new("2", "echo", serde_json::json!("{\"city\": \"Rome\"}")),
                tool_context((), "2"),
            )
            .await
            .unwrap();
        assert_eq!(echo, ToolOutput::text("Rome"));
        let bad = Typed(Echo)
            .call(
                ToolCall::new("3", "echo", serde_json::json!({"city": 7})),
                tool_context((), "3"),
            )
            .await;
        assert!(matches!(bad, Err(ToolError::InvalidArguments { .. })));
    }

    #[test]
    fn the_set_builds_typed_tools_with_and_without_traits() {
        let set = ToolSet::<()>::new()
            .typed::<Args, _, _>("plain", "A plain tool", |a: Args, _cx| async move {
                Ok(ToolOutput::text(a.city))
            })
            .typed_with::<Args, _, _>(
                "marked",
                "A marked tool",
                ToolTraits::new().with_requires_approval(true),
                |a: Args, _cx| async move { Ok(ToolOutput::text(a.city)) },
            )
            .with(Typed(Weather));
        assert_eq!(set.len(), 3);
        let specs: Vec<ToolSpec> = set.tools.iter().map(|t| t.spec()).collect();
        assert_eq!(
            specs[0],
            ToolSpec::from_type::<Args>("plain", "A plain tool")
        );
        assert!(!set.tools[0].traits().requires_approval);
        assert!(set.tools[1].traits().requires_approval);
        assert_eq!(specs[2].name, "weather");
    }
}
