//! D50: a user derives `JsonSchema` through the re-export, so the derive and the client agree on the
//! `schemars` major version (B-M10).
#![cfg(feature = "schemars")]
#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use llm_discovery_client::mock::MockChatModel;
use llm_discovery_client::schemars::JsonSchema;
use llm_discovery_client::{AiMessage, ChatModelExt, ChatResponse, FinishReason, ToolSpec};
use serde::Deserialize;

#[derive(Debug, Deserialize, PartialEq, JsonSchema)]
#[schemars(crate = "llm_discovery_client::schemars")]
struct Weather {
    /// The city.
    city: String,
    celsius: f64,
}

fn block_on<T>(f: impl std::future::Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime")
        .block_on(f)
}

#[test]
fn a_derived_type_makes_a_tool_spec() {
    let spec = ToolSpec::from_type::<Weather>("weather", "Get the weather");
    assert_eq!(spec.name, "weather");
    assert_eq!(spec.parameters["type"], "object");
    assert_eq!(spec.parameters["properties"]["city"]["type"], "string");
    assert_eq!(spec.parameters["properties"]["celsius"]["type"], "number");
}

#[test]
fn structured_typed_sends_the_derived_schema_and_parses() {
    let model = MockChatModel::new("m").reply(ChatResponse::new(
        AiMessage::new(r#"{"city":"Oslo","celsius":3.5}"#),
        FinishReason::Stop,
    ));
    let got: Weather = block_on(model.structured_typed("weather in Oslo")).expect("parsed");
    assert_eq!(
        got,
        Weather {
            city: "Oslo".into(),
            celsius: 3.5
        }
    );
    let sent = model.requests().remove(0);
    let format =
        serde_json::to_value(sent.response_format.expect("a response format")).expect("json");
    assert_eq!(
        format["schema"]["properties"]["city"]["type"], "string",
        "{format}"
    );
}
