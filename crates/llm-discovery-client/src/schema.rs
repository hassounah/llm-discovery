//! JSON schema helpers. The only module (with the rig converter) that names `schemars`.

/// The JSON schema of `T`.
#[cfg(feature = "schemars")]
pub(crate) fn schema_of<T: schemars::JsonSchema>() -> serde_json::Value {
    schemars::schema_for!(T).to_value()
}

#[cfg(all(test, feature = "schemars"))]
mod tests {
    use super::*;

    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct Args {
        city: String,
    }

    #[test]
    fn schema_of_describes_the_type() {
        let v = schema_of::<Args>();
        assert_eq!(v["type"], "object");
        assert!(v["properties"]["city"].is_object());
    }

    #[test]
    fn tool_spec_from_type_uses_it() {
        let spec = crate::message::ToolSpec::from_type::<Args>("weather", "Get weather");
        assert_eq!(spec.name, "weather");
        assert_eq!(spec.parameters["properties"]["city"]["type"], "string");
    }
}
