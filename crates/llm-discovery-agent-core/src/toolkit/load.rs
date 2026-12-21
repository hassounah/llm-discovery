//! The two loader tools, `load_toolkit` and `find_tools` (D175, D176). Crate-private. Step 0 freezes their two
//! specs (the model-facing schemas, OD-15); A2 writes the tools that answer.

// STUB(0008): A2 registers the tools; until then only the spec tests call the builders.
#![cfg_attr(not(test), allow(dead_code))]

use llm_discovery_client::ToolSpec;
use serde_json::{Value, json};

use crate::ids::{ToolName, ToolkitName};

/// The most names the `load_toolkit` argument lists as an `enum` (OD-15, D271). More than this and the name is
/// free text.
pub(crate) const MAX_ENUM_NAMES: usize = 16;

/// The spec of `load_toolkit`. `catalogued` is the catalogue's names in order, when the section renders at tier 1
/// or 2; with `None`, or with more than [`MAX_ENUM_NAMES`], the name is free text. A hidden or uncatalogued name
/// is never listed.
pub(crate) fn load_toolkit_spec(name: &ToolName, catalogued: Option<&[ToolkitName]>) -> ToolSpec {
    let mut property = json!({
        "type": "string",
        "description": "A toolkit name from the toolkit catalogue."
    });
    if let Some(names) = catalogued.filter(|names| names.len() <= MAX_ENUM_NAMES) {
        let listed: Vec<Value> = names.iter().map(|n| Value::from(n.as_str())).collect();
        property["enum"] = Value::Array(listed);
    }
    ToolSpec::new(
        name.as_str(),
        "Load a toolkit. Its tools are offered from your next step and stay loaded.",
        json!({
            "type": "object",
            "properties": { "name": property },
            "required": ["name"],
            "additionalProperties": false
        }),
    )
}

/// The spec of `find_tools`.
pub(crate) fn find_tools_spec(name: &ToolName) -> ToolSpec {
    ToolSpec::new(
        name.as_str(),
        "Search the toolkit and skill catalogue by words.",
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A few words about what you need, such as \"edit files\"."
                }
            },
            "required": ["query"],
            "additionalProperties": false
        }),
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use super::*;
    use crate::config::Notices;
    use crate::skill::{LoadSkillTool, SkillRun};
    use crate::tool::Tool;

    fn tool(name: &str) -> ToolName {
        ToolName::new(name).unwrap()
    }

    fn kit(name: &str) -> ToolkitName {
        ToolkitName::new(name).unwrap()
    }

    mod rows {
        use super::*;

        /// N03a: the specs of the three meta tools (names, argument names, types, enums and
        /// `additionalProperties: false`).
        #[test]
        fn n03a_meta_tool_specs() {
            let names = [kit("fs"), kit("git")];
            let skill_run = SkillRun::new(
                Vec::new(),
                Vec::new(),
                BTreeSet::new(),
                Arc::new(Notices::default()),
            );
            let load_skill: ToolSpec = <LoadSkillTool as Tool<()>>::spec(&LoadSkillTool::new(
                tool("load_skill"),
                skill_run,
            ));
            let specs = vec![
                load_skill,
                load_toolkit_spec(&tool("load_toolkit"), Some(&names)),
                load_toolkit_spec(&tool("load_toolkit"), None),
                find_tools_spec(&tool("find_tools")),
            ];
            for spec in &specs {
                assert_eq!(
                    spec.parameters["additionalProperties"],
                    json!(false),
                    "{}",
                    spec.name
                );
            }
            insta::assert_json_snapshot!("n03a_meta_tool_specs", specs);
        }

        #[test]
        fn n03a_the_enum_is_left_out_above_sixteen_names() {
            let many: Vec<ToolkitName> = (0..=MAX_ENUM_NAMES)
                .map(|i| kit(&format!("k{i}")))
                .collect();
            let spec = load_toolkit_spec(&tool("load_toolkit"), Some(&many));
            assert!(spec.parameters["properties"]["name"].get("enum").is_none());
            let exact = &many[..MAX_ENUM_NAMES];
            let spec = load_toolkit_spec(&tool("load_toolkit"), Some(exact));
            let listed = spec.parameters["properties"]["name"]["enum"]
                .as_array()
                .unwrap();
            assert_eq!(listed.len(), MAX_ENUM_NAMES);
        }
    }
}
