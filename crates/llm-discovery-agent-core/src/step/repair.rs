//! Per-turn tool-call id repair (D26): ids that are empty, duplicated within a step, or already used earlier
//! in the turn are replaced with `call_<step>_<n>`, so every id is unique in the turn.

use std::collections::HashSet;

use llm_discovery_client::ToolCall;

/// The ids used so far in one turn.
#[derive(Debug, Default)]
pub(crate) struct IdRepair {
    used: HashSet<String>,
}

impl IdRepair {
    /// A fresh turn.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Repairs the ids of one step's calls in place and remembers them. Returns how many were replaced.
    pub(crate) fn repair(&mut self, step: u32, calls: &mut [ToolCall]) -> usize {
        let mut replaced = 0;
        for (n, call) in calls.iter_mut().enumerate() {
            if !call.id.is_empty() && !self.used.contains(&call.id) {
                self.used.insert(call.id.clone());
                continue;
            }
            let mut candidate = format!("call_{step}_{n}");
            let mut suffix = 0_u32;
            while self.used.contains(&candidate) {
                suffix += 1;
                candidate = format!("call_{step}_{n}_{suffix}");
            }
            call.id.clone_from(&candidate);
            self.used.insert(candidate);
            replaced += 1;
        }
        replaced
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(id: &str) -> ToolCall {
        ToolCall::new(id, "t", serde_json::json!({}))
    }

    fn ids(calls: &[ToolCall]) -> Vec<&str> {
        calls.iter().map(|c| c.id.as_str()).collect()
    }

    #[test]
    fn good_ids_are_kept() {
        let mut repair = IdRepair::new();
        let mut calls = vec![call("a"), call("b")];
        assert_eq!(repair.repair(0, &mut calls), 0);
        assert_eq!(ids(&calls), ["a", "b"]);
    }

    #[test]
    fn empty_duplicate_and_reused_ids_are_replaced() {
        let mut repair = IdRepair::new();
        let mut first = vec![call("a")];
        repair.repair(0, &mut first);
        let mut second = vec![call(""), call("x"), call("x"), call("a")];
        assert_eq!(repair.repair(1, &mut second), 3);
        assert_eq!(ids(&second), ["call_1_0", "x", "call_1_2", "call_1_3"]);
    }

    #[test]
    fn a_replacement_never_collides_with_a_used_id() {
        let mut repair = IdRepair::new();
        let mut first = vec![call("call_1_0")];
        repair.repair(0, &mut first);
        let mut second = vec![call("")];
        repair.repair(1, &mut second);
        assert_eq!(ids(&second), ["call_1_0_1"]);
    }
}
