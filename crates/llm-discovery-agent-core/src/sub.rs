//! Sub-agents (TRD 4.14). Step 2.1 declares `BudgetShare`; `AgentTool` is step 4.2.

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// What a child agent may use of its parent's remaining budget. Reserved at child start; unused parts are
/// refunded at the end (D107).
///
/// # Example
///
/// ```
/// use llm_discovery_agent_core::BudgetShare;
///
/// let share = BudgetShare::default();
/// assert_eq!((share.token_fraction, share.tool_call_fraction), (0.5, 0.5));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BudgetShare {
    /// A cap on the child's steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<NonZeroU32>,
    /// The share of the parent's remaining tokens: 0.5.
    pub token_fraction: f32,
    /// The share of the parent's remaining tool calls: 0.5.
    pub tool_call_fraction: f32,
}

impl BudgetShare {
    /// The default share.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Caps the child's steps.
    #[must_use]
    pub fn with_max_steps(mut self, n: NonZeroU32) -> Self {
        self.max_steps = Some(n);
        self
    }

    /// Sets the token share.
    #[must_use]
    pub fn with_token_fraction(mut self, f: f32) -> Self {
        self.token_fraction = f;
        self
    }

    /// Sets the tool-call share.
    #[must_use]
    pub fn with_tool_call_fraction(mut self, f: f32) -> Self {
        self.tool_call_fraction = f;
        self
    }

    /// Checks that both fractions are numbers above 0 and at most 1.
    ///
    /// # Errors
    ///
    /// A `ConfigError` naming the first bad fraction.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let fractions = [
            ("budget_share.token_fraction", self.token_fraction),
            ("budget_share.tool_call_fraction", self.tool_call_fraction),
        ];
        for (option, value) in fractions {
            if !(value.is_finite() && value > 0.0 && value <= 1.0) {
                return Err(ConfigError::new(
                    option,
                    "must be above 0 and at most 1; a share of 0 would stop the child at once",
                ));
            }
        }
        Ok(())
    }
}

impl Default for BudgetShare {
    fn default() -> Self {
        Self {
            max_steps: None,
            token_fraction: 0.5,
            tool_call_fraction: 0.5,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_round_trip() {
        let share = BudgetShare::default();
        assert_eq!(
            (
                share.max_steps,
                share.token_fraction,
                share.tool_call_fraction
            ),
            (None, 0.5, 0.5)
        );
        assert_eq!(serde_json::from_str::<BudgetShare>("{}").unwrap(), share);
        let tuned = BudgetShare::new()
            .with_max_steps(NonZeroU32::new(4).unwrap())
            .with_token_fraction(0.25)
            .with_tool_call_fraction(0.75);
        let json = serde_json::to_string(&tuned).unwrap();
        assert_eq!(serde_json::from_str::<BudgetShare>(&json).unwrap(), tuned);
        assert!(
            serde_json::to_value(&share)
                .unwrap()
                .get("max_steps")
                .is_none()
        );
    }

    #[test]
    fn fractions_must_be_in_range() {
        assert!(BudgetShare::default().validate().is_ok());
        assert!(
            BudgetShare::new()
                .with_token_fraction(1.0)
                .validate()
                .is_ok()
        );
        for bad in [0.0, -0.1, 1.5, f32::NAN, f32::INFINITY] {
            let token = BudgetShare::new().with_token_fraction(bad).validate();
            assert_eq!(token.unwrap_err().option, "budget_share.token_fraction");
            let calls = BudgetShare::new().with_tool_call_fraction(bad).validate();
            assert_eq!(calls.unwrap_err().option, "budget_share.tool_call_fraction");
        }
    }
}
