//! What a model is reported to support (D7, D51).

use llm_discovery::{ModelCard, ModelFeature};

/// Whether the server reported a feature for a model. Never enforced: a call is sent either way.
///
/// Use [`Support::maybe`] to decide whether to offer a feature, and [`Support::is_reported`] to rely on
/// it.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// The server reported the feature.
    Reported,
    /// The model's details were fetched and do not list the feature.
    NotReported,
    /// The details were not fetched (a basic card), so nothing is known.
    Unknown,
}

impl Support {
    /// The feature was reported: safe to rely on.
    #[must_use]
    pub fn is_reported(self) -> bool {
        self == Self::Reported
    }

    /// The details were fetched and the feature is not in them.
    #[must_use]
    pub fn is_known_absent(self) -> bool {
        self == Self::NotReported
    }

    /// Reported or unknown: worth offering.
    #[must_use]
    pub fn maybe(self) -> bool {
        self != Self::NotReported
    }

    /// The support a card implies for `feature`: `Unknown` for a card that was never enriched.
    #[must_use]
    // Used by the clients from step 2.1c.
    #[allow(dead_code)]
    pub(crate) fn of_card(card: &ModelCard, feature: &ModelFeature) -> Self {
        if !card.enriched {
            Self::Unknown
        } else if card.features.contains(feature) {
            Self::Reported
        } else {
            Self::NotReported
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enriched(features: &[ModelFeature]) -> ModelCard {
        let mut card = ModelCard::new("m");
        card.enriched = true;
        card.features = features.iter().cloned().collect();
        card
    }

    #[test]
    fn helper_truth_table() {
        let table = [
            (Support::Reported, true, false, true),
            (Support::NotReported, false, true, false),
            (Support::Unknown, false, false, true),
        ];
        for (s, reported, absent, maybe) in table {
            assert_eq!(s.is_reported(), reported, "{s:?}");
            assert_eq!(s.is_known_absent(), absent, "{s:?}");
            assert_eq!(s.maybe(), maybe, "{s:?}");
        }
    }

    #[test]
    fn enriched_cards_report_or_deny() {
        let card = enriched(&[ModelFeature::Tools]);
        assert_eq!(
            Support::of_card(&card, &ModelFeature::Tools),
            Support::Reported
        );
        assert_eq!(
            Support::of_card(&card, &ModelFeature::Vision),
            Support::NotReported
        );
    }

    #[test]
    fn unenriched_and_manual_cards_are_unknown() {
        let manual = ModelCard::new("m");
        assert_eq!(
            Support::of_card(&manual, &ModelFeature::Tools),
            Support::Unknown
        );
        let mut basic = enriched(&[ModelFeature::Tools]);
        basic.enriched = false;
        assert_eq!(
            Support::of_card(&basic, &ModelFeature::Tools),
            Support::Unknown
        );
    }
}
