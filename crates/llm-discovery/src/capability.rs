//! Scan capabilities: which pipeline stages run.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::options::OptionsError;

/// One stage of the scan pipeline. Declaration order is execution order.
#[non_exhaustive]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Probe previously known endpoints first.
    Hints,
    /// Check which hosts answer (ICMP, with a TCP fallback).
    HostAlive,
    /// Find open TCP ports.
    PortSweep,
    /// Fingerprint the provider behind an open port.
    Identify,
    /// Fetch richer model details.
    Enrich,
}

impl Capability {
    const ALL_IN_ORDER: [Capability; 5] = [
        Capability::Hints,
        Capability::HostAlive,
        Capability::PortSweep,
        Capability::Identify,
        Capability::Enrich,
    ];

    const fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// A set of [`Capability`] values.
///
/// Serializes as a list in execution order. Deserializes from a list of names or from a preset name
/// (`"quick"`, `"standard"`, `"all"`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Capabilities(u8);

impl Capabilities {
    /// No capabilities. Rejected by `ScanOptionsBuilder::build`.
    pub const NONE: Self = Self(0);
    /// `PortSweep` and `Identify`.
    pub const QUICK: Self = Self(Capability::PortSweep.bit() | Capability::Identify.bit());
    /// `PortSweep`, `Identify` and `Enrich`. The default.
    pub const STANDARD: Self = Self(Self::QUICK.0 | Capability::Enrich.bit());
    /// Every capability.
    pub const ALL: Self =
        Self(Self::STANDARD.0 | Capability::Hints.bit() | Capability::HostAlive.bit());

    /// Returns the set with `c` added.
    #[must_use]
    pub const fn with(self, c: Capability) -> Self {
        Self(self.0 | c.bit())
    }

    /// Returns the set with `c` removed.
    #[must_use]
    pub const fn without(self, c: Capability) -> Self {
        Self(self.0 & !c.bit())
    }

    /// Whether the set contains `c`.
    #[must_use]
    pub const fn contains(self, c: Capability) -> bool {
        self.0 & c.bit() != 0
    }

    /// Iterates the capabilities in execution order.
    pub fn iter(self) -> impl Iterator<Item = Capability> {
        Capability::ALL_IN_ORDER
            .into_iter()
            .filter(move |c| self.contains(*c))
    }

    /// Checks the set is runnable: not empty, and Enrich implies Identify.
    ///
    /// # Errors
    ///
    /// Returns [`OptionsError::NoCapabilities`] or [`OptionsError::EnrichRequiresIdentify`].
    pub fn validate(self) -> Result<(), OptionsError> {
        if self == Self::NONE {
            return Err(OptionsError::NoCapabilities);
        }
        if self.contains(Capability::Enrich) && !self.contains(Capability::Identify) {
            return Err(OptionsError::EnrichRequiresIdentify);
        }
        Ok(())
    }
}

impl Default for Capabilities {
    fn default() -> Self {
        Self::STANDARD
    }
}

impl FromIterator<Capability> for Capabilities {
    fn from_iter<T: IntoIterator<Item = Capability>>(iter: T) -> Self {
        iter.into_iter().fold(Self::NONE, Self::with)
    }
}

/// Why a capability string could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilitiesParseError(String);

impl fmt::Display for CapabilitiesParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown capability '{}'; valid: quick, standard, all, or a comma-separated list of hints, host_alive, port_sweep, identify, enrich",
            self.0
        )
    }
}

impl std::error::Error for CapabilitiesParseError {}

fn parse_name(name: &str) -> Option<Capability> {
    match name {
        "hints" => Some(Capability::Hints),
        "host_alive" => Some(Capability::HostAlive),
        "port_sweep" => Some(Capability::PortSweep),
        "identify" => Some(Capability::Identify),
        "enrich" => Some(Capability::Enrich),
        _ => None,
    }
}

impl FromStr for Capabilities {
    type Err = CapabilitiesParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        match s {
            "quick" => return Ok(Self::QUICK),
            "standard" => return Ok(Self::STANDARD),
            "all" => return Ok(Self::ALL),
            _ => {}
        }
        let mut set = Self::NONE;
        for token in s.split(',').map(str::trim) {
            let cap = parse_name(token).ok_or_else(|| CapabilitiesParseError(token.to_owned()))?;
            set = set.with(cap);
        }
        Ok(set)
    }
}

impl Serialize for Capabilities {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CapabilitiesRepr {
    Preset(String),
    List(Vec<Capability>),
}

impl<'de> Deserialize<'de> for Capabilities {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match CapabilitiesRepr::deserialize(deserializer)? {
            CapabilitiesRepr::List(list) => Ok(list.into_iter().collect()),
            CapabilitiesRepr::Preset(name) => match name.as_str() {
                "quick" => Ok(Self::QUICK),
                "standard" => Ok(Self::STANDARD),
                "all" => Ok(Self::ALL),
                other => Err(serde::de::Error::custom(CapabilitiesParseError(
                    other.to_owned(),
                ))),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_contain_expected_members() {
        assert!(Capabilities::QUICK.contains(Capability::PortSweep));
        assert!(Capabilities::QUICK.contains(Capability::Identify));
        assert!(!Capabilities::QUICK.contains(Capability::Enrich));
        assert!(Capabilities::STANDARD.contains(Capability::Enrich));
        assert!(!Capabilities::STANDARD.contains(Capability::Hints));
        for c in Capability::ALL_IN_ORDER {
            assert!(Capabilities::ALL.contains(c));
            assert!(!Capabilities::NONE.contains(c));
        }
        assert_eq!(Capabilities::default(), Capabilities::STANDARD);
    }

    #[test]
    fn iter_is_in_execution_order() {
        let got: Vec<_> = Capabilities::ALL.iter().collect();
        assert_eq!(got, Capability::ALL_IN_ORDER.to_vec());
        let set: Capabilities = [Capability::Enrich, Capability::Hints]
            .into_iter()
            .collect();
        assert_eq!(
            set.iter().collect::<Vec<_>>(),
            vec![Capability::Hints, Capability::Enrich]
        );
    }

    #[test]
    fn with_and_without_round_trip() {
        let set = Capabilities::NONE.with(Capability::Hints);
        assert!(set.contains(Capability::Hints));
        assert_eq!(set.without(Capability::Hints), Capabilities::NONE);
    }

    #[test]
    fn validate_rejects_empty_and_enrich_without_identify() {
        assert!(matches!(
            Capabilities::NONE.validate(),
            Err(OptionsError::NoCapabilities)
        ));
        let bad = Capabilities::NONE.with(Capability::Enrich);
        assert!(matches!(
            bad.validate(),
            Err(OptionsError::EnrichRequiresIdentify)
        ));
        assert!(Capabilities::STANDARD.validate().is_ok());
    }

    #[test]
    fn parses_presets_and_lists() {
        assert_eq!(
            "quick".parse::<Capabilities>().unwrap(),
            Capabilities::QUICK
        );
        assert_eq!("all".parse::<Capabilities>().unwrap(), Capabilities::ALL);
        let set: Capabilities = "port_sweep, identify".parse().unwrap();
        assert_eq!(set, Capabilities::QUICK);
        let err = "bogus".parse::<Capabilities>().unwrap_err();
        assert!(err.to_string().contains("unknown capability 'bogus'"));
    }

    #[test]
    fn serde_round_trips_as_ordered_list_and_accepts_presets() {
        let json = serde_json::to_string(&Capabilities::STANDARD).unwrap();
        assert_eq!(json, r#"["port_sweep","identify","enrich"]"#);
        let back: Capabilities = serde_json::from_str(&json).unwrap();
        assert_eq!(back, Capabilities::STANDARD);
        let preset: Capabilities = serde_json::from_str(r#""quick""#).unwrap();
        assert_eq!(preset, Capabilities::QUICK);
        assert!(serde_json::from_str::<Capabilities>(r#""nope""#).is_err());
        assert!(serde_json::from_str::<Capabilities>(r#"["nope"]"#).is_err());
    }
}
