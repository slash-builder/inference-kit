//! The environment variables this crate reads, and the rule for reading them.
//!
//! **Internal to the `inference-kit` binary and the tests; not covered by semver.** This module is hidden from the
//! documentation and may change or disappear in any release. The library itself reads none of these variables.
//!
//! Every variable is spelled `INFERENCE_KIT_<NAME>`. Before 0.2.0 was published the prefix was `AI_KIT_`; the old spelling is
//! still honoured as a fallback, so an existing deployment keeps working:
//!
//! - if `INFERENCE_KIT_<NAME>` is set (even to the empty string), it is the value, and `AI_KIT_<NAME>` is **not read at all**;
//! - otherwise, if `AI_KIT_<NAME>` is set, it is the value, and the lookup says it was found under the deprecated name;
//! - the two are never combined.
//!
//! The library never prints. A lookup that used the old name returns it in [`EnvValue::deprecated_name`] and offers a one-line
//! [`EnvValue::notice`] that names both variables and **never contains the value**; the caller decides where, and whether, to show
//! it (the `inference-kit` binary prints it once to stderr).
//!
//! None of these variables carries a secret: they hold directories, URLs, model ids and numbers. A secret (an API key) is never read
//! from the environment by the credential sources in this crate; see the README.

use std::ffi::OsString;

/// The prefix of every variable this crate reads.
pub const PREFIX: &str = "INFERENCE_KIT_";

/// The earlier prefix, still honoured when the new variable is unset.
pub const DEPRECATED_PREFIX: &str = "AI_KIT_";

/// The names (without the prefix) of every variable that was renamed from `AI_KIT_<NAME>` to `INFERENCE_KIT_<NAME>`.
pub const VARIABLES: &[&str] = &[
    "DEVICE",
    "MODEL_DIR",
    "TEST_MODEL",
    "MM_CATALOG",
    "ZIMAGE_NATIVE",
    "ZIMAGE_GGUF",
    "ZIMAGE_REF",
    "OLLAMA_MODEL",
    "OLLAMA_URL",
    "OLLAMA_CTX",
    "LIVE_URL",
    "LIVE_MODEL",
    "LIVE_CTX",
    "LIVE_EXPECT",
];

/// A value found by [`lookup`], and where it was found.
#[derive(Clone, PartialEq, Eq)]
pub struct EnvValue {
    value: String,
    suffix: String,
    deprecated: bool,
}

impl EnvValue {
    /// The value.
    pub fn value(&self) -> &str {
        &self.value
    }

    /// The value, by move.
    pub fn into_value(self) -> String {
        self.value
    }

    /// The full name of the variable the value was found under, if it was the deprecated one (`AI_KIT_<NAME>`).
    pub fn deprecated_name(&self) -> Option<String> {
        self.deprecated
            .then(|| format!("{DEPRECATED_PREFIX}{}", self.suffix))
    }

    /// A one-line deprecation notice if the old name was used, else `None`. It names the old and the new variable and never the
    /// value.
    pub fn notice(&self) -> Option<String> {
        self.deprecated.then(|| {
            format!(
                "inference-kit: environment variable {DEPRECATED_PREFIX}{s} is deprecated and will stop being read in a later release; set {PREFIX}{s} instead",
                s = self.suffix
            )
        })
    }
}

// The value is deliberately left out: a `Debug` print of a lookup must never be the way a value reaches a log.
impl std::fmt::Debug for EnvValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnvValue")
            .field("name", &self.suffix)
            .field("deprecated", &self.deprecated)
            .finish_non_exhaustive()
    }
}

/// Look `INFERENCE_KIT_<suffix>` up in the process environment, falling back to `AI_KIT_<suffix>`; see the module documentation.
/// A value that is not valid Unicode is treated as unset *for that name*, but a set new name still hides the old one.
pub fn lookup(suffix: &str) -> Option<EnvValue> {
    lookup_with(suffix, |name| std::env::var_os(name))
}

/// The value of `INFERENCE_KIT_<suffix>` (or the deprecated `AI_KIT_<suffix>`), without the notice. Use [`lookup`] when the caller
/// can show the deprecation notice.
pub fn var(suffix: &str) -> Option<String> {
    lookup(suffix).map(EnvValue::into_value)
}

/// [`lookup`] against a caller-supplied environment (a test, or a host that keeps its own).
pub fn lookup_with(suffix: &str, get: impl Fn(&str) -> Option<OsString>) -> Option<EnvValue> {
    match lookup_detailed_with(suffix, get) {
        Lookup::Found(v) => Some(v),
        Lookup::Unset | Lookup::NotUnicode { .. } => None,
    }
}

/// What a lookup found: nothing, a value, or a variable that is set but is not valid Unicode (which is treated as unset, and
/// reported so that the caller can say so).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lookup {
    /// Neither name is set.
    Unset,
    /// A value, under the new or the deprecated name.
    Found(EnvValue),
    /// The variable that decided the lookup (the new name if it is set, else the old one) is set but not valid Unicode, so it is
    /// ignored. `name` is the variable's name; its value is never reported.
    NotUnicode {
        /// The full name of the variable.
        name: String,
    },
}

impl Lookup {
    /// A one-line message for [`Lookup::NotUnicode`] (the name, never the value), else `None`.
    pub fn invalid_notice(&self) -> Option<String> {
        match self {
            Lookup::NotUnicode { name } => Some(format!(
                "inference-kit: environment variable {name} is not valid UTF-8 and was ignored"
            )),
            _ => None,
        }
    }
}

/// [`lookup`], but a variable that is set and not valid Unicode is reported as [`Lookup::NotUnicode`] instead of looking unset.
pub fn lookup_detailed(suffix: &str) -> Lookup {
    lookup_detailed_with(suffix, |name| std::env::var_os(name))
}

/// [`lookup_detailed`] against a caller-supplied environment.
pub fn lookup_detailed_with(suffix: &str, get: impl Fn(&str) -> Option<OsString>) -> Lookup {
    let make = |name: String, value: OsString, deprecated: bool| match value.into_string() {
        Ok(value) => Lookup::Found(EnvValue {
            value,
            suffix: suffix.to_string(),
            deprecated,
        }),
        Err(_) => Lookup::NotUnicode { name },
    };
    // The new name is set: it wins, and the old name is not even read.
    let new = format!("{PREFIX}{suffix}");
    if let Some(v) = get(&new) {
        return make(new, v, false);
    }
    let old = format!("{DEPRECATED_PREFIX}{suffix}");
    match get(&old) {
        Some(v) => make(old, v, true),
        None => Lookup::Unset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> HashMap<String, OsString> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), OsString::from(v)))
            .collect()
    }

    #[test]
    fn every_listed_variable_is_read_by_the_new_name_the_old_name_and_both() {
        for s in VARIABLES {
            let new = format!("{PREFIX}{s}");
            let old = format!("{DEPRECATED_PREFIX}{s}");

            let only_new = env(&[(&new, "N")]);
            let got = lookup_with(s, |n| only_new.get(n).cloned()).unwrap();
            assert_eq!((got.value(), got.deprecated_name()), ("N", None), "{s}");

            let only_old = env(&[(&old, "O")]);
            let got = lookup_with(s, |n| only_old.get(n).cloned()).unwrap();
            assert_eq!(got.value(), "O", "{s}");
            assert_eq!(got.deprecated_name().as_deref(), Some(old.as_str()), "{s}");

            let both = env(&[(&old, "O"), (&new, "N")]);
            let got = lookup_with(s, |n| both.get(n).cloned()).unwrap();
            assert_eq!((got.value(), got.deprecated_name()), ("N", None), "{s}");
        }
    }

    #[test]
    fn the_old_name_is_not_even_read_when_the_new_one_is_set() {
        let asked = RefCell::new(Vec::new());
        let e = env(&[("INFERENCE_KIT_DEVICE", "cuda"), ("AI_KIT_DEVICE", "cpu")]);
        let got = lookup_with("DEVICE", |n| {
            asked.borrow_mut().push(n.to_string());
            e.get(n).cloned()
        })
        .unwrap();
        assert_eq!(got.value(), "cuda");
        assert_eq!(asked.into_inner(), vec!["INFERENCE_KIT_DEVICE".to_string()]);
    }

    #[test]
    fn a_non_unicode_new_value_is_unset_but_still_hides_the_old_one() {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let mut e = env(&[("AI_KIT_DEVICE", "cpu")]);
            e.insert(
                "INFERENCE_KIT_DEVICE".into(),
                OsString::from_vec(vec![0xff, 0xfe]),
            );
            assert!(lookup_with("DEVICE", |n| e.get(n).cloned()).is_none());
        }
    }

    #[test]
    #[cfg(unix)]
    fn a_non_unicode_old_value_with_the_new_name_unset_is_unset_and_reported_by_name_only() {
        use std::os::unix::ffi::OsStringExt;
        let mut e = HashMap::new();
        e.insert(
            "AI_KIT_MODEL_DIR".to_string(),
            OsString::from_vec(b"/secret\xff\xfe".to_vec()),
        );
        assert!(lookup_with("MODEL_DIR", |n| e.get(n).cloned()).is_none());
        let l = lookup_detailed_with("MODEL_DIR", |n| e.get(n).cloned());
        assert_eq!(
            l,
            Lookup::NotUnicode {
                name: "AI_KIT_MODEL_DIR".into()
            }
        );
        let n = l.invalid_notice().unwrap();
        assert!(
            n.contains("AI_KIT_MODEL_DIR") && n.contains("not valid UTF-8"),
            "{n}"
        );
        assert!(!n.contains("secret") && !format!("{l:?}").contains("secret"));
    }

    #[test]
    fn the_notice_names_both_variables_and_never_the_value() {
        let e = env(&[("AI_KIT_OLLAMA_URL", "http://hunter2.invalid")]);
        let got = lookup_with("OLLAMA_URL", |n| e.get(n).cloned()).unwrap();
        let n = got.notice().unwrap();
        assert!(n.contains("AI_KIT_OLLAMA_URL") && n.contains("INFERENCE_KIT_OLLAMA_URL"));
        assert!(!n.contains("hunter2") && !n.contains('\n'));
        assert!(!format!("{got:?}").contains("hunter2"));
    }
}
