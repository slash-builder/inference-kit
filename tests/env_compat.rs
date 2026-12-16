//! Every renamed environment variable is read through its new name, falls back to its old name, and ignores the old name when both
//! are set. This file runs in its own process and puts every variable back the way it found it. The `INFERENCE_KIT_*` name is the
//! one to use; the `AI_KIT_*` name is the deprecated spelling that is still honoured.

use inference_kit::env::{self, DEPRECATED_PREFIX, PREFIX, VARIABLES};
use std::ffi::OsString;
use std::sync::Mutex;

// the process environment is shared by every test in this file
static LOCK: Mutex<()> = Mutex::new(());

struct Saved(Vec<(String, Option<OsString>)>);

impl Saved {
    fn all() -> Saved {
        let mut v = Vec::new();
        for s in VARIABLES {
            for p in [PREFIX, DEPRECATED_PREFIX] {
                let n = format!("{p}{s}");
                v.push((n.clone(), std::env::var_os(&n)));
                std::env::remove_var(&n);
            }
        }
        Saved(v)
    }
}

impl Drop for Saved {
    fn drop(&mut self) {
        for (n, v) in &self.0 {
            match v {
                Some(v) => std::env::set_var(n, v),
                None => std::env::remove_var(n),
            }
        }
    }
}

#[test]
fn the_variable_list_is_the_complete_set_of_renamed_variables() {
    let mut names: Vec<&str> = VARIABLES.to_vec();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), VARIABLES.len(), "no duplicates");
    for want in [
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
    ] {
        assert!(VARIABLES.contains(&want), "{want}");
    }
    assert_eq!(VARIABLES.len(), 14);
}

#[test]
fn unset_is_none() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Saved::all();
    for s in VARIABLES {
        assert!(env::lookup(s).is_none(), "{s}");
        assert!(env::var(s).is_none(), "{s}");
    }
}

#[test]
fn the_new_name_is_read_and_is_not_a_deprecation() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Saved::all();
    for s in VARIABLES {
        std::env::set_var(format!("{PREFIX}{s}"), format!("new-{s}"));
        let got = env::lookup(s).unwrap();
        assert_eq!(got.value(), format!("new-{s}"));
        assert_eq!(got.deprecated_name(), None, "{s}");
        assert_eq!(got.notice(), None, "{s}");
        assert_eq!(env::var(s).as_deref(), Some(format!("new-{s}").as_str()));
        std::env::remove_var(format!("{PREFIX}{s}"));
    }
}

#[test]
fn the_old_name_is_honoured_when_the_new_one_is_unset() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Saved::all();
    for s in VARIABLES {
        std::env::set_var(format!("{DEPRECATED_PREFIX}{s}"), format!("old-{s}"));
        let got = env::lookup(s).unwrap();
        assert_eq!(got.value(), format!("old-{s}"));
        assert_eq!(
            got.deprecated_name(),
            Some(format!("{DEPRECATED_PREFIX}{s}"))
        );
        assert_eq!(env::var(s).as_deref(), Some(format!("old-{s}").as_str()));
        std::env::remove_var(format!("{DEPRECATED_PREFIX}{s}"));
    }
}

#[test]
fn when_both_are_set_the_new_one_wins_and_the_old_one_is_ignored() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Saved::all();
    for s in VARIABLES {
        std::env::set_var(format!("{DEPRECATED_PREFIX}{s}"), "old-value");
        std::env::set_var(format!("{PREFIX}{s}"), "new-value");
        let got = env::lookup(s).unwrap();
        // exactly the new value: never the old one, never a combination of the two
        assert_eq!(got.value(), "new-value", "{s}");
        assert_eq!(got.deprecated_name(), None, "{s}");
        assert_eq!(
            got.notice(),
            None,
            "{s}: the old name is ignored, so there is nothing to warn about"
        );
        std::env::remove_var(format!("{DEPRECATED_PREFIX}{s}"));
        std::env::remove_var(format!("{PREFIX}{s}"));
    }
}

#[test]
fn an_empty_new_value_is_still_set_and_wins() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Saved::all();
    std::env::set_var("AI_KIT_MODEL_DIR", "old");
    std::env::set_var("INFERENCE_KIT_MODEL_DIR", "");
    assert_eq!(env::var("MODEL_DIR").as_deref(), Some(""));
}

#[test]
fn the_notice_names_the_old_variable_and_never_its_value() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _s = Saved::all();
    std::env::set_var("AI_KIT_OLLAMA_URL", "http://secret-looking-value.invalid");
    let got = env::lookup("OLLAMA_URL").unwrap();
    let n = got.notice().unwrap();
    assert!(n.contains("AI_KIT_OLLAMA_URL"), "{n}");
    assert!(n.contains("INFERENCE_KIT_OLLAMA_URL"), "{n}");
    assert!(!n.contains("secret-looking-value"), "{n}");
    assert!(!n.contains('\n'), "one line");
    let dbg = format!("{got:?}");
    assert!(!dbg.contains("secret-looking-value"), "{dbg}");
}
