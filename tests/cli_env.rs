//! The command-line binary reads `INFERENCE_KIT_MODEL_DIR` (and the old `AI_KIT_MODEL_DIR` as a fallback) and, when it uses the old
//! name, prints one line to stderr naming the old variable and never its value. The library prints nothing.
#![cfg(feature = "candle")]

use std::process::{Command, Output};

const SENTINEL: &str = "/nonexistent-ik-sentinel-dir";

fn run(env: &[(&str, &str)]) -> Output {
    let os: Vec<(&str, std::ffi::OsString)> = env.iter().map(|(k, v)| (*k, (*v).into())).collect();
    run_os(&os)
}

/// Run `cache-stats` in an empty directory (so the default `./dev-models` does not exist) with exactly these variables set.
fn run_os(env: &[(&str, std::ffi::OsString)]) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Command::new(env!("CARGO_BIN_EXE_inference-kit"));
    c.arg("cache-stats").current_dir(dir.path());
    for n in ["AI_KIT_MODEL_DIR", "INFERENCE_KIT_MODEL_DIR"] {
        c.env_remove(n);
    }
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().unwrap()
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

#[test]
fn the_new_name_is_used_and_prints_no_deprecation() {
    let (out, err) = text(&run(&[("INFERENCE_KIT_MODEL_DIR", SENTINEL)]));
    assert!(!err.contains("deprecated"), "{err}");
    assert!(!out.contains("deprecated"), "{out}");
    assert!(
        format!("{out}{err}").contains(SENTINEL),
        "the catalog path comes from the new variable: {out}{err}"
    );
}

#[test]
fn the_old_name_is_honoured_with_one_stderr_line_that_never_shows_the_value() {
    let (out, err) = text(&run(&[("AI_KIT_MODEL_DIR", SENTINEL)]));
    assert!(
        format!("{out}{err}").contains(SENTINEL),
        "the old variable still sets the catalog path: {out}{err}"
    );
    let lines: Vec<&str> = err
        .lines()
        .filter(|l| l.contains("AI_KIT_MODEL_DIR"))
        .collect();
    assert_eq!(lines.len(), 1, "exactly one notice line: {err}");
    assert!(lines[0].contains("INFERENCE_KIT_MODEL_DIR"), "{}", lines[0]);
    assert!(
        !lines[0].contains(SENTINEL),
        "the notice never shows the value: {}",
        lines[0]
    );
    assert!(
        !out.contains("AI_KIT_MODEL_DIR"),
        "nothing on stdout: {out}"
    );
}

#[test]
fn with_both_set_the_new_one_wins_and_nothing_is_said_about_the_old_one() {
    let (out, err) = text(&run(&[
        ("AI_KIT_MODEL_DIR", "/nonexistent-ik-old-dir"),
        ("INFERENCE_KIT_MODEL_DIR", SENTINEL),
    ]));
    let all = format!("{out}{err}");
    assert!(all.contains(SENTINEL), "{all}");
    assert!(!all.contains("nonexistent-ik-old-dir"), "{all}");
    assert!(!err.contains("AI_KIT_MODEL_DIR"), "{err}");
}

const DEFAULT: &str = "./dev-models/catalog.yaml";

#[test]
fn an_empty_new_value_means_the_default_directory_not_a_catalog_at_the_filesystem_root() {
    // the library rule is that a set new name wins even when empty (so the old name is not read); the binary then treats the
    // empty value as unset
    let (out, err) = text(&run(&[
        ("INFERENCE_KIT_MODEL_DIR", ""),
        ("AI_KIT_MODEL_DIR", SENTINEL),
    ]));
    let all = format!("{out}{err}");
    assert!(all.contains(DEFAULT), "{all}");
    assert!(
        !all.contains(SENTINEL),
        "the old name is not read when the new one is set: {all}"
    );
    assert!(
        !all.contains(" /catalog.yaml") && !all.contains("'/catalog.yaml"),
        "{all}"
    );
}

#[test]
fn an_empty_old_value_is_also_the_default_directory() {
    let (out, err) = text(&run(&[("AI_KIT_MODEL_DIR", "")]));
    let all = format!("{out}{err}");
    assert!(all.contains(DEFAULT), "{all}");
}

#[cfg(unix)]
mod not_utf8 {
    use super::*;
    use std::os::unix::ffi::OsStringExt;

    fn bad() -> std::ffi::OsString {
        std::ffi::OsString::from_vec(b"/secretdir-\xff\xfe".to_vec())
    }

    #[test]
    fn a_non_utf8_old_value_is_ignored_and_reported_by_name_only() {
        let (out, err) = text(&run_os(&[("AI_KIT_MODEL_DIR", bad())]));
        let all = format!("{out}{err}");
        assert!(all.contains(DEFAULT), "treated as unset: {all}");
        let lines: Vec<&str> = err
            .lines()
            .filter(|l| l.contains("AI_KIT_MODEL_DIR"))
            .collect();
        assert_eq!(lines.len(), 1, "{err}");
        assert!(
            lines[0].contains("not valid UTF-8") && lines[0].contains("ignored"),
            "{}",
            lines[0]
        );
        assert!(
            !all.contains("secretdir"),
            "the value is never printed: {all}"
        );
        assert!(!out.contains("UTF-8"), "nothing on stdout: {out}");
    }

    #[test]
    fn a_non_utf8_new_value_is_ignored_and_reported_by_name_only() {
        let (out, err) = text(&run_os(&[
            ("INFERENCE_KIT_MODEL_DIR", bad()),
            ("AI_KIT_MODEL_DIR", SENTINEL.into()),
        ]));
        let all = format!("{out}{err}");
        assert!(all.contains(DEFAULT), "{all}");
        let lines: Vec<&str> = err
            .lines()
            .filter(|l| l.contains("INFERENCE_KIT_MODEL_DIR"))
            .collect();
        assert_eq!(lines.len(), 1, "{err}");
        assert!(lines[0].contains("not valid UTF-8"), "{}", lines[0]);
        assert!(!all.contains("secretdir"), "{all}");
        assert!(
            !all.contains(SENTINEL),
            "the old name is not read when the new one is set: {all}"
        );
    }
}
