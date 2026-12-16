//! The command-line binary reads `INFERENCE_KIT_MODEL_DIR` (and the old `AI_KIT_MODEL_DIR` as a fallback) and, when it uses the old
//! name, prints one line to stderr naming the old variable and never its value. The library prints nothing.
#![cfg(feature = "candle")]

use std::process::{Command, Output};

const SENTINEL: &str = "/nonexistent-ik-sentinel-dir";

fn run(env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_inference-kit"));
    c.arg("cache-stats");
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
