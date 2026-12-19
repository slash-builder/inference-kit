//! BenixOS Inference Kit service binary (`benixos.inference/1`, line 0.2 row 10).
//!
//! Invoked by `benix serve` with `BENIX_ENDPOINT_FD=3`. Moves descriptor 3 onto stdin/stdout and
//! closes descriptor 3 (`3<&-`) via `/bin/sh` without `unsafe`, then serves the `benix-runtime`
//! v1 framed Kit service protocol until `shutdown` or peer close.
#![forbid(unsafe_code)]

use std::io;

use inference_kit::kit_service::{serve_stream, InferenceKitService};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--serve-stdio") {
        eprintln!("benixos-inference: serving benixos.inference/1");
        let mut stdin = io::stdin().lock();
        let mut stdout = io::stdout().lock();
        let mut svc = InferenceKitService::new();
        match serve_stream(&mut stdin, &mut stdout, &mut svc) {
            Ok(()) => eprintln!("benixos-inference: stopped cleanly"),
            Err(e) => {
                eprintln!("benixos-inference: endpoint error: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    reexec_from_fd3();
}

#[cfg(unix)]
fn reexec_from_fd3() -> ! {
    use std::os::unix::process::CommandExt;

    if std::env::var("BENIX_ENDPOINT_FD").as_deref() != Ok("3") {
        eprintln!("benixos-inference: expected BENIX_ENDPOINT_FD=3 (or --serve-stdio)");
        std::process::exit(2);
    }

    let me = std::env::current_exe().unwrap_or_else(|e| {
        eprintln!("benixos-inference: cannot locate own executable: {e}");
        std::process::exit(70);
    });
    let err = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg("exec \"$0\" --serve-stdio <&3 >&3 3<&-")
        .arg(&me)
        .exec();
    eprintln!("benixos-inference: exec failed: {err}");
    std::process::exit(70);
}

#[cfg(not(unix))]
fn reexec_from_fd3() -> ! {
    eprintln!("benixos-inference: BENIX_ENDPOINT_FD=3 requires Unix; pass --serve-stdio");
    std::process::exit(2);
}
