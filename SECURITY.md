# Security policy

## Reporting a vulnerability

**Do not open a public issue for a vulnerability.** Report it privately, by either of these:

1. **GitHub private vulnerability reporting:** use the "Report a vulnerability" button on the [Security tab of this repository](https://github.com/slash-builder/inference-kit/security/advisories/new). Only the maintainer and you see the report.
2. **Email:** security@slashbuilder.com, for when GitHub's form is not an option for you.

Please include:

* what you found and where (file, function or page);
* the commit of `main` you looked at (`git rev-parse HEAD`) and your operating system;
* the cargo features you built with;
* steps to reproduce it, or a short proof of concept;
* what you think the impact is, and whether anyone else knows.

Do not send real API keys or private prompts; use placeholders.

## What to expect

You get an **acknowledgement within 7 days**, from a person. Nothing else is promised: this project has one maintainer, no paid support and no fixed fix time. If the report is valid, the reply says what happens next; if it is not, it says why.

## Supported versions

This project is pre-1.0. **Only the latest release and the latest commit of `main` are supported.** Older versions get no fixes; update to the latest release.

## Scope

In scope: the code and the documentation in **this repository**. Of particular interest, because they are the point of the crate:

* the privacy gate and the egress policy: content that reaches a cloud tier, or a request that leaves the machine, when the caller did not allow it;
* credential handling: a secret that reaches a log, an error message, a `Debug` output or a file;
* the spend ledger: a way to spend past a budget;
* model-file verification: a model that loads although its BLAKE3 hash does not match its catalog entry;
* the provider adapters: an unbounded read of a reply, or a request sent to a different host than the one that was classified;
* the command-line binary (apart from the two opt-in flags named below).

Out of scope by design (documented, opt-in, run by the person who passes the flag): the command-line binary's `route --verify exec`, which **runs model-written Python with no sandbox**, and its `--cloud-cmd`, which **runs a shell command** of the caller's choosing. Both are for a developer's own machine and are described in the CLI help; running either on untrusted input is the caller's decision.

Out of scope: the model weights and the services you point the crate at (Hugging Face, Anthropic, Google, Ollama, llama.cpp and so on), third-party crates and their advisories (report those upstream; `cargo-deny` runs in CI), the `cuda` feature's driver and toolkit, and GitHub and Rust themselves. If you are not sure where something belongs, report it here, privately.
