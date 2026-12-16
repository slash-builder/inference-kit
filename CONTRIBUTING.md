# Contributing to Inference Kit

Thanks for your interest. Contributions are welcome: bug reports, feature requests, documentation improvements and code patches.

## Quick reference

| Item | Value |
|---|---|
| Licence | Apache-2.0 |
| Sign-off | `git commit -s` (Developer Certificate of Origin) |
| Required approver | A code owner: see [`.github/CODEOWNERS`](.github/CODEOWNERS) |
| CI | GitHub Actions, on every pull request |
| Conduct | [Contributor Covenant 2.1](CODE_OF_CONDUCT.md); reports to `conduct@slashbuilder.com` |
| Security | [SECURITY.md](SECURITY.md); never a public issue |

## Before you start

Open an issue first for substantial design changes: new public API surfaces, breaking changes, new dependencies, a new provider adapter or any new path by which content can leave the machine. Small changes (typos, doc fixes, small bug fixes) can go straight to a pull request.

### Kit-specific invariants

These are load-bearing and warrant an issue-first discussion:

- **Private by default, fail closed.** Through the router (`EgressRouter`, `HybridInferenceService`, `MultiHybridService`) a request is private unless the caller says it may be shared; private content never reaches a cloud tier, not first, not as an escalation and not as a fallback after a local error. An unknown value is refused, not allowed.
- **Nothing leaves the machine unless it is opted in.** `default = []`; every cloud feature is off by default and inert without an explicit credential. The egress policy and the privacy gate apply through `EgressRouter` / `run_chain`; `ClaudeProxyInferenceService` and a direct `ProviderAdapter::call` bypass them, and a change must not make that bypass wider or hide it.
- **No weights over the network at runtime.** The only download is the developer script `scripts/fetch-model.sh`; no backend fetches anything.
- **Models are verified.** Every model file is BLAKE3-checked against its catalog entry on load, and the licence guard refuses a model that is not known to permit commercial use unless the caller opts in.
- **Credentials are never in an error, a log line or a `Debug` output.**
- **`InferenceService` is the frozen core trait.** New request kinds go through `RequestService`.

## Local development

```sh
cargo build
cargo test
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

The provider adapters and the Candle backends are behind cargo features, and the default build does not compile them. Run the same three commands for each set CI uses:

```sh
PROVIDERS=provider-anthropic,provider-openai-compat,provider-gemini,claude-proxy,conformance
cargo clippy --all-targets --features "$PROVIDERS" -- -D warnings
cargo test --features "$PROVIDERS"

cargo clippy --all-targets --features candle -- -D warnings
cargo test --features candle
```

The `cuda` feature needs the CUDA toolkit and an NVIDIA GPU; CI does not build it. Tests marked `#[ignore]` need model weights (see `scripts/fetch-model.sh` and `tests/multimodal.rs`) and are run by hand.

Requires Rust 1.89 or newer (the declared `rust-version`, checked in CI). The exception is the `candle` feature, which needs Rust 1.94 or newer on x86-64, and `RUSTFLAGS="-C target-feature=+fp16"` on aarch64 Linux (see the README).

## Code style

- `cargo fmt --all` must produce no diff.
- `cargo clippy --all-targets -- -D warnings` must pass with zero warnings, with each feature set above.
- Public items are documented, and `cargo doc` runs with warnings denied.
- A change that touches the privacy gate, the egress policy, credentials or the spend ledger needs a test that fails without it.

## Continuous integration

Every pull request runs formatting, clippy and rustdoc with each feature set, tests on Linux (x86-64 and arm64), macOS and Windows, the minimum-supported-Rust check, a package-contents check, `cargo-deny` (advisories, licences, sources), `cargo-semver-checks` (once the crate is published), a hygiene check, and a DCO check.

## Pull request process

1. Fork the repository and create a branch from `main`.
2. Make your changes and sign off each commit with `git commit -s`.
3. Run the commands above and confirm they pass.
4. Open a pull request against `main` and address review feedback. A code owner must approve before merge.
5. The maintainer merges.

## Sign your commits (DCO)

This project uses the [Developer Certificate of Origin 1.1](https://developercertificate.org/).
By adding a `Signed-off-by` line you certify that you wrote the change or have the right to submit it
under the project's licence (Apache-2.0).

```sh
git commit -s -m "your message"      # adds: Signed-off-by: Your Name <you@example.com>
git rebase --signoff main            # add the line to commits you already made
```

Use your real name and a working email address. A check on every pull request fails if any
non-merge commit is missing the line.

Under section 5 of the Apache License 2.0, a contribution you submit is licensed under the same
terms as the project unless you state otherwise. There is no separate contributor agreement.

## Code of Conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). Be kind, assume good intent, and report problems to **conduct@slashbuilder.com**.

## About

Inference Kit is part of the **SlashBuilder Kit ecosystem**. See the [README](README.md) for the project overview.
