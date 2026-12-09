// Centralized, pinned Rust toolchain image — bump here to move every stage at once.
// Build, test, and publish run inside this container so the Rust version stays
// decoupled from the Jenkins agent host. Pinned to latest stable as of 2026-06.
def RUST_IMAGE = 'rust:1.94'

// Run `body` on an agent with `label`, as an optional leg (see the comment above the legs).
//   - No agent picks the leg up (the Macs are moved around, so this is the common case): the stage is marked
//     UNSTABLE (yellow) but the BUILD stays SUCCESS, so the PR check stays green. Nothing was verified on that
//     OS, and the stage colour says so.
//   - The leg ran and failed, or ran past its cap: the build goes UNSTABLE. GitHub shows that as a failed
//     check, which is right: a real failure on a platform should be looked at. Publish still runs on main.
//   - `nodesByLabel` is not available on our controller, so "no agent" is detected by an inactivity timeout:
//     the build logs steadily while any leg runs, so 6 minutes of silence before the leg has started means
//     nothing is running it.
// Never use this for the linux legs: those are the gate.
def optionalLeg(String name, String label, int minutes, Closure body) {
  def started = false
  try {
    timeout(time: minutes, unit: 'MINUTES') {
      timeout(time: 6, unit: 'MINUTES', activity: true) {
        node(label) {
          started = true
          checkout scm
          body()
        }
      }
    }
  } catch (err) {
    if (started) {
      unstable("${name}: ${err.getMessage()}")
    } else {
      catchError(buildResult: 'SUCCESS', stageResult: 'UNSTABLE', message: "${name}: no '${label}' agent picked this up, leg skipped") {
        error("${name}: no '${label}' agent picked this up, leg skipped")
      }
    }
  }
}

pipeline {
  // Pinned (not `any`): Build & Test and Publish both run a docker { reuseNode true }
  // sub-agent, which reuses whatever node this top-level agent lands on. `agent any`
  // let that land on any idle executor, including win32/saturn — hosts with no docker
  // binary — which fails immediately with "docker: command not found" (reproduced on
  // saturn in build #2, 2026-08-30). Pin to linux-build so the container-based legs are
  // deterministic.
  agent { label 'linux-build' }

  environment {
    NEXUS_URL  = 'https://nexus.softsurve.com'
    // RELATIVE on purpose -- do not restore `"${WORKSPACE}/.cargo"`.
    // That interpolates ONCE against the top-level agent's workspace, but
    // docker stages bind-mount only their own workspace, and under
    // concurrency Jenkins allocates `<job>@2`. The baked path then names a
    // directory not mounted in the container, and cargo dies with
    // "Read-only file system (os error 30)". Root-caused on message-kit
    // PR-14 builds 3/4, 2026-09-12. Cargo resolves a relative CARGO_HOME
    // against cwd, and no step here uses `cd`. (CI hardening 2026-09-13)
    CARGO_HOME = '.cargo'
  }

  stages {

    stage('Pre-flight') {
      steps {
        script {
          def msg = sh(script: 'git log -1 --pretty=%B', returnStdout: true).trim()
          if (msg.contains('[skip ci]')) {
            currentBuild.result = 'NOT_BUILT'
            error('Commit contains [skip ci] — aborting.')
          }
        }
      }
    }

    stage('Build & Test') {
      parallel {

        stage('linux-amd64') {
          // Unchanged from the pre-matrix pipeline: pinned rust:1.94 container,
          // reuses the linux-build node this pipeline is now pinned to.
          agent { docker { image RUST_IMAGE; reuseNode true } }
          steps {
            sh '''
              rustup component add rustfmt clippy
              cargo fmt --check
              cargo clippy --all-targets -- -D warnings
              cargo test
              cargo build --release
              # Package gate: the published crate must contain only the allow-listed
              # files. Runs on every build so a regression is caught in the PR,
              # not at publish time.
              ./scripts/check-package.sh
            '''
          }
        }

        stage('linux-amd64 (features)') {
          // `default = []`, so the leg above compiles and tests only the core crate. Every provider adapter and
          // every Candle backend sits behind a feature and was never built, linted or tested by CI. This leg runs
          // them, in the same pinned container and with the same relative CARGO_HOME. It is a gate like the leg
          // above, not an optional leg.
          //   - provider-*, claude-proxy, conformance: tested against in-process mock servers (wiremock); no network,
          //     no key.
          //   - candle: the unit tests, the CLI tests and the tests/ targets. The `#[ignore]`d tests need model
          //     weights and stay out (they are run by hand, see tests/multimodal.rs).
          //   - NOT covered: `cuda` (needs nvcc and a GPU).
          // Its own target dir: this leg runs beside the legs above in one workspace (`reuseNode true`), and cargo
          // serialises two builds on one target dir with a lock, which would make the stages wait for each other.
          // (The same reason as the arm64 leg's `target-arm64`.)
          agent { docker { image RUST_IMAGE; reuseNode true } }
          steps {
            timeout(time: 30, unit: 'MINUTES') {
              sh '''
                rustup component add clippy
                export CARGO_TARGET_DIR="$PWD/target-features"
                # This leg is a fourth cargo tree on a node with three executors, and cargo defaults to one job
                # per core. Cap it so it cannot starve the legs beside it. Raise it if it becomes the slow leg.
                export CARGO_BUILD_JOBS=4
                # The provider tests talk to a mock server on 127.0.0.1. With a proxy in the environment, reqwest
                # sends that traffic to the proxy instead and the tests fail. Exempt loopback, and keep whatever
                # either spelling of the variable already held.
                export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}${no_proxy:+,$no_proxy}"
                export no_proxy="$NO_PROXY"

                PROVIDERS=provider-anthropic,provider-openai-compat,provider-gemini,claude-proxy,conformance
                cargo clippy --all-targets --features "$PROVIDERS" -- -D warnings
                cargo test --features "$PROVIDERS"

                cargo clippy --all-targets --features candle -- -D warnings
                cargo test --features candle
              '''
            }
          }
        }

        stage('linux-arm64 (cross-compile)') {
          // No native Linux arm64 agent exists yet. AI Kit has no ML-framework
          // native deps wired in today — Candle/TFLite/ONNX are all still
          // commented out in Cargo.toml (see Cargo.toml lines ~55-57) — so the
          // dependency graph is pure Rust + serde/tokio/blake3/memmap2, which
          // cross-compiles cleanly from the existing linux-build agent. Revisit
          // this leg (native arm64 agent, or drop cross-compilation) once a real
          // inference backend with native/GPU deps lands; that may no longer
          // cross-compile cleanly.
          //
          // Build-only: a cross-compiled aarch64 binary can't execute on this
          // amd64 host without an emulator (no qemu-user/binfmt assumed here),
          // so `cargo test` is not run for this leg.
          // `-u root` is required: this stage apt-get installs the aarch64
          // cross-toolchain, and without it apt fails with
          //   E: Could not open lock file /var/lib/apt/lists/lock (13: Permission denied)
          // The build then continues and dies later at the confusing
          // "failed to find tool aarch64-linux-gnu-gcc" -- the apt failure is
          // non-fatal, so the real cause is 200 lines earlier. `reuseNode` is
          // kept so this stage does not queue for a second executor.
          agent { docker { image RUST_IMAGE; args '-u root'; reuseNode true } }
          steps {
            sh '''
              rustup target add aarch64-unknown-linux-gnu
              # Both packages are required: gcc-aarch64-linux-gnu alone is not enough —
              # blake3's C NEON implementation (blake3_neon.c) needs the aarch64 cross
              # sysroot headers too, or cc-rs fails with "bits/wordsize.h: No such file".
              # Verified locally (rust:1.94) 2026-08-29: fails with only gcc-aarch64-linux-gnu,
              # succeeds with libc6-dev-arm64-cross added.
              apt-get update -qq && apt-get install -y -qq --no-install-recommends \
                gcc-aarch64-linux-gnu libc6-dev-arm64-cross
              # Isolate this leg's build directory. The stages in this `parallel`
              # block share ONE workspace (`reuseNode true`), and this leg runs as
              # root so it can apt-get. Sharing `target/` means it writes
              # root-owned files that a concurrently-running sibling stage then
              # cannot touch:
              #   error: failed to open: .../target/release/.cargo-lock
              #   Permission denied (os error 13)
              # A chown at the end of this stage does NOT fix that -- the sibling
              # hits the file while this stage is still running. Separate target
              # dirs remove the contention instead of racing it.
              # (CI hardening 2026-09-18)
              export CARGO_TARGET_DIR="$PWD/target-arm64"
              export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
              cargo build --release --target aarch64-unknown-linux-gnu

              # Hand the workspace back. This stage runs as root (it has to,
              # to apt-get) and `reuseNode true` means it shares the SAME
              # workspace as every other stage, which runs as the Jenkins
              # uid. Without this, cargo artifacts written here stay
              # root-owned and the next stage dies with
              #   error: failed to open: .../target/release/.cargo-lock
              #   Permission denied (os error 13)
              # `--reference` copies the workspace root's own ownership
              # rather than hardcoding a uid. (CI hardening 2026-09-18)
              chown -R --reference="$PWD" "$PWD"
            '''
          }
        }

        // The Windows and macOS legs run on agents this repo does not control (mars, terra), and
        // they come and go. They are verification, not a release gate, so they must never block
        // Publish. Two things used to:
        //   1. catchError defaults to buildResult FAILURE, and a declarative pipeline does not run
        //      later stages once the build is FAILURE -- so one failing leg skipped Publish.
        //   2. A stage-level `agent { label 'darwin && arm64' }` waits for an agent with no limit, so an
        //      offline Mac agent hung the whole build (and the PR check) until someone cancelled it.
        // optionalLeg() fixes both: a leg that cannot get an agent is abandoned (yellow stage, build still
        // green); a leg that runs and fails makes the build UNSTABLE and Publish still runs. A leg that takes too
        // long is stopped. Publish still runs on main, and the unstable result stays visible.
        stage('windows-amd64') {
          steps {
            script {
              optionalLeg('windows-amd64', 'win32', 40) {
                bat '''
                  rustup component add rustfmt clippy
                  cargo fmt --check || exit /b 1
                  cargo clippy --all-targets -- -D warnings || exit /b 1
                  cargo test || exit /b 1
                  cargo build --release || exit /b 1
                '''
              }
            }
          }
        }

        stage('macos-arm64') {
          steps {
            script {
              optionalLeg('macos-arm64', 'darwin && arm64', 40) {
                sh '''
                  rustup component add rustfmt clippy
                  cargo fmt --check
                  cargo clippy --all-targets -- -D warnings
                  cargo test
                  cargo build --release
                '''
              }
            }
          }
        }

      }
    }

    stage('Publish') {
      when { branch 'main' }
      agent { docker { image RUST_IMAGE; reuseNode true } }
      steps {
        withCredentials([
          usernamePassword(
            credentialsId: 'nexus-credentials',
            usernameVariable: 'NEXUS_USER',
            passwordVariable: 'NEXUS_PASS'
          ),
          usernamePassword(
            credentialsId: 'github-token',
            usernameVariable: 'GIT_USER',
            passwordVariable: 'GIT_TOKEN'
          )
        ]) {
          sh '''
            git config user.email "ci@softsurve.com"
            git config user.name  "Sol CI"

            set -eu

            origin=$(git config --get remote.origin.url)
            path=$(printf '%s' "$origin" | sed -E 's#(git@github.com:|https://github.com/)##; s#[.]git$##')
            remote="https://${GIT_USER}:${GIT_TOKEN}@github.com/${path}.git"

            # Tags are the version source of truth — bump the patch above the latest vX.Y.Z.
            git fetch --tags --quiet "$remote" || true
            latest=$(git tag -l 'v*.*.*' | sort -V | tail -1)
            if [ -z "$latest" ]; then
              next="0.1.0"
            else
              v=${latest#v}; maj=${v%%.*}; rest=${v#*.}; min=${rest%%.*}; pat=${rest##*.}
              next="${maj}.${min}.$((pat + 1))"
            fi
            echo "Publishing ${path} v${next}"

            # Set the crate version for this publish (ephemeral; tags stay the source of truth).
            if [ -f Cargo.toml ]; then
              sed -i 's/^version = ".*"/version = "'"$next"'"/' Cargo.toml
            fi

            # Cargo registry auth.
            # Registry auth lives in a throwaway CARGO_HOME OUTSIDE the workspace
            # (the container's own filesystem, gone with the container), so it can
            # never be part of the packaged tree. The workspace-relative CARGO_HOME
            # set in `environment` above is for the build stages only.
            CARGO_HOME="$(mktemp -d)"
            export CARGO_HOME
            trap 'rm -rf "$CARGO_HOME"' EXIT
            cat >> "$CARGO_HOME/config.toml" <<EOF
[registries.lockamy]
index = "sparse+${NEXUS_URL}/repository/cargo-group/"

[registries.lockamy-hosted]
index = "sparse+${NEXUS_URL}/repository/cargo-hosted/"

[registry]
default = "lockamy"
EOF
            # Nexus speaks HTTP Basic; cargo sends the token verbatim as the Authorization header,
            # so the token must be "Basic <base64(user:pass)>" — not a bare user:pass.
            BASIC="Basic $(printf '%s:%s' "${NEXUS_USER}" "${NEXUS_PASS}" | base64 -w0)"
            printf '[registries.lockamy]\ntoken = "%s"\n[registries.lockamy-hosted]\ntoken = "%s"\n' \
              "${BASIC}" "${BASIC}" >> "$CARGO_HOME/credentials.toml"
            chmod 0600 "$CARGO_HOME/credentials.toml"

            # --allow-dirty stays only because the version bump above edits Cargo.toml
            # (and the build creates Cargo.lock). Refuse to publish if anything else is
            # dirty or untracked, then run the package gate. Names only are printed.
            unexpected=$(git status --porcelain --untracked-files=all | grep -v -E '^( M|[?][?]) Cargo[.](toml|lock)$' || true)
            if [ -n "$unexpected" ]; then
              echo "Refusing to publish: unexpected files in the workspace:"
              printf '%s\n' "$unexpected" | cut -c4-
              exit 1
            fi
            ./scripts/check-package.sh

            # Publish (allow-dirty: the version was just set in-tree).
            # Idempotent: a version already present on Nexus is treated as success,
            # so re-running a build that already published doesn't fail the pipeline.
            set +e
            pub_out=$(cargo publish --registry lockamy-hosted --allow-dirty 2>&1)   # resolve via group (default), publish to hosted
            pub_rc=$?
            set -e
            printf '%s\n' "$pub_out"
            if [ "$pub_rc" -ne 0 ]; then
              if printf '%s' "$pub_out" | grep -qiE 'already (exists|uploaded)|already been uploaded|version .* is already'; then
                echo "v${next} already published — treating as success (idempotent)."
              else
                exit "$pub_rc"
              fi
            fi

            # Record the release as a tag and push it back to origin (skip if it already exists).
            if git rev-parse -q --verify "refs/tags/v${next}" >/dev/null; then
              echo "Tag v${next} already exists locally — skipping tag."
            else
              git tag "v${next}"
              git push "$remote" "v${next}" || echo "Tag push skipped (already on origin)."
            fi
          '''
        }
      }
    }

  }
  post {
    success { echo 'ai-kit pipeline succeeded' }
    failure { echo 'Pipeline failed.' }
    always  { cleanWs() }
  }
}
