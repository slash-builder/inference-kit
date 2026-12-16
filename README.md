# Inference Kit

**Local-first inference orchestration: a model registry, routing with a fail-closed privacy gate, egress control and a spend ledger, with optional Candle backends and cloud provider adapters.**

Inference Kit gives an application one inference API over local models and, only when you opt in, cloud providers. The default build is local-only and sends nothing anywhere. Models are immutable, hash-verified resources. When you opt in to a cloud provider, the privacy gate, the egress policy and the spend ledger apply to calls made through `EgressRouter` (or `run_chain`); see "Cloud features and data egress" for what bypasses them.

## Package and library names

| What | Name |
|---|---|
| Cargo package | `slashbuilder-inference-kit` |
| Library (`use ...`) | `inference_kit` |
| Command-line binary | `inference-kit` |
| Error type | `InferenceKitError` |
| Environment variables | `INFERENCE_KIT_*` |

Version 0.2.0 is the first public release. The crate was developed privately under the name "AI Kit" (package `ai-kit`, library `ai_kit`, binary `ai-kit-cli`) before it was published. Two older names are still honoured so that existing code and deployments keep working:

- The error type was `AiKitError`. It is now `InferenceKitError`; `AiKitError` remains as a **deprecated type alias** of the same type (`pub type AiKitError = InferenceKitError`), so a `use`, a pattern, an `impl` or a signature that names it still compiles, with a deprecation warning. It will be removed in a later release.
- The environment variables were `AI_KIT_*`. Each is now `INFERENCE_KIT_*`. **The new name wins:** if it is set (even to an empty string) its value is used and the old name is not read. If only the old name is set it is still honoured. The two are never combined. The library never prints anything about this; the `inference-kit` binary prints one line to stderr, the first time it uses an old name, that names the old variable and never its value. Library users get the same information from `inference_kit::env::lookup`.

None of these variables holds a secret (they are directories, URLs, model ids and numbers). API keys are not read from `INFERENCE_KIT_*` or `AI_KIT_*`: see "Cloud features and data egress".

| Old name | New name | Used by | Secret |
|---|---|---|---|
| `AI_KIT_DEVICE` | `INFERENCE_KIT_DEVICE` | CLI and tests: `cpu`, `cuda`, `cuda:N` or `auto` | no |
| `AI_KIT_MODEL_DIR` | `INFERENCE_KIT_MODEL_DIR` | CLI: directory holding `catalog.yaml` (default `./dev-models`); tests | no |
| `AI_KIT_TEST_MODEL` | `INFERENCE_KIT_TEST_MODEL` | `#[ignore]`d tests: model id | no |
| `AI_KIT_MM_CATALOG` | `INFERENCE_KIT_MM_CATALOG` | `#[ignore]`d multimodal tests: catalog path | no |
| `AI_KIT_ZIMAGE_NATIVE` | `INFERENCE_KIT_ZIMAGE_NATIVE` | `#[ignore]`d Z-Image test: snapshot directory | no |
| `AI_KIT_ZIMAGE_GGUF` | `INFERENCE_KIT_ZIMAGE_GGUF` | `#[ignore]`d Z-Image test: GGUF file | no |
| `AI_KIT_ZIMAGE_REF` | `INFERENCE_KIT_ZIMAGE_REF` | `#[ignore]`d Z-Image test: reference dump directory | no |
| `AI_KIT_OLLAMA_MODEL` | `INFERENCE_KIT_OLLAMA_MODEL` | `#[ignore]`d live Ollama tests: model id | no |
| `AI_KIT_OLLAMA_URL` | `INFERENCE_KIT_OLLAMA_URL` | `#[ignore]`d live Ollama tests: base URL | no |
| `AI_KIT_OLLAMA_CTX` | `INFERENCE_KIT_OLLAMA_CTX` | `#[ignore]`d live Ollama tests: context tokens | no |
| `AI_KIT_LIVE_URL` | `INFERENCE_KIT_LIVE_URL` | `#[ignore]`d live llama.cpp test: base URL | no |
| `AI_KIT_LIVE_MODEL` | `INFERENCE_KIT_LIVE_MODEL` | `#[ignore]`d live llama.cpp test: model id | no |
| `AI_KIT_LIVE_CTX` | `INFERENCE_KIT_LIVE_CTX` | `#[ignore]`d live llama.cpp test: context tokens | no |
| `AI_KIT_LIVE_EXPECT` | `INFERENCE_KIT_LIVE_EXPECT` | `#[ignore]`d live llama.cpp test: `fits` or `failed` | no |

## Status

**Pre-1.0.** The API is still moving; read `CHANGELOG.md` before upgrading.

- Core trait definition and model registry (YAML catalog loading, BLAKE3-verified files)
- Candle integration, **local dev POC** (see "Local Dev Inference (POC)" below)
- NVIDIA GPU (CUDA) support for the Candle backend: opt-in `cuda` feature, **POC** (see "GPU (CUDA) — POC" below)
- Egress policy, credential sources, spend ledger and provider adapters: **opt-in cloud features** (see "Cloud features and data egress" below)
- Not yet: message transport and storage integration

## Cargo features

`default = []`: the default build is the core crate only, and compiles no model backend and no network client.

| Feature | What it adds |
|---|---|
| `candle` | Candle backends for text, image and embedding requests (CPU). Umbrella for `text`, `image`, `embedding` |
| `cuda` | NVIDIA GPU for the Candle backends; needs a CUDA toolkit at build time |
| `provider-anthropic`, `provider-gemini`, `provider-openai-compat` | Provider adapters (cloud APIs, or any local OpenAI-compatible server such as Ollama or llama.cpp) |
| `claude-proxy` | `ClaudeProxyInferenceService`: proxies `infer()` to Anthropic's Messages API (experimental) |
| `conformance` | The provider conformance suite, for adapters written outside this crate |

**Toolchain notes for the `candle` feature.** The crate's minimum supported Rust version (1.89) covers the default build and the provider features. The `candle` feature builds on that version on aarch64 (for example Apple silicon), but **on x86-64 it needs Rust 1.94 or newer**: `candle-core` 0.11.1 calls `core::arch::x86_64::__cpuid_count` without an `unsafe` block, which earlier compilers reject (tested: 1.89 to 1.93 fail, 1.94.1 builds). On **aarch64 Linux**, `gemm-f16` 0.19.0 (a Candle dependency) needs the fp16 CPU feature enabled at build time, or compilation stops with `instruction requires: fullfp16`: build with `RUSTFLAGS="-C target-feature=+fp16"` (the CPU must support it at run time; Apple silicon already does). Both are upstream issues; CI works around them as above.

## Design Principles

1. **Models are immutable resources**: referenced by catalog entry and verified by BLAKE3 hash on load.
2. **No weights over the network at runtime**: the only download is the developer script `scripts/fetch-model.sh`.
3. **Trait-based API**: callers see `InferenceService`, never a framework type.
4. **KV cache isolation**: per session, never reused across callers.
5. **Private by default** in the router: through `EgressRouter`, `HybridInferenceService` and `MultiHybridService`, content never reaches a cloud tier unless the caller marks it shareable.
6. **Inference only**: no training, fine-tuning or backpropagation.

## Quick Start

```rust
use inference_kit::{InferenceService, InferenceParams};

let service: Box<dyn InferenceService> = todo!(); // Bind to Candle/TFLite

let params = InferenceParams {
    model_id: "llama2-7b".to_string(),
    prompt: "Summarize this: [...]".to_string(),
    temperature: 0.7,
    top_p: 0.95,
    max_tokens: 200,
    session_id: None,
    preferred_quantization: None,
    request_id: None,
};

let response = service.infer(params).await?;
println!("Completion: {}", response.completion);
```

## Local Dev Inference (POC)

**This is a deliberate, documented exception to "no weights over the network".**
A production deployment ships signed models with its image and never fetches
them at runtime. For local development — testing the trait, the registry,
the cache, and a real inference backend without a model store — `--features
candle` adds a `CandleInferenceService` backend, and `scripts/fetch-model.sh`
downloads a small quantized model from Hugging Face onto your dev machine. That
download only ever happens when you run the script, is gitignored (`dev-models/`),
and is never part of a library build or a runtime path.

```bash
./scripts/fetch-model.sh         # downloads TinyLlama-1.1B-Chat (GGUF, ~700MB) into dev-models/
cargo build --features candle
cargo run --features candle --bin inference-kit -- infer \
    --model tinyllama --prompt "What is the capital of France?"
```

Without `--features candle`, `inference-kit infer` still builds and runs — it
exits with a message telling you to rebuild with the feature, rather than
failing to compile. `inference-kit hash <path>` and `cache-stats` work either way.

**Known POC limitations:** each `infer()`
call runs a fresh generation — there's no cross-call transformer KV-cache
reuse at the Candle level (`KvCacheManager` still tracks session bookkeeping/
TTL, just not real tensor state); CPU-only, no CUDA/Metal; single small model,
not the full model catalog / quantization-fallback story described below.

## GPU (CUDA) — POC

The Candle backend runs on an NVIDIA GPU behind the opt-in `cuda` feature. Nothing changes without it: the default build, CI and `--features candle` stay CPU-only.

```bash
# One-time, only if the machine has just the NVIDIA driver (no CUDA toolkit, no root):
./scripts/cuda-userspace-toolkit.sh            # assembles nvcc + cuBLAS/cuRAND/NVRTC from pip wheels
source ~/.local/cuda-13.2-pip/env.sh           # (skip both lines if `nvcc` is already on your PATH)

cargo build --release --features cuda          # ~6 min first time (compiles Candle's CUDA kernels)
./target/release/inference-kit devices            # cpu, cuda:0 NVIDIA GeForce RTX 3060, 11.6/12.5 GB free
./target/release/inference-kit infer --model tinyllama --prompt "Say hello" --device cuda
./target/release/inference-kit bench --model tinyllama --prompt-file p.txt --device cuda --max-tokens 64
```

`--device` (or `INFERENCE_KIT_DEVICE`) takes `cpu` (default), `cuda`, `cuda:N` or `auto`. In code:
`CandleInferenceService::with_device(catalog, DevicePreference::Cuda(0))`; `device_of(model_id)` says where a loaded model is running.

**It fails hard, it does not fall back.** An explicit `cuda`/`cuda:N` that is missing, or not compiled in, makes
`load_model` return an error that says what to fix. A model that does not fit in the GPU's *free* memory (file size + 15%,
at least 384 MB, and never below the catalog's `vram_required_mb`) returns `InferenceOom` **before the file is read**; there is no spill
to the CPU and no smaller quantisation (by design: fail hard on OOM). Only `auto` chooses (CUDA 0 if usable, else CPU), and the
choice stays visible through `device_of`.

**Measured** (RTX 3060 12 GB, Ryzen 5 2400G, Llama-3.2-3B Q4_K_M, greedy, model loaded once and warmed up; `inference-kit bench`):

| | CPU (`--device cpu`) | GPU (`--device cuda`) | llama.cpp on the same GPU (Ollama) |
|---|---|---|---|
| prompt processing, 244 tokens | 3 tok/s | **1,630 tok/s** | |
| prompt processing, 1,531 tokens | ~3 tok/s | **1,345 tok/s** | ~4,300 tok/s |
| decode, short context | 2.3 tok/s | **89 tok/s** | ~108 tok/s |
| decode, 1,531-token context | | **43 tok/s** | ~100 tok/s |
| model load (read + hash + parse + upload) | 6.5 s | 5 s | |

So about 40x faster decoding and 500x faster prompt processing than the CPU, and 80-85% of llama.cpp's decode speed at short context, falling to 30-45% at 1.5k tokens of context.
The very first request on a machine also pays a one-time kernel JIT (~12 s here); the driver caches it on disk afterwards.

**Why it is slower than llama.cpp** (measured with a standalone benchmark against Candle 0.9.2, same model and GPU): the gap is small for a short
prompt and grows with context, because `quantized_llama` (a) appends to the KV cache with `Tensor::cat` every token, copying the whole cache, and
(b) expands the grouped K/V heads with `repeat_kv`, in F32, with no fused attention. Those two cost about 2 ms per token at 128 tokens of context and 12 ms at
1,531, which is most of the slowdown from 94 to 41 tok/s; llama.cpp's decode barely moves (110 to ~100 tok/s). Prompt processing falls with length for
the same reason (the attention scores are materialised and the weights are dequantised to f16 for cuBLAS). Sampling with `top_p` (what `ask` uses) copies and sorts all
128,256 logits on the CPU every token and roughly halves decode speed at short context; greedy decoding does not. Fixing these means changing the vendored model code, not Candle's CUDA kernels.

**What changed in the backend to make this sensible.** The CPU POC rebuilt the whole model from raw bytes on every `infer()`;
on a GPU that would re-upload the weights to VRAM per request. The weights are now built once at `load_model` and reused, one
request at a time per model. Candle clears its KV cache whenever a forward pass starts at position 0, which every request does;
`tests/candle_device.rs` runs request A, B, A on one loaded model and checks A is unchanged and B equals a fresh service's answer, on both CPU and GPU.
`load_model` is also now idempotent (a second call is a no-op instead of a second copy in VRAM).

**Still not done** (read before relying on it):
- One GPU, one model at a time per device: there is no accounting of VRAM across several loaded models, so loading a second can fail with `InferenceOom`.
- Requests for one model are serialised; there is no batching and no GPU test in CI (CI runners have no GPU), so the feature is lint-checked on a dev box only.
- Still the POC's `quantized_llama` loader, so only plain-Llama GGUF models load (not Qwen3.5+, Gemma 4, Mistral 3). GPU support does not change that.
- A finished request's key/value tensors stay in VRAM until the next request overwrites them. Needs a security review before this serves more than one principal (invariant: KV isolation per session).
- The CPU POC's other limits remain: one chat template ("zephyr"), end-of-sequence looked up as `</s>`, fixed sampler seed.

## Hybrid local/cloud routing — POC

`HybridInferenceService` (`src/hybrid.rs`) wraps a local `InferenceService` and an optional cloud one behind a `Router`. It is the *mechanism* for a
"local-first with cloud fallback; never cloud-first" policy. Cloud use is opt-in and the Claude proxy is experimental,
so this is a dev POC: nothing talks to a network from this module, the cloud side is optional, and the safe behaviour is the default.

**Rules, in order.** (1) *Privacy gate, fail closed:* a request is `Private` unless the caller says `Shareable`; private content never reaches the cloud, not first,
not as an escalation, not as a fallback after a local error. (2) *Capability:* raster images are not text-in/text-out, so the router `Delegate`s them (Inference Kit has no image
capability); SVG is text and routes like code. (3) *Fit:* a prompt longer than the local context goes to the cloud if allowed. (4) *Policy:* a per-task-class table says which
tier goes first and whether to **cascade**: run locally, check the answer with a `Verifier` (`Json`, `NonEmpty`, or your own: run the tests, check the length), and pay for the
cloud only if the check fails. The plain `infer()` path has no hints, so it is local-only.

```bash
inference-kit route --explain --batch requests.jsonl --cloud-cmd x --policy policy.yaml       # decisions only, loads nothing
inference-kit route --batch requests.jsonl --device cuda --cloud-cmd 'claude -p --model haiku ...'   # run (cloud = any command reading stdin; dev only)
```

**What it bought, measured** (76 tasks, real recorded outcomes for three local and three Claude tiers, replayed under each policy; the study itself is not published):

| local tier | all local | all Claude | tasks marked private, cascade with cheap verifiers | same, with tests as verifier |
|---|---|---|---|---|
| 3B (the only model Candle loads) | 71% | 99% (76 cloud calls) | 84% (10 calls) | 91% (15 calls; 25 with a class table) |
| 12B | 95% | 99% | **97% (2 calls)** | 99% (3 calls) |

With the 3B tier the router matters a great deal (code 2/10, hard code 1/6, usable SVG 0/3 locally); with a 12B-class tier almost everything stays local and the cloud is a safety net for ~3% of work.
Marking household data private costs the 3B tier 8 points of accuracy and the 12B tier almost none. A cascade only catches *detectable* failures: a JSON check cannot see a wrong label.

**Known limits.** The classifier is a few keyword rules (81/82 on the study prompts, which it was written against, so optimistic). Verifiers check constraints, not quality. Cloud use is counted in calls and tokens, not priced.
No audit wiring yet (`RouteTrace` carries the data). Raster images are only *delegated*; there is no image service.

## Any kind of request — multimodal (POC)

`InferenceService` stays text-in/text-out and frozen. Next to it, `src/modality.rs` defines a general contract: a `Request` / `Output` envelope for **five request kinds**
(`RequestKind`: text generation, image generation, image understanding, embeddings, speech-to-text), a `RequestService` trait ("I can do these kinds; give me a request"), and `TextService`
to lift any existing text backend into it. `MultiHybridService` (`src/routed.rs`) routes any of them across a local and a cloud tier by **which tier has the kind**,
then by the same privacy, fit and policy rules as the text router. `RequestKind`, `Request`, `Output` and `TaskClass` are `#[non_exhaustive]`: a kind added later is a compile-time prompt, not a silent default.

"Ready for any kind of request" means: every kind is representable and validated; a request nobody can serve gets a typed `UnsupportedKind` with the reason (never a
wrong-kind-of-model answer); a request only the cloud could serve, with private content, is `RequiresShareable` rather than leaked; an out-of-memory error stays an `InferenceOom` all the way out
(`InferenceKitError::to_inference_error_code()` gives the wire code; the old `to_error_code()` is deprecated because its numbers collide with the fabric error space).

**Grants and re-typing.** `RoutedRequest::with_granted(&[kinds])` carries the verdict the Message Kit boundary reached (Score Kit grants): a kind that was not granted is refused with `CapabilityDenied`
before anything runs. Treating free text that is really a picture request ("paint me a watercolor of a lighthouse") as an image request is **opt-in** (`MultiHybridService::with_retyping()`), and
never happens when image generation is not in the granted set, so a text-only caller cannot get image generation by phrasing. The CLI is a trusted in-process caller and enables it (`--no-retype` to turn off).

| request kind | contract | local backend today | cloud tier today |
|---|---|---|---|
| text generation | yes | Candle, plain-Llama GGUF (CPU/CUDA) | Claude (dev adapter; proxy unruled) |
| **image generation** | yes | **Candle: `z_image` (Z-Image-Turbo, Apache-2.0, the default) and `sd_turbo` (development only)** | none (Claude cannot make raster images) |
| **embeddings** | yes | **Candle BERT, e.g. all-MiniLM-L6-v2 (384-d)** | none, by design (household files are private by default) |
| image understanding | yes | none | none wired (a Claude backend could declare it) |
| speech-to-text | yes | none | none |

**Cargo features.** `candle` is the umbrella and means what it always did. To leave kinds out: `text`, `image` and `embedding` (each on top of `candle-base`, the shared device/VRAM/verification code); `cuda` implies `candle`.

```bash
inference-kit imagine --catalog catalog.yaml --prompt "a watercolor of a misty cottage" --seed 7 --out cottage.png --device cuda   # no --model: the catalog's default
inference-kit embed   --catalog catalog.yaml --model minilm --query "who is the vet?" --text "Trash is Tuesday" --text "The vet is Dr. Okafor"
inference-kit route   --catalog catalog.yaml --batch mixed.jsonl --local-model llama32-3b --image-model default --embed-model minilm --device cuda --cloud-cmd '...'
```
`route --batch` lines take `"kind": "text_generation" | "image_generation" | "embedding" | "speech_to_text" | "image_understanding"`. `--explain` shows every decision without loading a model.

**Multi-file models.** An image model is several files, so a catalog entry has a `files:` list and `metadata.custom.kind`; **every file is BLAKE3-verified** on load, and the VRAM check counts all of them (or uses `custom.vram_peak_mb`, the measured peak, for a model that streams its weights).

**The default image model, and the licence guard.** `ModelRegistry::default_for(kind, allow_noncommercial)` picks the model for a kind when the caller names none: a `custom.default: "true"` entry wins, otherwise the first by id.
A model that is not known to permit commercial use is **never** chosen unless the caller passes `--allow-noncommercial`, so the development-only `sd-turbo` cannot silently become what a product ships.

The same rule applies to **every model named on the command line**: `infer --model`, `bench --model`, `embed --model`, `imagine --model`, `route --local-model`, `--image-model` and `--embed-model` all go through one check before anything is loaded, and refuse with exit code 2 unless the model is known to permit commercial use or `--allow-noncommercial` is given. **This is a change:** a named model with any non-empty `custom.license` used to load; one with no `license` (such as the entry `scripts/fetch-model.sh` writes for a dev model) now needs `--allow-noncommercial` or `commercial_use: "true"` in its catalog entry.

"Known to permit" is decided from `custom.license` and the optional `custom.commercial_use`:

- A licence that **says non-commercial** is non-commercial, and no `commercial_use` value overrides it (a contradiction fails closed). That covers negated commerce or profit within a few words (`non-commercial`, `not for commercial use`, `don't use commercially`, `cannot be used for commercial purposes`, `commercial use prohibited / unauthorized / limited / needs permission`, `free for non-profit use`, `commercial=false`), the Creative Commons `NC` family, the same in German, French, Spanish, Italian and Portuguese (`nicht kommerziell`, `Uso comercial prohibido`, `Usage commercial interdit`, `Vietato uso commerciale`) and in Chinese, Japanese and Korean (`非商用`, `禁止商用`, `비상업`), and a research, academic, evaluation, personal, educational, trial, demo or hobby scope. A scope word only describes the release, and leaves a recognised permissive licence alone, when `preview` or `fork` directly follows it (`Apache-2.0 (research preview)`, `MIT personal fork`); `MIT evaluation version`, `MIT research` and `Apache-2.0 for personal use` are non-commercial. Explicit commercial wording (`commercial use permitted`, `no commercial restrictions`, `free for commercial use`) is read as an affirmation, never as a restriction, and outweighs a scope word, but it cannot undo a negation anywhere else in the string.
- A **recognised permissive** licence is commercial: MIT, MIT-0, Apache-2.0, BSD-2/3-Clause, 0BSD, ISC, CC0, Zlib, Unlicense, CC-BY (3.0, 4.0), in the usual spellings (`MIT License`, `Licensed under MIT`, `Apache License, Version 2.0`, `Apache-2.0-or-later`), and `OR`/`AND`/`/` combinations of them (`Apache-2.0 OR MIT`).
- **Everything else is `Unknown` and refused by default**, including a missing licence. That is deliberate for the GPL/LGPL/AGPL and other copyleft licences, MPL-2.0, CC-BY-SA, the OpenRAIL family (`openrail++`, `CreativeML OpenRAIL-M`) and every custom or community licence: they allow commercial use only under conditions this crate cannot judge. A catalog author who has read the terms sets `commercial_use: "true"` on the entry; `commercial_use: "false"` marks a model non-commercial whatever its name says.

In the library the default is unchanged: `ModelRegistry::check_licence(id, allow_noncommercial)` does the same check for a named id, and each Candle service (`CandleInferenceService`, `CandleImageService`, `CandleEmbeddingService`) has an opt-in `with_commercial_only()` that refuses such models at load. `commercial_only` is off unless you call it.

### Z-Image-Turbo (`architecture: z_image`)

A 6B diffusion transformer, a Qwen3-4B text encoder and a 16-channel VAE (Apache-2.0 on the model card; **licence review still open**). Candle 0.11 has the blocks but would need ~20 GB resident; this backend fits a 12 GB card by
(1) **streaming the text encoder one layer at a time** (`zimage_text.rs`), (2) keeping the Q4_K_M GGUF's K-quant tensors **quantized on the GPU** and dequantizing **one block at a time**, with the small dense bf16 tensors in host RAM, and (3) a **tiled VAE decode** above 768x768.
It follows the diffusers `ZImagePipeline` exactly, including that the caption's pad tokens are attended to (Candle's own `forward` masks them, which differs from diffusers by up to 28% per step; this backend has its own forward). A catalog entry has the GGUF as the main file and `text_encoder_0..2` (bf16 safetensors shards), `vae` and `tokenizer` as extra files; width and height must be multiples of 16; `guidance_scale` is ignored (Turbo).

**Measured** (RTX 3060 12 GB, weights loaded per request, 8-9 steps): 512x512 about 22 s with ~4.5 GB peak above idle; 768x448 about 24 s; 1024x1024 about 75 s with ~6.6 GB. Together with the 3B text model, the pair peaks at 9.4 GB of 11.6.
Checked against diffusers on the same GGUF: one step differs by 2-8%, which is bf16 rounding (an f32 control is as far from diffusers as bf16 is). Free-running images from the same noise are the same scene with different details.
`sd-turbo` for comparison: ~1.4 s per image, much lower quality. The whole sd-turbo stack (3B + `sd-turbo` + MiniLM) peaks about 9.8 GB above idle.

**Read before relying on it.**
- **Licence:** `stabilityai/sd-turbo` is under Stability AI's non-commercial research licence (development only, guarded above). Z-Image-Turbo and its GGUF conversion, the Qwen3 encoder and the VAE still need a licence review by whoever ships them.
- Weights load per request (most of the 22 s): no residency policy yet. One image per request; no img2img, inpainting, LoRA or batching. Attention is the plain matmul-softmax form, so activation memory grows quickly with size.
- Reproducibility: the seed fixes the starting noise on every device. Z-Image uses no per-step noise, so a seed reproduces an image exactly. `sd-turbo` also seeds its sampler noise on CUDA only; on the CPU only `steps = 1` is exactly reproducible.
- No audio or vision backend yet (the contract and the honest errors are in place). Output sanity checks (`OutputCheck::Sane`) catch blank or wrong-size images and malformed embeddings, not poor quality.
- The cloud tier for non-text kinds is empty; adding one is a `RequestService` implementation.

## Local engines behind the OpenAI-compatible adapter

`providers::openai_compat` speaks to any engine with an OpenAI-style API (Ollama, the llama.cpp server, others), so the engine is a
deployment choice, not a code dependency. What we measured running one 35B mixture-of-experts model on one 12 GB card that also drives a
desktop (PCIe 3.0 x8, a 4-core CPU), in December 2026, and what the adapter does about it:

| Finding | What to do |
|---|---|
| Two engines differed by **2.3x** in output speed on the same model, card and files (32 against 73 tokens/s), with the same scores on our accuracy suites; the same engine reached 50% or 82% of a faster PC's speed with the same card, so the host's CPU and bus mattered as much as the card | Treat speed as a property of engine **and** machine. Measure on the machine; do not copy numbers or settings from another one |
| A memory layout tuned on a different PC **loaded and answered short prompts, then ran out of graphics memory on the first long prompt** (the desktop held 0.6 GB of the card the other PC had free) | Size caches from free memory, not the card's size, and run `OpenAiCompatAdapter::probe_context()` once after the server starts (two small calibration prompts, then one full-size prompt; at most 4 prompts, only one or two of them full-size) |
| A reasoning model **thought by default** on one engine unless the request said otherwise | Set `reasoning: Reasoning::Off` (the `llama_cpp` preset does); the adapter refuses a reply that reasons anyway |
| Greedy decoding gave the same scores but different bytes (spacing, a code fence) between engines and between settings of one engine | Parse with `structured::json_payload` and compare values |
| The model's files were **replaced upstream under the same name** three days after release | Pin by content digest (the registry's per-file BLAKE3 `hash`) and record the upstream revision; a name is not an identity |

```rust
let cfg = OpenAiCompatConfig::llama_cpp("my-model", 32768);   // llama-server -m <pinned.gguf> -c 32768
let adapter = OpenAiCompatAdapter::new(cfg, None, None)?;
let probe = adapter.probe_context().await;                        // once, after the server starts
assert_eq!(probe.verdict, ProbeVerdict::Fits);
```

## Cloud features and data egress

Four cargo features can send prompt text to a third party: `claude-proxy`, `provider-anthropic`, `provider-gemini` and
`provider-openai-compat` (the last is local when pointed at Ollama or a llama.cpp server, and a cloud call when pointed at a SaaS gateway).
All are off by default and each is inert without an explicit credential. The controls below apply **when calls go through `EgressRouter` or `run_chain`** (the supported path). Two things **bypass** them:

- **`ClaudeProxyInferenceService`** (`claude-proxy`) takes a raw API key string and has no privacy gate, no policy check, no spend ledger, no credential source and no audit record.
- **Calling `ProviderAdapter::call` directly** on an adapter skips the policy and privacy checks (they run only inside `run_chain` and `EgressRouter`); the adapter's own ledger, credential source and size limits still apply.

The controls:

- **Privacy gate, fail closed.** A request is private unless the caller says it may be shared; private content never reaches a cloud tier.
- **Egress policy** (`egress`): which provider may receive which class of content about whom, decided before anything is sent; the default policy allows nothing.
- **Credentials** (`credentials`): the credential sources used by the provider adapters read a file with owner-only permissions (or a systemd credential), never the environment, argv or a config file. (`ClaudeProxyInferenceService` is outside this: you hand it the key as a string, and the example below reads it from an environment variable.) A `Secret` has no `Display` and a redacted `Debug`; errors carry the credential's name, never its content.
- **Spend ledger** (`budget`): held by each provider adapter built with a budget: a reservation before each call, settled from the reply's usage, against a total budget and an optional rolling 24-hour cap. The ledger never reads a clock or the network. A call whose cost is unknown is charged at the worst case, never at zero.
- **Bounded replies.** Provider replies are read up to 1 MiB and a malformed reply is an error, never an empty answer.

You still decide whether sending content to a given third party is acceptable for your application and your users; this crate gives you the controls, not the decision.

### Cloud Proxy Inference — Claude/Anthropic (experimental)

`--features claude-proxy` adds `ClaudeProxyInferenceService`, a second
`InferenceService` implementation that proxies `infer()` to Anthropic's
Messages API (`POST /v1/messages`) instead of running local Candle
inference — same trait, same call site, no change to caller code. Sending
prompt text (not model weights) to a third-party cloud API is a data-egress
decision for the application that enables it. See
`src/backends/claude_proxy.rs`'s module doc for the full caveats.

This backend bypasses the privacy gate, the policy, the ledger and the credential sources (see above); for those controls use `provider-anthropic` through `EgressRouter`. Even with the feature compiled in, it is inert without an
explicit API key — `ClaudeProxyInferenceService::new` fails fast on an empty
key, so enabling the feature alone cannot send anything anywhere.

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # your own key; never committed
cargo build --features claude-proxy
```

```rust
use inference_kit::{ClaudeProxyConfig, ClaudeProxyInferenceService, InferenceService};

let service = ClaudeProxyInferenceService::new(ClaudeProxyConfig {
    api_key: std::env::var("ANTHROPIC_API_KEY").expect("ANTHROPIC_API_KEY not set"),
    base_url: None, // defaults to https://api.anthropic.com
})?;
```

**Known limitations** (deliberate, to fit the existing trait's single-shot
shape): no streaming, no tool use / function calling, no multi-turn
conversation — each `infer()` call is one independent request/response, and
`quantization` in the response is always the literal `"n/a (cloud proxy)"`
since there's no local weight file to quantize.

## Modules

- **`types.rs`**: core data types (`ModelMetadata`, `InferenceParams`, `SessionId`, and so on).
- **`error.rs`**: error types.
- **`service.rs`**: the `InferenceService` trait.
- **`registry.rs`**: the model registry (YAML catalog, BLAKE3-verified files, licence guard).
- **`cache.rs`**: model cache (read-only mmap) and per-session KV cache bookkeeping.
- **`modality.rs`, `routed.rs`, `hybrid.rs`, `planner.rs`, `router.rs`**: request kinds, routing and planning across local and cloud tiers.
- **`egress.rs`, `credentials.rs`, `budget.rs`, `provider.rs`, `providers/`**: the opt-in cloud layer.
- **`backends/`**: the Candle backends (feature-gated) and the Claude proxy.

## Development

```bash
cargo build
cargo test
cargo fmt
cargo clippy --all-targets -- -D warnings
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the feature sets CI builds and the rules for pull requests. The minimum supported Rust version is 1.89.

## Related Kits

Inference Kit is part of the SlashBuilder Kit ecosystem and is meant to sit beside:

- **Message Kit** ([`slashbuilder-message-kit`](https://crates.io/crates/slashbuilder-message-kit)): protocol envelopes and the local bus (not yet wired in here).
- **Storage Kit**: model artifact persistence (not yet wired in here).

## License

Apache-2.0. See [LICENSE](LICENSE).
