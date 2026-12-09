# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Reasoning switched off, and checked.** `OpenAiCompatConfig::reasoning` (`Reasoning::ServerDefault`, the default and the old behaviour, or `Reasoning::Off`). `Off` sends `"chat_template_kwargs": {"enable_thinking": false}` and checks every reply: a non-empty `reasoning_content` or `reasoning` field, or a non-empty `<think>` block opening the content (or one that never closes), is the new `ProviderError::ReasoningNotOff` (`reasoning_not_off`; not retryable; counts against the provider's health), never an answer, as is a line holding only `</think>` with no opening tag before it (a template that opens the block in the prompt). An empty `<think></think>` block is removed from the answer. Refusals and content-filter results are never reclassified. Only the `<think>` tag form is recognised in the content. Measured against a real llama.cpp server: a reasoning model thinks by default there unless told otherwise.
- **`OpenAiCompatAdapter::probe_context()`**, the warm-up check for a declared context. It **calibrates first**: two small filler prompts (about 1 KB and 4 KB) give bytes per token from the *difference* in the server's reported `prompt_tokens` (so the chat template's fixed overhead cancels; clamped to 1.5 to 8 bytes per token, so no prompt is over 8 bytes per declared token). Then **one** full-size prompt of about 90% of `context_tokens` (unique filler, prefix cache off, reasoning switch applied) gives the verdict, so a typical server reads two small prompts and one full one, not two full ones. If calibration cannot be done (no counts, equal counts, or a context too small for the 4 KB sample) it falls back to a starting estimate of 5 bytes per token. A full prompt refused as too long is retried once, shorter, before it is `Failed(ContextOverflow)`. At most `PROBE_ATTEMPTS` = 4 prompts are sent (two samples, the full prompt, one retry). Returns a `ContextProbe` with a `ProbeVerdict`: `Fits`, `Cut` (the server cuts long prompts, including one that reads in full below its real context and cuts only above it), `Failed(ProviderError)` (for example a server that runs out of graphics memory on the full prompt and drops the connection, after answering short prompts normally), `Unmeasured`, or `NotProbed(NotProbedReason)` (no context declared, a provider or model outside the home, a context too small or above `PROBE_MAX_CONTEXT`: nothing is sent). `ContextProbe::prompt_tokens` and `seconds` describe the full-size prompt, not the samples. Tested against fake servers, and run once against a real llama.cpp server (a working layout: `Fits`; one that ran out of graphics memory on a full prompt: `Failed`); a server that cuts above its real context (Ollama) is covered by the fake server only.
- **`OpenAiCompatConfig::llama_cpp(model, context_tokens)`**: a preset for a local llama.cpp server (port 8080, context declared, reasoning `Off`).
- **`structured::json_payload`**: the JSON payload of an answer with surrounding whitespace and one enclosing Markdown code fence removed. Greedy decoding still differs in spacing and fences between engines and between settings of one engine; parse and compare values, not bytes.

### Security
- **Remote-proxied models are not local.** A local Ollama lists "cloud" models (`kimi-k2.6:cloud`, `gpt-oss:120b-cloud`) that it only forwards to ollama.com; the address is loopback, so the locality check passed while the content left the home. New `egress::is_remote_proxied_model` and `egress::effective_locality`. **Detection is by name only:** it recognises Ollama's naming (a tag exactly `cloud` or ending in `-cloud`, case-insensitive, trimmed; read both from the id as given and with any `@` digest suffix removed, and proxied if either matches, so `kimi:cloud@sha256:…` and `foo@x:cloud` are both caught; an id with a control character is treated as proxied). A cloud model copied or aliased under another name (`ollama cp`, a Modelfile `FROM x:cloud`) is **not** recognised and is treated as local; reading the server's model metadata to catch it is a follow-up. A recognised model is refused or relabelled in three places, each on its own:
  - `provider::run_chain`/`run_chain_recorded` decide, count and audit a Device or Home hop serving such a model as **Saas**, so the default (empty) policy denies it and an explicit allow rule for the provider is needed.
  - `routed::MultiHybridService` never lets such a model serve a kind in the **local** tier (it is not called; private content it alone could serve is unavailable). Put it in the cloud tier to use it.
  - `OpenAiCompatAdapter` reports such a provider as `Locality::Saas` in `info()`, and refuses to send to such a chat or embedding model with the new `ProviderError::EgressRefused` before anything is reserved or sent, unless the caller opted in with `OpenAiCompatAdapter::allow_remote_proxied_models()` (do so only when the egress policy holds the matching rule; the opt-in does not make the provider local).
  - Listing: `list_models_with_locality`, `list_ollama_models_with_locality`, `discover_models_with_locality` and `model_locality` label such models `Saas`.
- **OpenAI-compatible chat and embedding replies are bounded and fail closed.** A reply is read up to `MAX_RESPONSE_BYTES` (1 MiB, the same as a listing), announced length or not (a chunked reply is cut off at the cap). A 200 that is over the cap, not JSON, not an object, has no non-empty `choices` array, no `message` object, a `finish_reason`/`refusal` that is not a string, or `content` that is not a string (`null` only with a `content_filter` finish), is the new `ProviderError::InvalidResponse`, never an `Ok` with empty text; an embedding vector with a non-number element is `InvalidResponse`, never silently shortened. An over-cap or unparseable 200 (not JSON, not an object) from a remote provider is charged at the reserved worst case. A 200 that parses as an object but has the wrong shape is settled like any other 200: from its `usage` when it carries `prompt_tokens` and `completion_tokens` (for embeddings, `prompt_tokens`), at the reserved worst case when it does not; the call still fails with `InvalidResponse`. An over-cap error body is classified by its status alone.
- **A provider that leaves the home must use https (behaviour change).** `OpenAiCompatAdapter::new` with `Locality::Saas` or `Locality::Unspecified`, `AnthropicAdapter::new` and `GeminiAdapter::new` now return `ConfigError::BadUrl` for a base URL that is not `https`; plain http would hand the credential and the content to anyone on the path. The one exception is a host written as a **loopback IP literal** (`http://127.0.0.1:…`, any `127.0.0.0/8` address, `http://[::1]:…`), where the bytes never leave the machine (tests, a local gateway that terminates TLS itself); a loopback *name* such as `localhost` is not excepted. `Device` and `Home` providers may still use http. The Anthropic and Gemini adapters now parse and check their base URL once, like the OpenAI-compatible one (no user-info, query or fragment; `BadUrl` otherwise), and build requests from the parsed URL instead of concatenating the configured string. No new `ConfigError` variant: `BadUrl` is reused and its documentation lists the cases.
- **API additions:** `ProviderError::InvalidResponse` (`invalid_response`) and `ProviderError::EgressRefused` (`egress_refused`) (the enum is `non_exhaustive`); `ScriptedProvider::with_model`. **Behaviour change:** a malformed embeddings reply that used to be `ProviderError::Other` is now `InvalidResponse`.
- **The planner follows the effective locality (behaviour change).** `ProviderSet::plan` and `ProviderSet::run` decided `local_only`, `Policy::decide`, residency, the locality of a hop and the audit of what they refused from the adapter's *declared* locality, while `run_chain`/`run_chain_recorded` decided from `egress::effective_locality` for the model the adapter serves. An adapter declaring `Device` and serving a remote-proxied model (`kimi-alias:cloud`) therefore passed the planner's local-only and residency filters, and was then decided as `Saas` by the chain, found an allow rule and was sent the content. Both now take the provider from one helper, the new `provider::effective_info(&dyn ProviderAdapter) -> ProviderInfo` (the declared info with the effective locality for `ProviderAdapter::model_id`), so they cannot disagree. Visible changes: such an adapter is rejected by `local_only` (`Filter::LocalOnly`, the reason names the model), needs an allow rule under the default policy (`Filter::Egress`), is rejected by residency unless its regions are known and allowed, is planned as `Locality::Saas` (`Hop::locality`, ranked after device and home hops under `Preference::LocalFirst`), and the planner's denial attempts in the audit record carry `Saas`. Adapters that serve a model that stays local are unchanged. Detection is still by name only (see above).

### Fixed
- Egress: class names, a person's subject id and provider ids are compared in one canonical form (ASCII-trimmed, lower-cased; letters, digits and `_ - . : /` only) inside `Policy::decide`, so a deny for `health`, for Person `alice` or for provider `claude` also denies `Health `, `Alice` and `Claude`. A name outside that charset is refused, not rewritten, and fails closed (held back from every provider that leaves the home; in a deny rule it matches everything it could name; in an allow rule it covers nothing). A deny for a class also covers the classes under it (`health` covers `health.records`, `health/labs`, `health-labs`); an allow stays exact. Any class with a `credentials` segment (`credentials.wifi`, `credentials/api`, `credentials-`) is held back like `credentials`.
- Egress: a deny for a class can no longer be stepped around with an empty segment. Segments are compared with empty ones dropped on both sides, so a leading, trailing or doubled separator does not shift them: a deny for `health/` now covers `health`, a deny for `health.` covers `health.records`, and a deny for `health` covers `/health` and `.health.records` (each was allowed before, given an allow rule). A deny made only of separators (`.`, `/`) names no segment and denies every class (fail closed). Allows are unchanged and exact (an allow for `health` does not cover `health.` or `/health`); the credentials family reads segments the same way.
- Provider adapters (all three): an error status whose body breaks while it is read is classified and charged by its **status**, as if the body were empty, instead of being a `ProviderError::Network` charged at the reserved worst case. A 401 cut off mid-body is now `Auth` and its reservation is released; a 408, 502 or 504 is still charged by the status rule. Only a 200 whose body breaks is charged as possibly billed. The same applies to the model listings (`OpenAiCompatAdapter::list_models`/`list_ollama_models`, `AnthropicAdapter::discover_models`, `GeminiAdapter::discover_models`), which are never charged.
- **Behaviour change:** a class name or person id outside the charset (for example `santé`, `tax records`, an email address) can no longer be sent to a remote provider.
- **API addition:** `DenyReason::UnreadableName` (the enum is not `#[non_exhaustive]`, so an exhaustive `match` on `DenyReason` needs a new arm). It is the reason for the names above; before, such labels were reported as `CredentialsNeverLeave`.
- Spend arithmetic saturates instead of wrapping or panicking. `Pricing::cost`, `Pricing::worst_case`, `Ledger::settle` and the daily-window sum clamp at `u64::MAX`, and a per-field cost past `u64` is `u64::MAX` rather than a truncation. A remote provider that reports an absurd token count (`prompt_tokens: u64::MAX`) used to settle a few micro-dollars below its reservation in a release build, or panic in a debug build; it is now charged everything (`spent` saturates, `remaining` floors at zero). The token counts in a reply (OpenAI-compatible embeddings, Anthropic, Gemini, `ClaudeProxyInferenceService`) are clamped to `u32::MAX` instead of truncated or overflowed.
- **A refused hop is not a send, and not a health failure (behaviour change).** A hop whose adapter returns `ProviderError::EgressRefused` sent nothing, but `run_chain_recorded` used up one of the `max_remote_hops` slots for it, audited it with the request's `payload_bytes` as `bytes_sent`, and `ProviderSet::run` counted it against the provider's circuit breaker and scorecard. So an adapter with a `:cloud` embedding model and a local chat model opened its breaker after three refused embeddings and was then excluded from local chat (`Filter::Health`). Now the hop does not use a remote-hop slot, its attempt records 0 bytes sent (`error_class` is still `egress_refused`), and `planner::counts_against_health(&ProviderError::EgressRefused)` is false, like `BudgetExceeded` and `ContextOverflow`: no breaker failure and no scorecard entry. Every other failed hop is audited as before.

### Changed
- **Breaking (needs a minor-version bump at release):** the new public field `OpenAiCompatConfig::reasoning` breaks code that builds the config with a struct literal (start from a preset). `ProviderError` is `non_exhaustive`, so its new variant does not.
- Packaging: the published crate is now built from an `include` allow-list (sources, manifest, README, LICENSE, CHANGELOG), local cargo configuration is excluded, and `make package-check` / CI fail if the package list would contain anything else.
- A catalog entry with a bare `files:` key (a YAML null) is refused by the strict YAML reader introduced in #14 (`expected sequence start`); write `files: []` for none. Only the test fixture in `tests/multimodal.rs` changed, not the product code.
- **Provider adapters never follow an HTTP redirect.** A 3xx answer is an error: a 307 or 308 would otherwise replay the request body (the prompt) to an origin that was never configured, classified or audited. Applies to all three adapters and every locality.
- **OpenAI-compatible adapter: the base URL is parsed once and classified from that parse.** The locality check uses the same parser that connects (`reqwest::Url`), and requests are built from the parsed URL. `OpenAiCompatAdapter::new` now returns `ConfigError::BadUrl` for a base URL with a scheme other than http(s), user-info, a query or a fragment.
  A `Device` or `Home` provider bypasses any `HTTP(S)_PROXY` in the environment. `Home` no longer accepts 169.254.0.0/16 (link-local, which includes the cloud metadata address). A trailing dot (`localhost.`, `nas.lan.`) is accepted once.
  A `Device` or `Home` provider that is given a host **name** resolves it at connect time with its own DNS resolver and refuses the connection unless every address the name resolves to is loopback (`Device`) or private, unique-local or loopback (`Home`); a name under `.lan`, `.local` or `.home.arpa` is no longer trusted for its suffix alone. Nothing is resolved at construction. IP-literal hosts are classified as written. 100.64.0.0/10 (carrier-grade NAT) is not Home, as before.
- **Breaking (remote provider adapters, `provider-*` features): the spend ledger fails closed.** A call whose cost is unknown is charged its reserved worst case, never zero: a 200 whose usage is missing or incomplete
  (all three adapters; Gemini's blocked prompt, which has no candidates, is the one exception and is charged for the prompt only), a timeout or a broken reply after the request was sent, and an HTTP 408, 502 or 504 (what a gateway
  says when it gave up on a call the vendor may have finished). Released at no charge: a connection that was never made (including one that hit the connect timeout), a request that could not be built, a credential that could not be read,
  and every other error status (4xx, 500, 503, 529). Embeddings on a remote OpenAI-compatible or Gemini adapter are reserved and capped like chat. API changes:
  - `OpenAiCompatAdapter::new` and `GeminiAdapter::new` now return `ConfigError::UnpricedProvider` when the adapter leaves the home (for OpenAI-compatible: `Locality::Saas` and `Locality::Unspecified`; Gemini is always remote)
    and its prices cannot cap every kind of request it offers: text needs an input and an output rate, embeddings (when an embedding model is set) need the input rate. A zero rate is refused, not read as "free".
    `Device` and `Home` providers are not asked for prices.
  - `AnthropicAdapter::new` returns `Result<Self, ConfigError>` instead of `Result<Self, CredentialError>` (an unreadable credential is `ConfigError::CredentialUnavailable`) and refuses an input or output rate of zero.
  - `ConfigError` gains the variant `UnpricedProvider` (the enum is `non_exhaustive`).
  - `AnthropicConfig`, `GeminiConfig` and `OpenAiCompatConfig` gain the public field `connect_timeout` (default 10 s); `timeout` still limits the whole request. Code that builds these structs with a literal must set it.
    A `connect_timeout` that is not shorter than `timeout` is clamped to half of `timeout`, so the connect limit always ends a hung connection first.
  - Added: `Ledger::settle_reserved` (charge the whole reservation), `Pricing::can_cap(RequestKind)`.
  - Documented, not changed: a `Reservation` that is dropped without `settle`/`release` stays reserved (fail closed); a call future cancelled mid-flight leaks its reservation.
- **Breaking (`provider-openai-compat`): a reply can now be refused for a prompt the server cut.** Ollama cuts an over-long prompt to about half its context, answers normally and reports the cut length. `OpenAiCompatConfig` gains
  `context_tokens: Option<u32>` (default `None` = off); when it is set, `call` returns `ProviderError::ContextOverflow` instead of an answer in three cases: a prompt of more than 8 bytes per context token (refused before it is sent);
  a reported prompt length within 16 tokens of half the context, at least 256, for a prompt of more than 8 bytes per reported token; reported prompt and completion lengths that together exceed the context by more than 16 (the server shifted its window while generating). API changes:
  - the new public field breaks code that builds `OpenAiCompatConfig` with a struct literal (`OpenAiCompatConfig` is not `#[non_exhaustive]`); start from `OpenAiCompatConfig::ollama(..)` and assign fields;
  - with the field set, a call that used to return an answer can return `ContextOverflow`, **after the request was made and settled**: a remote provider's spend is charged, the answer is dropped.
  - This is a partial guard. It does not catch a cut prompt that is not very long in bytes (code, JSON or CJK between about one and two contexts long, which looks like an honest prompt of about half the context), a cached repeat that reports a short count, or a declared context
    that differs from the server's. Set the server's context explicitly, or use an engine that answers an over-long prompt with an error (the llama.cpp server returns 400).
- **Behaviour change: a named model is held to the licence rule.** `ai-kit-cli infer`, `bench`, `embed`, `imagine` and `route` (`--local-model`, `--image-model`, `--embed-model`) now refuse a model that is not known to permit commercial use (exit code 2) unless `--allow-noncommercial` is given. Before, any non-empty `custom.license` loaded. A model with no licence, or one that is not a recognised permissive licence (GPL/LGPL, MPL-2.0, CC-BY-SA, OpenRAIL, custom or community licences), needs `commercial_use: "true"` in its catalog entry or `--allow-noncommercial`. Library users: `with_commercial_only()` on the Candle services is opt-in and the default is unchanged.
- **Behaviour change:** `ModelRegistry::default_for` now also excludes a model whose licence is not stated or not recognised (`LicenceClass::Unknown`), not only a non-commercial one, unless `allow_noncommercial` is set. A catalog whose only model of a kind has no recognised licence now has no default for that kind; set `commercial_use: "true"` in the entry if it does permit commercial use.
- Licence names are read more carefully, failing closed: negated commerce or profit (`Not for commercial use`, `don't use commercially`, `Commercial use prohibited / unauthorized / needs permission`, `Free for non-profit use`, `commercial=false`, `Nicht kommerziell`, `Uso comercial prohibido`, `商用禁止`) is non-commercial and a `commercial_use: "true"` cannot override it, as is any research, academic, evaluation, personal, educational, trial or demo scope (`MIT evaluation version`, `MIT research`), except that `preview` or `fork` directly after the word only describes the release (`Apache-2.0 (research preview)`). Explicit affirmations (`commercial use permitted`, `no commercial restrictions`) are not read as restrictions. `MIT License`, `MIT-0`, `Licensed under MIT`, `Apache License 2.0`, `BSD 3-Clause License`, `Apache-2.0 OR MIT`, `CC-BY-3.0` and `Apache-2.0-or-later` are recognised as permissive; copyleft, MPL, CC-BY-SA, OpenRAIL and community licences are deliberately not.
- The `exec` verifier (`ai-kit-cli route --verify exec`, `candle` feature) no longer writes the model's script to a predictable path in the shared temp directory (which a pre-planted symlink could redirect). The script is piped to `python3 -` on standard input, so it is never on disk, and runs in a fresh private directory (0700, removed on every exit path) as its working directory. A script that reads standard input now sees end-of-file, and its working directory is that empty directory rather than the caller's. A timed-out script is killed and reaped. It still runs model-generated code unsandboxed with the caller's privileges.
- Candle 0.9.2 -> **0.11** (verified: KV isolation A/B/A on CPU and CUDA, real-weights multimodal tests).
- `AiKitError::to_error_code()` is **deprecated**: its numbers (20-24, 13, 90) collide with the fabric `ErrorCode` space (a remote peer could trigger an ops alert). Use `to_inference_error_code()`.
- The text backend reads a catalog-listed `tokenizer` file (`files:`) once and checks its BLAKE3; `metadata.custom.tokenizer_path` still works but has no hash to check, so nothing verifies it. The Stable Diffusion path (`sd_turbo`) builds its CLIP, VAE and UNet from verified handles instead of letting Candle re-open paths.
- Image and embedding weights, GGUF, tokenizer and config are opened once and checked against the identity (size, mtime, ctime, device, inode) recorded when they were hashed at load; the check, the read and any memory map use the same open handle, so a file swapped after load is refused instead of used. A loaded model whose file was replaced (even with identical content) fails its requests with an error that says to restart or build a new service.
- The router keeps the original typed error when a call fails (an out-of-memory error used to become `Internal`).
- **Behaviour change (`provider-openai-compat`): `discover_models` and `health` fail closed on a bad listing.** A `/v1/models` reply that is not JSON, has no `data` array, has any entry without a plain non-empty string id, or is larger than 1 MiB is now `ProviderError::Other` (and `health()` is `false`), not an empty or partial list.

### Added
- `OpenAiCompatAdapter::list_models` (`GET /v1/models`) and `list_ollama_models` (Ollama `GET /api/tags`): model ids from a bounded read (at most `MAX_LISTING_BYTES` = 1 MiB, `MAX_LISTED_MODELS` = 4096 entries, `MAX_MODEL_ID_BYTES` = 256 per id, no control characters), failing closed on anything else. They use the adapter's client: no redirects, and a Device or Home provider bypasses any proxy and must resolve inside its locality.
- Any kind of request: a general `Request`/`Output` contract for five request kinds (`RequestKind`: text, image generation, image understanding, embeddings, speech-to-text), `RequestService`, `TextService`,
  `OutputCheck`, and `AiKitError::UnsupportedKind`. `MultiHybridService` routes any of them by which tier has the kind (then the usual privacy/fit/policy rules) and counts bytes sent to the cloud
  (`RouteStats::cloud_payload_bytes`). `Plan::Unavailable { needs_shareable }`; new `TaskClass` values; `RequestKind`, `Request`, `Output` and `TaskClass` are `#[non_exhaustive]`.
- `RequiresShareable` error (a private request only the cloud could serve), `InferenceErrorCode` and `AiKitError::to_inference_error_code()` for the `hearth.inference.v1` wire contract (proposed, not ratified).
- `RoutedRequest::with_granted` (the boundary's grant verdict): an ungranted kind is refused with `CapabilityDenied` (now carries `request_kind`) before anything runs. Re-typing free text into an image request is **opt-in**
  (`MultiHybridService::with_retyping`) and cannot widen a grant.
- Real backends: `CandleImageService` (`sd_turbo` for development; **`z_image` = Z-Image-Turbo, Apache-2.0**, quantized GGUF transformer dequantized one block at a time, layer-streamed Qwen3 text encoder, tiled VAE; fits a 12 GB card, ~4.5 GB peak at 512x512)
  and `CandleEmbeddingService` (BERT sentence encoder). Multi-file catalog entries (`files:`, each BLAKE3-verified), `metadata.custom.kind`, and `custom.vram_peak_mb` for models that stream their weights.
- `ModelRegistry::default_for(kind, allow_noncommercial)`: the catalog default per kind; a non-commercial model is never chosen unless opted in (`--allow-noncommercial`). `ai-kit-cli imagine` and `route --image-model default` use it.
- Cargo features `text`, `image`, `embedding` (on `candle-base`); `candle` stays the umbrella. `backends/common.rs` holds the shared device, VRAM and verification code.
- A GPU out-of-memory error from an image backend is a typed `InferenceOom`, not `Internal`.
- `ai-kit-cli imagine`, `ai-kit-cli embed`; `route` now takes batch lines of any kind.
- Hybrid local/cloud routing (POC, not ruled on): `HybridInferenceService`, `Router`, `RoutePolicy` (YAML), `Privacy` (default `Private`, fail closed), `Verifier`, `RouteTrace`/`RouteStats`,
  a keyword `classify()`, and `ai-kit-cli route` (`--explain`, `--batch`, `--cloud-cmd`, `--policy`). Private content never reaches the cloud; raster images are delegated, not attempted.
- `chat_template: llama3` and `chatml` for the Candle backend.
- NVIDIA GPU (CUDA) support for the Candle backend, behind the opt-in `cuda` feature (off by default; not part of CI).
  `DevicePreference` (`cpu` | `cuda[:N]` | `auto`), `CandleInferenceService::with_device`, `device_of`, `describe_cuda_devices`.
  An explicit CUDA device that is missing, or a model larger than the GPU's free memory, is a hard error
  (`ModelLoadFailed` / `InferenceOom` before the file is read) — never a silent CPU fallback.
  `ai-kit-cli` gains `--device`, `devices` and `bench`; `scripts/cuda-userspace-toolkit.sh` builds a toolkit without root.
  On an RTX 3060 with Llama-3.2-3B: ~89 tok/s decode and ~1,600 tok/s prompt processing versus 2.3 and 3 on the CPU.
- `ClaudeProxyInferenceService` (`src/backends/claude_proxy.rs`), feature-gated
  behind `claude-proxy` (off by default): an `InferenceService` backend that
  proxies `infer()` to Anthropic's Messages API. **Experimental, v0.2+ scope
  per decision memos #2/#9 — not yet ruled on for a real household product.**
  Inert without an explicit `api_key`. See README "Cloud Proxy Inference —
  Claude/Anthropic" and the module's own doc comment for the full caveat.
- Initial Rust crate scaffold (v0.1.0-dev).
- `InferenceService` trait (frozen ABI for trait-based API).
- Core types: `ModelMetadata`, `InferenceParams`, `InferenceResponse`, `SessionId`.
- Error types mapping to Hearth `ErrorCode` enum.
- `ModelRegistry` (OS-shipped catalog, immutable).
- `ModelCache` (weights shared, RO mmap).
- `KvCacheManager` (per-session, privacy-isolated).
- Comprehensive module docs with design rationale.
- Unit tests for types, errors, registry, cache.

### Changed
- Candle backend: stop on every end-of-reply token the tokenizer has (`</s>`, `<|eot_id|>`, `<|end_of_text|>`, `<|im_end|>`, ...). It used to look up only `</s>` and fall back to token id 2
  (the plain `#` token for Llama-3), so replies ran on past `<|eot_id|>` into invented further turns. `load_model` now fails if the tokenizer has none of them.
- `CandleInferenceService` builds `ModelWeights` once in `load_model` and reuses it (one request at a time per model) instead of
  rebuilding from raw bytes on every `infer()`; request isolation relies on Candle resetting its KV cache at position 0 and is covered by a test.
  `load_model` on an already-loaded model is now a no-op.

### TODO
- Candle integration (awaiting framework binding).
- Message Kit transport (awaiting proto finalization).
- Storage Kit integration (awaiting storage-kit v2).
- Full catalog.yaml loader (YAML parsing).
- LRU eviction logic with TTL.
- Service Kit observability bridge.
- Score Kit capability checks.

## [v0.1.0] — Not Yet Released

Target: Q4 2026 (MVP local-only inference).

### Planned
- Core trait + in-process sync API.
- Lazy-load by default (minimize footprint).
- Candle + optional TFLite bindings.
- Model integrity verification (BLAKE3).
- VRAM queries via Device Kit.
- Latency metrics via Service Kit.
- Structured error handling (Hearth ErrorCode).

### Dependencies
- Awaiting DJ ruling on 10 open design questions (decision memos #1–#10).
- Awaiting Storage Kit v2 (model artifact persistence).
- Awaiting Message Kit proto finalization (async fallback RPC).
- Awaiting Score Kit (capability grants).
- Awaiting Service Kit (observability).
- Awaiting Spec Kit (conformance validation).

### Invariants (Locked)
1. Models are OS resources (immutable).
2. No weights over network (MVP).
3. Trait-based API (frozen).
4. KV cache isolation (per-session).
5. Audit trail immutable (always-on).
6. Score Kit gates capability (single source of truth).
7. Versions lock at install (no auto-upgrade).
8. Inference-only (no training/fine-tuning).
