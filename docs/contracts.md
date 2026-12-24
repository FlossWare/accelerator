# FlossWare Accelerator Contracts

Vendor-neutral contracts for inference execution on accelerators (NPU, GPU,
CPU) and the schedulers that admit work to them.  Design issue:
[FlossWare/thinkpad-p1-gen8#26](https://github.com/FlossWare/thinkpad-p1-gen8/issues/26)
(scheduler: #27, backend decoupling: #28, GPU: #29, NPU: #30).

This document is the authority for semantics; the Python package under
`accelerator/` is its executable form, and `tests/` its conformance suites.
An implementation that passes the suites but contradicts this document has a
bug — in the implementation or here, fixed together.

## Ownership boundaries

| Concern | Owner |
|---|---|
| Protocol adapters (OpenAI, Anthropic, native REST) | `accelerator` adapters (serving repos consume them) |
| Routing (choose a backend for a request) | `Router` in `accelerator` (policy explicit, observable) |
| Scheduling (admission, ordering, dispatch) | `ExecutionScheduler` implementations |
| Backend execution (OpenVINO NPU, Vulkan GPU, Ollama, CPU, fake) | `accelerator-npu`, `accelerator-gpu`, other backend repos |
| Machine-specific config, integration, validation | `thinkpad-p1-gen8` |

A backend must not know which scheduler submitted its work.  A scheduler
must not depend on OpenVINO/Vulkan/Ollama-specific APIs.  Routing is
separate from scheduling and from backend execution.

## Routing (issue #28)

`Router.select(request)` → `RoutingDecision(backend, fallback_used,
fallback_reason, rejected)`; the caller submits `decision.backend` to a
scheduler and stamps completed results with `annotate_fallback(result,
decision)` so the cross-device routing is visible in telemetry.

- **First choice** is the first registered backend that supports the
  request (model + explicit device) and is not *known* to be unready (via
  an optional `DeviceProvider`; unknown readiness never blocks routing --
  the backend's execute-time check remains authoritative).
- **A request demanding a device is only ever routed to a backend serving
  that device.**  No eligible backend → `DeviceUnavailableError`, never a
  silent substitution.  This is how "NPU-only requests cannot silently
  execute on CPU or GPU" is enforced.
- **Fallback is explicit and observable.**  `allow_fallback=True` (off by
  default) lets the router cross devices when no ready eligible backend
  exists; the decision then carries `fallback_used=True` plus a reason,
  and `annotate_fallback` propagates it into the result.  Fallback crosses
  devices, never models: a backend that does not serve the model is never
  a fallback target.
- Unknown model → `UnsupportedModelError` under every policy.

## The three facts that are never conflated

1. **Discovery** — the device is present (PCI, driver).  `DeviceProvider.discover()`.
2. **Readiness** — the runtime initialized for it (plugin loaded, pipeline
   built).  `DeviceProvider.readiness()`.
3. **Execution** — a request actually ran on the device.  Proven *only* by a
   completed `InferenceResult.executed_on`.  Loading a plugin is not
   evidence of execution (thinkpad-p1-gen8 #6).

## Request model

`InferenceRequest`: `request_id`, `model`, `prompt`, `max_new_tokens`,
optional `session`, optional `deadline`, `created` (monotonic), `metadata`.

- **Deadline** is an absolute `time.monotonic()` value that spans queue wait
  *and* execution.  A request whose deadline expires while queued becomes
  EXPIRED and is never dispatched — a caller timeout can never make queued
  work execute unexpectedly afterwards.  Running work that passes its
  deadline is the backend's cooperative-cancellation concern, not a silent
  kill.
- **Session** is an opaque conversation key; backends without sessions
  treat each request independently.
- Adapters translate protocol payloads (OpenAI/Anthropic/native) into this
  shape *before* submission; backends never see protocol details.

## Result model

`InferenceResult`: `request_id`, `text`, `generated_tokens`,
`finish_reason`, `backend`, `device`, `queue_wait_s`, `execution_s`,
optional `token_ids`, `fallback_used`/`fallback_reason`, `details`.

- `generated_tokens` is a true tokenizer count, never `len(text)//4`-style
  estimation.
- `finish_reason` (`end_turn` | `max_tokens` | `length` | `cancelled`)
  reports why generation actually stopped; adapters must not default it.
- `backend`/`device` name what *actually executed* the request.
- `fallback_used`/`fallback_reason` exist so an explicit fallback policy is
  observable.  Fallback is **disabled by default**; when a routing layer
  enables it, the result must record it.

## Error model

`ExecutionError` with a stable `ErrorKind`:

| Kind | Meaning | Typical mapping |
|---|---|---|
| `invalid_request` | caller error, do not retry as-is | 400 |
| `unsupported_model` | backend cannot serve the model | 404/400 |
| `device_unavailable` | requested device absent/not ready | 503 |
| `overload` | admission refused (queue full, cap reached) | 429/503 |
| `backend_failure` | execution raised | 500 |
| `timeout` | deadline exceeded | 504 |

Only `overload` is `retryable` by contract (a later retry of the same
request can succeed).

## Lifecycle states

```
SUBMITTED ─┬─> ACCEPTED ─┬─> QUEUED ─┬─> RUNNING ─┬─> COMPLETED
           │            │           ├─> CANCELLED └─> FAILED
           │            └─> REJECTED├─> EXPIRED
           └─> REJECTED              └─> CANCELLED
                                    RUNNING ─> CANCELLED (cooperative only)
```

(See `accelerator/contracts/states.py::LEGAL_TRANSITIONS` for the exact
table.)  Rules:

- Implementations may skip non-applicable intermediate states (direct:
  SUBMITTED → RUNNING → terminal).
- Terminal states are final; nothing transitions out of them.
- Only RUNNING → COMPLETED means execution happened.  No state short-cuts
  QUEUED to COMPLETED.
- CANCELLED from RUNNING is only reachable when the backend supports
  cooperative cancellation; otherwise the request completes or fails
  normally and `cancel()` returns False — truthfully.

## Scheduler contract

`ExecutionScheduler.submit(request, backend)` → `ExecutionHandle`.

- **Routing stays with the caller**: the backend is passed explicitly, so a
  scheduler can never silently re-route work or fall back across backends.
- **Bounded admission**: overload raises `OverloadError` at submit; queues
  never grow without bound and never drop work silently.  Saturation is a
  documented, retryable response.
- **Cancellation before dispatch is absolute**: a cancelled queued job is
  never dispatched.  Cancellation of running work is cooperative.
- **Metrics** (`SchedulerMetrics`) distinguish submitted, rejected,
  completed, failed, cancelled, expired, plus queued/active gauges.  FIFO
  first; priority scheduling only with a measured need (issue #27 non-goal).
- **Non-goals** for v1: distributed scheduling, a queue daemon/broker,
  remote backends.

### Implementations

Both pass the same conformance suite — that interchangeability *is* the
contract:

- **`DirectScheduler`** — executes inline at submit; no queue, so nothing
  expires and `cancel()` is truthfully `False` (work already ran).
- **`BoundedFifoScheduler`** — bounded FIFO queue (`queue_max`), `concurrency`
  workers, optional per-client queued-work cap
  (`metadata['client']`, `max_per_client`).  Specifics:
  - **Expiry is checked at dispatch, not on a timer.**  An item whose
    deadline passed while queued transitions EXPIRED when a worker pops it
    and is never dispatched.  Dead slots keep their queue position until
    popped — simple, FIFO-honest, documented.
  - **Per-client cap bounds queued backlog** (running work is bounded
    globally by `concurrency`), so one campaign cannot monopolize the queue
    while others still get in.
  - **`shutdown(drain_timeout)`** cancels all queued work (returned count),
    lets running work finish up to the timeout, and refuses further
    submissions with `OverloadError`.

## Backend contract

`InferenceBackend.capabilities()` + `execute(request)` + `supports(request)`.

- **No silent fallback**: if the requested device cannot execute, raise
  `DeviceUnavailableError` — never execute on a different device and report
  the requested one.  An NPU-only request must never silently run on CPU.
- **Failure isolation**: one request's exception must not break the next.
- **Truthful results**: real token counts, real finish reason, real
  execution device.
- `supports()` is the fail-fast admission check (model + explicit device
  preference); per-request constraints (prompt length, KV window) override
  it to reject at admission rather than mid-execution: `False` for
  model/device mismatches, a raised `ExecutionError(INVALID_REQUEST)` with
  the specific reason when the model matches but a constraint is violated.
  Schedulers count both as admission rejections and preserve the reason.
- **Cooperative cancellation** (`cancel(request_id)`, default `False`):
  only backends advertising `capabilities().supports_cancellation` can
  interrupt running work, and only when the request has not already
  finished.  A `True` return means the interruption was *requested in
  time* — the handle may still report COMPLETED if execution won the race;
  callers re-check state.

## Protocol adapters (issue #28, thinkpad-p1-gen8 #24)

`accelerator.adapters` translates OpenAI Chat Completions and Anthropic
Messages payloads to/from the normalized request/result — pure functions,
no HTTP; the serving layer owns transport.  The rules:

- **Usage is never estimated.**  `usage` fields come from the result's
  tokenizer-true `prompt_tokens`/`generated_tokens`; if a backend did not
  provide them, rendering raises rather than guessing (`len(text)//4`-style
  estimates are forbidden).  Backends MUST set `prompt_tokens`.
- **stop/finish reasons are reported, never defaulted.**  END_TURN →
  `end_turn`/`stop`; MAX_TOKENS and LENGTH (capacity stop) →
  `max_tokens`/`length` — a capacity stop is a length stop in both
  protocols, never a natural turn.
- **Streaming is refused, not faked.**  `stream: true` gets a structured
  400 stating the backend is non-streaming.  Delivering the whole
  generation as one pseudo-delta hides real first-token latency and is a
  contract violation (thinkpad #24).
- **Malformed input is a structured 400** (`AdapterError` carries the
  status and protocol-shaped body) — never an unhandled exception.
  Non-text content blocks are refused explicitly, not silently dropped.
- Contract execution errors map to protocol responses via
  `http_status_for`/`error_body` (INVALID_REQUEST 400, UNSUPPORTED_MODEL
  404, OVERLOAD 429, DEVICE_UNAVAILABLE 503, BACKEND_FAILURE 500, TIMEOUT
  504).

## Embeddings (ensemble embedder migration)

`EmbeddingRequest` (texts, mode, model, deadline) and `EmbeddingResult`
(embeddings, dimensions, backend/device, timings) mirror the generation
model, with the same rules:

- **Shape truth**: a result's vectors must match the request's text
  count and the declared `dimensions`; no silent padding or trimming.
- **Mode is explicit** (`DOCUMENT`/`QUERY`): backends apply the mode's
  conventions (nomic prefixes) and results record what ran.
- **Admission is honest**: batch limits (`max_texts`, `max_text_chars`)
  are checked in `supports()` and raise with the specific reason; an
  unavailable device raises `DEVICE_UNAVAILABLE` — never a silent CPU
  fallback (the embed runtime's fail-closed behaviour, now contractual).
- **Same schedulers**: `EmbeddingBackend.execute` delegates to `embed`,
  so `DirectScheduler` and `BoundedFifoScheduler` drive embed work
  unchanged — bounded admission, expiry spanning queue wait,
  cancellation, and metrics all apply. The schedulers accept
  `REQUEST_TYPES` (generation and embedding requests).

The conformance suite is
`accelerator.testing.EmbeddingBackendConformanceMixin`.

## Streaming

v1 execution is **non-streaming**; `BackendCapabilities.supports_streaming`
defaults to False.  Adapters must not pretend to stream: waiting for the
full generation and emitting it as one delta is not streaming (thinkpad
p1-gen8 #24).  Adapters therefore REFUSE `stream: true` with a structured
400 until real incremental delivery exists.  When a backend declares
streaming support, the result/handle semantics for incremental delivery
will be added to *this* document first.

## Observers

`ExecutionObserver.on_event(ExecutionEvent)` — lifecycle and timing facts.
Emitters isolate themselves: an observer exception is logged and dropped,
never propagated into execution.  Observers never gate execution.

## What this deliberately is not

- A plugin framework or dependency-injection container.
- A distributed scheduler or queue service.
- A rewrite trigger: existing adapters migrate incrementally, keeping their
  external protocol contracts unchanged (issue #28).
