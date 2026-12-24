# accelerator

Vendor-neutral inference and execution contracts for FlossWare accelerator
backends — the shared foundation the accelerator repos are built on:

| Repo | Role |
|---|---|
| **accelerator** (this repo) | Contracts, schedulers, routing, protocol adapters, fakes + conformance suites |
| [accelerator-npu](https://github.com/FlossWare/accelerator-npu) | Intel NPU backends (OpenVINO GenAI / NPUW) |
| [accelerator-gpu](https://github.com/FlossWare/accelerator-gpu) | Intel GPU backends (OpenVINO GPU, Vulkan/Ollama) |
| [accelerator-serving](https://github.com/FlossWare/accelerator-serving) | Reference HTTP serving stack on these contracts (Anthropic + OpenAI endpoints) |
| [thinkpad-p1-gen8](https://github.com/FlossWare/thinkpad-p1-gen8) | Machine-specific config, validation, benchmarks, packaging |

Design issues: [thinkpad-p1-gen8 #26–#30](https://github.com/FlossWare/thinkpad-p1-gen8/issues/26).
The contract document — the authority for all semantics — is
[docs/contracts.md](docs/contracts.md).

## The three rules every implementer must know

1. **Discovery ≠ readiness ≠ execution.**  A device being present, a
   runtime being initialized, and a request actually executing on that
   device are three different facts, reported separately.  Only a completed
   result's `executed_on` proves execution.
2. **No silent fallback.**  A backend that cannot serve the requested
   device raises `DeviceUnavailableError`; it never executes elsewhere and
   reports the requested device.  Fallback is an explicit, observable
   routing policy, off by default.
3. **Truthful results.**  Token counts are real tokenizer counts, finish
   reasons reflect why generation actually stopped, and deadlines span
   queue wait *and* execution — expired queued work is never dispatched.

## Layout

```
accelerator/
  contracts/        request/result/error model, backend/scheduler/registry/
                    device/observer interfaces, the state machine
  fakes.py          deterministic FakeBackend / FakeDeviceProvider /
                    FakeModelRegistry (also executable examples)
  schedulers/       DirectScheduler, BoundedFifoScheduler (issue #27)
  routing.py        Router + explicit, observable fallback policy (#28)
  adapters/         OpenAI + Anthropic protocol translation (#28; thinkpad #24)
  contracts/
    embeddings.py   EmbeddingRequest/Result/Backend (+ fakes, conformance):
                    embedders ride the SAME schedulers as generation
tests/
  test_conformance_backend.py    the suite any backend must pass
  test_conformance_scheduler.py  the suite any scheduler must pass
  test_contracts.py              state machine + deadline + fakes
  test_routing.py                no-silent-fallback + fallback observability
  test_adapters.py               honest usage/stop-reason + structured 400s
  test_embeddings.py             embedding contract + scheduler reuse
```

Stdlib only; Python ≥ 3.10; no hardware required for any test.

## Quick start

```python
from accelerator import InferenceRequest
from accelerator.fakes import FakeBackend
from accelerator.schedulers import DirectScheduler

sched = DirectScheduler()
handle = sched.submit(
    InferenceRequest(request_id='r1', model='fake-model',
                     prompt='hello', max_new_tokens=8),
    FakeBackend())
handle.wait()
print(handle.result().text)          # 'fake output'
print(sched.metrics().snapshot())    # {'submitted': 1, 'completed': 1, ...}
```

## Testing

```
python3 -m pytest tests/ -v        # or: python3 -m unittest discover -s tests
```

Backend and scheduler implementations in sibling repos parameterize
`BackendConformanceMixin` / `SchedulerConformanceMixin` over their real
implementations; the fake-backed runs in this repo are the reference.

## Status

- [x] Contracts + state machine + error taxonomy (#26)
- [x] DirectScheduler reference implementation
- [x] BoundedFifoScheduler: bounded admission, per-client caps, expiry at
      dispatch, cooperative cancellation (#27)
- [x] Fake backend / device provider / model registry
- [x] Backend & scheduler conformance suites (both schedulers pass the same one)
- [x] Routing policy + explicit, observable fallback (#28)
- [ ] OpenAI / Anthropic protocol adapters migrated from thinkpad-p1-gen8 (#28)
- [ ] NPU / GPU backends extracted (#29, #30)

## License

[MIT](LICENSE) — FlossWare.
