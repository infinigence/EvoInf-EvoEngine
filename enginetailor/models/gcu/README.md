# Enflame GCU target

Qwen3-8B on Enflame GCU via `torch_gcu` (`device='gcu'`). The frozen oracle is
the unchanged PyTorch eager forward on CPU; the candidate is the same
`Qwen3` model loaded onto `gcu`. Both consume the same local HF snapshot.

The snapshot is supplied by `--model-dir` or `ENGINETAILOR_MODEL_DIR`.

## Source map

| Source | Responsibility |
| --- | --- |
| `contracts.py` | immutable workload, snapshot identity, agreement, precision probe, benchmark result |
| `snapshot.py` | local snapshot manifest/sha256, weight dtype check, tokenizer loading |
| `variants.py` | candidate declarations and the shared registry |
| `runtime.py` | per-device synchronize, availability, environment manifest |
| `runner.py` | CPU/GCU session load, teacher-forced agreement, int64 probe, decode benchmark |
| `gate.py`, `bench.py` | acceptance and timed execution entry points |
| `family.py` | manifest consumed by gate_registry/guard/oracle scanner |

## Gate semantics

The gate prints exactly one `GATE PASS`/`GATE FAIL` line (or `CONTROL PASS`/
`CONTROL FAIL` under `--negative-control`) and exercises:

1. int64 precision probe: `int64(2**40+1)` on CPU vs GCU. torch_gcu has no
   int64 support and downcasts to int32, so this stage reports
   `KNOWN-LIMITATION`. It is logged for diagnosis but does NOT block
   qualification: Qwen3-8B token ids and positions stay within int32 range.
   The expected value is always the CPU reference, never the GCU output.
2. teacher-forced top-1: CPU eager oracle vs GCU candidate, bar 0.98. This is
   the qualification authority: GATE PASS/FAIL is decided by this stage alone.

The probe is kept visible so the platform limit is never forgotten. If a
future workload needs int64, revisit the decision to not gate on it.

## Status

CPU/fake contract coverage only in this checkout. Correctness and performance
qualification require running gate and bench on the GCU host with the pinned
snapshot.
