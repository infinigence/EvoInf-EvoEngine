# Qwen3-8B BF16 / one Enflame L600 / correctness-first bring-up

This preset fixes the checkpoint content identity, hardware class, dependency
envelope and question protocol. Hardware facts and benchmark numbers on this
target require a signed real-machine receipt; do not claim qualification until
the receipt is signed.

## Target identity

- `chip_target_id`: `(gcu, L600, driver 4.1.11 + EFSMI 4.1.5, bf16, Qwen3-8B, b1 greedy)`
- device: 1x Enflame L600 (GCU, 147456 MiB / 144 GiB), bf16, single card, `ENFLAME_VISIBLE_DEVICES=0`
- runtime: TopsRider / `torch_gcu` (vendor image), Python 3.12
- checkpoint: `Qwen/Qwen3-8B` revision `b968826d9c46dd6066d109eabc6255188de91218`,
  content manifest `eb5e39a91f21f2a4971a37717a8246f5fc80b0e763460fd5f0675e479cb9bcc4`;
  the local snapshot directory is supplied by `--model-dir` or `ENGINETAILOR_MODEL_DIR`
- gate/bench: `enginetailor.models.gcu.gate` / `.bench` (see `enginetailor/models/gcu/README.md`)
- TASK.md front matter must declare `gate_module: enginetailor.models.gcu.gate`,
  `gate_command: "python -m enginetailor.models.gcu.gate"`,
  and `precision: bf16`; the default gate fallback is the CUDA `enginetailor.models.qwen3.gate` and is invalid here.

The directory name `qwen3-4b-gcu-s60-...` is a historical recipe id, not a hardware or model assertion.

## Correctness gate (owner supervised, before any optimization)

Follow `tasks/TEMPLATE.bringup.md`. The oracle is the frozen eager forward; it must be cross-checked against the HF reference as a number in RESULT.md. Gate must print exactly one `GATE PASS`/`GATE FAIL` line; `--negative-control` must print `CONTROL PASS`.

GCU-specific checks that the gate must cover:
- `DUsed` from the `efsmi` dashboard is device utilization, not memory used. Memory used comes from `efsmi -q -d MEMORY` `Used Size`.
- `torch_gcu` implicitly downcasts int64 to int32 (CONFIRMED on real machine: `int64(2**40+1)` returned `1`, with `UserWarning: GCU not support Long use Int replace`). The gate MUST include a large-int64 case whose expected value comes from the CPU reference, never from the GCU output; a gate that omits this case is incomplete.
- Distributed backend is `eccl`, never `nccl`.
- Device/Logic id may differ and DRS instances may exist; pin the card by UUID + PCIe BDF.

## Benchmark board

B1 PP4096/8192 and TG128, warmup 2 / repeats 5, exclusive card lock. `median_ms_per_token` with all five samples retained. Noise budget is established by real-machine A/A before claiming a WIN.

## Acceptance

ENABLE = pinned-env closure green + exact checkpoint load + HF cross-check reported + family gate PASS + corrupt-output control PASS + median5 baseline + stage profile. Any WIN requires five alternating AB/BA pairs, every primary pair strictly positive, plus one independent five-pair session on the same base/candidate.
