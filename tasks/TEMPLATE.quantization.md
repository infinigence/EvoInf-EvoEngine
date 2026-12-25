---
task_contract_version: 3
worker_executor: hiker
change_class: candidate
source_change_paths: "enginetailor/backends/{{ADAPTER}}.py,tests/test_{{ADAPTER}}.py"
integration_policy: automated
model: "{{MODEL}}"
hardware: "{{HARDWARE}}"
workload: "{{WORKLOAD}}"
primary_metric: "{{PRIMARY_METRIC}}"
metric_direction: "{{DIRECTION}}"
benchmark_command: "{{BENCHMARK_COMMAND}}"
benchmark_repeats: 5
guardrail_command: "{{GUARDRAIL_COMMAND}}"
noise_budget: "{{NOISE_BUDGET}}"
win_bar: "{{WIN_BAR}}"
headroom_citation: "{{HEADROOM_CITATION}}"
budget_limit: "{{BUDGET_LIMIT}}"
gate_module: "{{GATE_MODULE}}"
gate_command: "{{GATE_COMMAND}}"
precision: "{{GATE_PRECISION}}"
fp8_baseline_attr: "{{FP8_BASELINE_ATTR}}"
quant_artifact_path: "targets/quantization/{{QUANT_ARTIFACT}}.json"
quality_contract_path: "targets/quantization/{{QUALITY_CONTRACT}}.json"
execution_platform: "{{EXECUTION_PLATFORM}}"
resource_policy: hardware-envelope
execution_oracle: same-quant-reference
quality_oracle: "{{QUALITY_ORACLE}}"
---

# TASK: training-free quantization of {{MODEL}} on {{HARDWARE}}

The front matter is the machine source of truth. Fill every placeholder and run:

```bash
python -m orchestrate.task_contract tasks/<file>.md --strict
```

## Fixed target

- Model/revision: exactly the source or base source pinned by the quant artifact.
- Hardware: {{HARDWARE}}; execution platform is `cuda` or `metal`.
- Workload: {{WORKLOAD}}.
- Performance bar: {{WIN_BAR}}, measured by the exact benchmark command.
- Resource rule: measured runtime peak may use the full currently allocatable
  hardware memory, but may not exceed it. Do not add a percentage reserve.
- Quantization is post-training/training-free only. Calibration/statistics,
  scale/zero-point/clipping selection, and search without backward are allowed.
  QAT, fine tuning, gradients, and optimizer steps are out of scope.

## Required evidence

1. Validate the artifact and resolve its pinned snapshot. If local weights are
   missing, download the exact revision and retain the snapshot receipt.
2. Select a compatible registered execution Adapter. Artifact format support
   alone is insufficient.
3. Run a slow reference using the same quantized values/layout and compare it
   with the optimized implementation. This is the execution oracle.
4. Run the repository gate exactly as declared. For CUDA FP8, retain the
   existing precision-matched dual-gate command and `fp8_baseline_attr`.
5. Evaluate the quant artifact against the separate quality contract. `parity`
   and `bounded` use the pinned base model; `absolute-floor` is only for imported
   weights without provable BF16 provenance.
6. Measure peak runtime memory and admit it directly against the detected CUDA
   VRAM or Metal unified-memory envelope.
7. Run the pinned performance benchmark. Final promotion requires all four:
   execution oracle, quality contract, hardware fit, and performance bar.

Adapter code may be merged default-off after execution correctness is proven.
Do not promote the quantized configuration to default-on until every required
evidence item passes.
