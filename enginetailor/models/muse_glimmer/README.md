# Muse Glimmer 1.5 30B on M5 Ultra

This package registers four verification tools for the text model. MLX,
mlx-lm, oMLX and ApxInf supply the actual execution paths. This package has
no serving default, Runtime Host loader or qualified deployment bundle.
The tools ship on `main` and `base-metal`.

| Module | Input and reference | What a pass covers |
|---|---|---|
| [gate](gate.py) | Layer 0 gate, up and down projections. Dequantize the same stored weights in FP32 and multiply in FP32. | BF16 output, relative L2 at most 0.01 and relative max error at most 0.02. Times one pass through the three projections at one row. |
| [decode_gate](decode_gate.py) | Fresh cache per traversal of a short chat prompt through `mlx_lm.generate_step`. | Stable reference, identical 32 greedy IDs, complete rounds and at most 5% prefill regression. The first token is excluded from decode time. |
| [dflash_gate](dflash_gate.py) | Two local oMLX 0.8.8 servers. The reference always has DFlash disabled. | Three factual spans on each arm, paired server timing and the [configured limits](dflash_workload.py). |
| [apxinf_gate](apxinf_gate.py) | External Cargo example with the evaluation interface below. | `quality` checks 32 ordinary greedy IDs. `speed` adds a strict median above 200 tok/s. |

The [family manifest](family.py) specifies flag values, protected files and
frozen stock functions. All four use `mlx_affine_q4_g64`. Projection and
decode candidates initially call the stock paths. Operator agreement, an
A/A calibration or a span check alone cannot qualify a new optimization.
Review full answers on the intended workload and run the independent gate
and its negative control before selecting a candidate.

## Prepare local inputs

Use a target environment with MLX 0.32.5 and mlx-lm 0.32.2 for the first
two checks. Put the checkpoints in the following layout. Keep the supplied
licenses and usage policies with each snapshot. Weights are external.

```text
$ENGINETAILOR_MODEL_DIR/
  Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit/
    config.json
    model.safetensors.index.json
    ...shards and tokenizer files...
  Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit/
    config.json
    model.safetensors
```

The default parent is `$HOME/ApxInf-Model`. Set it explicitly when using
another directory. Check the supplied `SHA256SUMS` in each snapshot before
running. DFlash requires the second folder. The two in-process MLX gates
also accept a direct snapshot path.

## Run the MLX checks

From the repository root, use the shared Metal lock for device work.
Choose a machine with enough free unified memory for the requested check.
The following shell function is for manual runs outside a campaign.

```bash
export ENGINETAILOR_MODEL_DIR="${ENGINETAILOR_MODEL_DIR:-$HOME/ApxInf-Model}"
run_muse_check() {
    python -m orchestrate.lock_run --lock "${ENGINETAILOR_ACCELERATOR_LOCK:-/tmp/enginetailor-metal.lock}" -- \
        python -m "enginetailor.models.muse_glimmer.$1" "${@:2}"
}
run_muse_check gate --candidate-variant=stock --repeats=12
run_muse_check gate --negative-control
run_muse_check decode_gate --candidate-variant=stock --repeats=6
run_muse_check decode_gate --negative-control
```

The projection control shifts the quantization groups. The decode control
corrupts cached values after prefill. For each, check for `CONTROL PASS`.
The decode instrument also accepts `--positive-control` for a calibrated
device-side timing check.

## Check the oMLX option

Set `ENGINETAILOR_OMLX_PYTHON` to the absolute Python executable in the
oMLX 0.8.8 environment. The default is `$HOME/.venvs/omlx-0.8.8/bin/python`.
The two servers use loopback ports 8330 and 8331. Provide a fresh, dedicated
settings directory. The gate writes server settings and logs there.

```bash
export ENGINETAILOR_DFLASH_BASE="$(mktemp -d)"
run_muse_check dflash_gate --candidate-variant=stock --repeats=12
run_muse_check dflash_gate --candidate-variant=candidate --repeats=12
run_muse_check dflash_gate --candidate-variant=candidate --negative-control
```

The first command checks DFlash off against itself. The second enables
adaptive verification with block size eight and no extra draft quantization
on the candidate server. A separate `--positive-control` checks that an
injected client delay stays out of the server metric. The gate waits for
preload and checks the drafter log before timing. Spans may appear in
either content or reasoning. This check can miss omissions elsewhere in an
answer.

## Check an external ApxInf build

Use a reviewed external Git worktree. Set `ENGINETAILOR_EXTERNAL_TARGET_REPO`
to its root and `MLX_ROOT` to the directory containing the MLX `lib/`
directory. The gate builds the `apxinf-model` example `muse_glimmer_greedy`
in release mode with the `mlx` feature. It keeps build products and a log
under `devlocal/muse-glimmer/` in that worktree.

| Required example invocation | Expected output |
|---|---|
| `muse_glimmer_greedy ids MODEL_DIR` | One `token_ids ` line followed by a JSON array of 32 ordinary greedy IDs for the raw text prompt `The capital of France is`. |
| `muse_glimmer_greedy bench MODEL_DIR` | One `samples ` line followed by six positive finite tok/s values in a JSON array. Discard one warmup, reset caches per request, and time 127 tokens after the first output of each 128-token generation. |

```bash
run_muse_check apxinf_gate --mode=quality
run_muse_check apxinf_gate --mode=speed
```

The raw prompt example in [ApxInf PR #318](https://github.com/infinigence/ApxInf/pull/318)
takes different arguments. A build that only provides that example cannot
run this protocol. The external evaluation build and speculative candidates
are outside this package. The ordinary ID comparison does not check all
tokens produced by a speculative benchmark.

The following control needs neither a checkout of ApxInf nor a device.
It checks rejection of a corrupted token and a below-threshold speed.

```bash
python -m enginetailor.models.muse_glimmer.apxinf_gate --mode=speed --negative-control
```
