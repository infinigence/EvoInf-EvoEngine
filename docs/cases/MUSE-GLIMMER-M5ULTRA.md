# Muse Glimmer 1.5 30B on Apple M5 Ultra

Enabling DFlash-2 in oMLX 0.8.8 reduced median server time per output
token from **19.055 to 7.244 ms** on one short chat request. The separate
native ApxInf experiment reached **192.798 tok/s** on independent
verification, below its required **more than 200 tok/s**. The two tests
used different prompts, runtimes and clocks. Their numbers cannot rank
the runtimes.

Both experiments used the text path on an M5 Ultra with 80 GPU cores and
96 GB of unified memory. The target was
`seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` at revision
`08e9b81b9b2f354f0267dbba527c294e13d961f3`, with affine Q4 groups of 64.
The drafter was the matching QAT INT4 DFlash-2 checkpoint. See the
[verification guide](../../enginetailor/models/muse_glimmer/README.md)
for the checkpoint layout, dependencies, commands and controls.

## An optional oMLX setting

The reference kept DFlash off. The second server used adaptive verification
with a block size of eight and no further quantization of the draft.
Both servers ran at batch one, temperature zero, top-p one and seed 1234,
with a 128-token limit and EOS stopping disabled.

The [gate](../../enginetailor/models/muse_glimmer/dflash_gate.py) checked
three short factual questions on both servers. Each answer had to contain
the required text in its content or reasoning. Both servers passed all
three checks. A deliberately mismatched request passed none. This test
can miss a wrong claim elsewhere in the answer. It establishes neither
token identity nor general answer quality.

Only the first question was timed. After one discarded warmup per server,
12 pairs alternated which server ran first. Each observation divided
server-reported generation duration by the number of completion tokens
minus one. The table compares the two medians. Spread is the range of the
12 candidate-to-reference ratios divided by their median.

| Comparison | Reference (ms/token) | Second server (ms/token) | Change | Spread |
|---|---:|---:|---:|---:|
| Both off | 19.055 | 19.055 | 0.00% | 2.06% |
| DFlash on | 19.055 | 7.323 | −61.57% | 1.90% |
| Independent repeat with DFlash on | 19.055 | **7.244** | **−61.98%** | 2.59% |

The off/off check allowed a 1.5% difference in either direction. Enabling
DFlash required at least 5% lower time per token. Each comparison allowed
at most 5% spread and a 5% drop in the prefill proxy when available.
Prompt tokens divided by time to first token rose 7.69% on the independent
repeat. The **2.63×** ratio applies only to the timed generation interval.
This result leaves the serving default unchanged.

## Where the native Metal experiment stopped

The native test used a raw five-token prompt and a draft block size of
eight. Weights stayed warm and each request started with a fresh cache.
After one warmup, the gate took the median of six rates. Each rate
counted 127 timed tokens after prefill and the first of 128 outputs.

One change reduced target verification calls from 23 to 22 and verified
rows from 364 to 348 in separate diagnostic traces. On one programming
prompt, calls instead rose from 37 to 51. The best independent speed
check still failed at 192.798 tok/s. The ordinary greedy check covers
32 token IDs and cannot certify the speculative output. No native
candidate qualified for deployment.

[ApxInf PR #318](https://github.com/infinigence/ApxInf/pull/318) describes
a separate text-generation interface. Running the native gate requires
the external evaluation build with the `ids` and `bench` commands described
in the verification guide.

## What to measure on another model

- [Check draft key positions](../../recipes/speculative-draft-pending-kv-position-alignment.md)
  before tuning the proposer. A pending key belongs at its original position.
- [Count calls over a complete request](../../recipes/speculative-tree-net-verify-pass-accounting.md).
  Later corrections can erase an early advantage.
- [Measure lower-bit draft kernels](../../recipes/sub4-draft-requantization-on-native-q4.md)
  on the intended device. Both lower-bit alternatives slowed this Q4 path.
- [Reuse compiled regions by shape](../../recipes/mlx-shape-specialized-speculative-verify-graph.md)
  and count first-use traces separately from steady-state calls.
