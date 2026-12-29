# Metal source provenance

`base-metal` is generated from `main`. The [Metal inventory](../base-manifest.metal)
lists its additions to the [generic base](../base-manifest.paths). See the
[branch guide](TARGET-LIFECYCLE.md#metal) for build and verification commands.

The [recipe index](../recipes/INDEX.md) contains reusable mechanisms and limits.
Historical case studies do not imply that a model ships with either base.
The [MetalInfer dependency](../environments/requirements-metalinfer.txt) pins
shared shader sources. Keep raw experiments and private replay inputs outside Git.

The [Muse Glimmer checks](../enginetailor/models/muse_glimmer/README.md)
use installed MLX or external engines. Their inclusion does not bundle
oMLX or ApxInf source for this model.

## Upstream versions

- [h3.c at 8974cc05](https://github.com/antirez/h3.c/tree/8974cc055ea9c02fcd14cc27dfda3e1027c05153) is the source for the [MiniMax-H3 changes](../enginetailor/models/minimax_h3/vendor/VENDOR.md).
- [oMLX at 5eeec775](https://github.com/jundot/omlx/tree/5eeec7757f83bfc99eeb87abe49686d00a0bba1f) is the source for the [Inkling-2 changes](../enginetailor/models/inkling2/vendor/VENDOR.md).

For new dependencies, pin an immutable upstream revision, retain the license
and store local changes as patches. Verify the reconstructed files against the
qualified source before removing a vendored copy. A repository link alone does
not reproduce a modified kernel. Keep offline builds independent of a live fetch.
