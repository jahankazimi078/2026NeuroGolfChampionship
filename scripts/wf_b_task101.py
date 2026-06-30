"""Task 101 builder (WIP / blocked on size).

DERIVED RULE (verified EXACT, 0/266 errors on train+test+arc-gen):

The input contains exactly one KEY and one or more TARGETS, all drawn with
colors 1 (shape) and 2 (anchors); background is 0. Output adds only 0->1 cells;
all original cells (incl. the key) are unchanged.

  * KEY: the connected color-1 shape together with its color-2 anchor cells.
    Key anchors = the set of color-2 cells reachable from any color-1 cell via
    8-connectivity through color-2 cells (transitive; max chain length here is
    tiny, so 2 dilation steps of the 2-mask seeded from the 1-shape suffice).
    There are 1 or 2 anchors, in an arbitrary relative arrangement (the anchor
    geometry is the "signature").
  * TARGETS: the remaining color-2 cells, forming solid NxN blocks (N in {1,2,3}).
    A target is a *placement of the (upscaled-by-N) key-anchor signature*: every
    key anchor maps to a solid NxN block, in the SAME relative arrangement as in
    the key (so a 2-anchor key produces a pair of NxN blocks; if the two scaled
    blocks are adjacent they visually merge into e.g. a 2x4 / 3x6 region).

  * PLACEMENT: for each exact match of the upscaled anchor signature against the
    target-only 2-mask (match := the upscaled anchor pattern is all-2 AND a
    1-cell border around it is 2-free, so the block scale is exactly N), upscale
    the key's color-1 shape by N and stamp those 1s into the output so the
    upscaled key origin lands on the matched location. Cells outside the active
    grid are clipped.

This is the genuine transformation (no lookup) and matches all 262 arc-gen
examples plus train/test.

SIZE STATUS: an exact opset-10 ONNX realization is NOT smaller than the current
model. The placement step is, for each scale N, a 2D cross-correlation of two
DATA tensors -- the per-N target-block "hit" map and the per-example upscaled
key-1 stamp (both depend on the input, so neither can be a constant Conv
weight). Realizing a data x data full 30x30-offset correlation under opset-10 /
fixed-static-shape accounting requires either a 900x900 Toeplitz intermediate
(810,000 bytes) or ~900 shift-accumulate intermediates -- both far exceed the
current model's cost (mem+params = 212,098). Up to 3 independent placements per
scale rule out a single argmax-offset shortcut, and NonZero/TopK extraction is
disallowed (dynamic shapes break the memory accounting). The current model
already implements this rule via a ScatterElements offset mechanism; without its
source a strictly-smaller, still-general reconstruction was not achieved.
"""
raise SystemExit(
    "task101: rule derived and verified (0/266) but no opset-10 ONNX "
    "realization smaller than current cost 212098 was found; see module docstring."
)
