#!/usr/bin/env python3
"""Task 294 minimal-rebuild investigation -> NEGATIVE RESULT (cannot beat 910).

RULE (verified 265/265 numpy, train+test+arc-gen):
  All grids are exactly 10x10 (placed top-left of the 30x30 frame). Input colors
  are only {0,5}. Every filled (=5) cell whose 4 von-Neumann neighbours are ALSO
  filled becomes colour 2 (interior fill / erosion-by-cross); everything else is
  identity. Output colours are only {0,2,5}.

      interior(r,c) = f[r,c] & f[r-1,c] & f[r+1,c] & f[r,c-1] & f[r,c+1]
      out = in, with interior cells recoloured 5 -> 2

CURRENT MODEL (best_solution/runs/53590541): a SINGLE trained Conv,
  input(1,10,30,30) -> output(1,10,30,30), W=(10,10,3,3), B=(10), pads=[1,1,1,1].
  mem = 0 (no intermediate tensors), params = 900 + 10 = 910, points 18.1866.
  This is already the structural floor for "one Conv straight onto the free input":
  Cout=10 (output must be 10 channels), Cin=10 (input has 10 channels), kernel 3x3
  (the rule reads the 4 orthogonal neighbours) -> 10*10*3*3 = 900 weights forced.

WHY 910 CANNOT BE SAFELY BEATEN:

1. Drop the bias (-> 900)?  INFEASIBLE.  Trained each output channel as an
   independent no-bias linear threshold over the 18-dim (ch0,ch5) x 3x3 patch on
   the 180 unique patches (grid + 1-ring of pad).  Channels 0 and 5 ARE no-bias
   separable, but channel 2 (interior) is NOT:
     - interior needs  orth_sum(ch5)==4 -> >0,  border orth_sum<=3 -> <=0
       (a margin-1 threshold on orth_sum, requires an additive constant == bias).
     - A boundary pad cell just below the grid edge reads one filled grid cell
       (orth_sum(ch5)=1) and has centre ch0=ch5=0, so the in-grid "gate"
       (ch0_c+ch5_c) is 0 and cannot cancel the positive orth term -> channel 2
       fires in the pad region unless a true (negative) bias is present.
   => the bias is load-bearing on channel 2; no-bias is impossible.  Confirmed by
   180-patch perceptron: ch0 ok, ch5 ok, ch2 = 1 unavoidable error.

2. Shrink Cin via a Slice to channels {0,5} (the only informative channels)?
   The conv must see the full 30x30 padded field (to suppress the pad ring exactly
   like the trained model), so a full-spatial 2-channel slice is (1,2,30,30) f32 =
   7200 B >> 910.  Cropping the slice to the (constant) top-left 10x10 grid gives
   (1,2,10,10) f32 = 800 B, plus W=(10,2,3,3)=180 + B=10 -> 990 > 910, AND the
   conv-with-pads then bleeds grid-edge signal into the 1-ring pad cells (the same
   channel-2 problem) which is only borderline suppressible.  Either way >= 990.

3. Crop to ch5 only -> (1,1,10,10) f32 = 400 B, W=(10,1,3,3)=90.  Cheap, but then
   background (channel 0) is undetectable: an isolated in-grid bg cell and a pad
   cell both present an all-zero ch5 neighbourhood, so conv(=bias) is identical for
   both -> channel 0 cannot be made >0 in-grid yet <=0 in pad.  Channel 0 needs the
   ch0 input plane (or a 900-element positional constant), which re-adds >= 400 B.

4. Produce output via a cropped 10x10 pipeline + Pad?  The final 10-channel
   intermediate (1,10,10,10) before the Pad is 4000 B (f32); the only nodes that
   write straight into the FREE 'output' tensor with no big intermediate are
   (a) Conv -> (1,10,30,30) [forces Cin=10 on the free input -> 900 params] or
   (b) Equal(code(1,1,30,30), range) -> the code intermediate alone is ~900 B and
   still needs a conv/slice to build it.  Every alternative exceeds 910.

CONCLUSION: status=failed.  The existing single-Conv (cost 910, mem 0) sits at the
structural minimum for an exact, transfer-safe model of this rule; no graph that is
both exact on all examples and < 910 was found.  No ONNX written (would be a
regression / risk).  Rule itself is principled and would transfer if a cheaper
exact encoding is ever discovered.
"""
import sys
import json
import numpy as np

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
TASK = 294


def rule(grid):
    """interior fill: a filled cell with all 4 orthogonal neighbours filled -> 2."""
    g = np.asarray(grid)
    out = g.copy()
    f = (g != 0)
    H, W = g.shape
    interior = np.zeros_like(f)
    interior[1:-1, 1:-1] = (
        f[1:-1, 1:-1] & f[:-2, 1:-1] & f[2:, 1:-1] & f[1:-1, :-2] & f[1:-1, 2:]
    )
    out[interior] = 2
    return out


def verify():
    d = json.load(open(f"{ROOT}/data/raw/neurogolf-2026/task{TASK}.json"))
    exs = d["train"] + d["test"] + d["arc-gen"]
    ok = sum(int(np.array_equal(rule(e["input"]), np.array(e["output"]))) for e in exs)
    print(f"rule exact: {ok}/{len(exs)}")
    assert ok == len(exs)


if __name__ == "__main__":
    verify()
    print("NEGATIVE RESULT: single-Conv (910, mem 0) is the structural floor; "
          "no exact graph < 910 found. No onnx written.")
