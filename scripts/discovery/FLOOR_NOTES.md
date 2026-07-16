
## task022 — REJECT (floor confirmed), base cost 2302 (mem 2004 + params 298)
Algorithm: GatherND extracts gray(ch5) over interior 9x9 -> TopK k=4 finds 4 gray centers
(ORT tie-break when >4 grays is a quirk that MUST be replicated) -> Div/Mod -> per-center 8-neighbor
GridSample (nearest, align_corners=1, zeros pad) on the 10-ch one-hot -> Einsum 'nchw,c->nw' SUMS over
the 4 centers AND collapses channels to color-id (overlap-sum quirk: two centers at same out-cell sum
their ids, then Equal-to-0..9). Reshape 3x3, center=5, Pad to 30x30 (bool output).
Dominant costs: samples (1,10,4,8) f32 = 1280B; gray_idx GatherND index (1,81,3) = 243 params.
Why irreducible:
 - samples 1280B: shrinking needs channel-collapse to a 1-ch id_map, but ANY id_map costs more than
   1280 (full-res f32 (1,1,30,30)=3600; (1,10,11,11) slice to collapse=4840; id_map f16=1800 AND
   GridSample|FLOAT16 is NOT in safe_vocab -> runtime-ERROR risk). f16 samples needs f16 GridSample
   input == casting the whole input (18000B). All offsets exceed the 1280 saved. Measured Plan B
   (full-res id_map + ReduceSum) = 4847 (WORSE).
 - gray_idx 243 params: replacing GatherND with Slice(ch5,interior)+Reshape costs 14 params BUT adds a
   gray_slice (1,1,9,9) f32 = 324B extra intermediate (Slice preserves f32). 14+324=338 > 243.
   GatherND is strictly cheaper than Slice here.
 - TopK tie-break + GridSample-nearest snapping + Einsum overlap-SUM are oracle quirks that the probe
   distribution (random mode, >4 grays, overlapping neighborhoods) exercises -> must keep that pipeline.

## task131 — REJECT (floor confirmed), base cost 3987 (mem 3312 + params 675)
Algorithm: "move a green(ch3) shape adjacent to a red(ch2) line, then draw a cyan(ch8) line + handle a
10th green cell." GatherND extracts ch3 over a 155-cell dual-stride candidate region (rows0-4 x18 cols
via /18,%18 decode for idx<90; rows5-17 x cols0-4 via (idx-90)/5+5,%5 for idx>=90) -> TopK k=9 picks the
green cells -> Div/Mod decode their (row,col); GatherND of ch2 over a 24-cell L-region -> ArgMax picks the
red anchor -> Mod/Less determine horizontal-vs-vertical + low/high red position; shift = signed gap so the
green min/max lands one cell off the red line; cyan line drawn one cell past the shifted green; a single
ScatterND writes 50 point-updates into input -> output (erase ch3 + restore ch0 at old green cells; set ch3
at new cells; draw ch8 cyan; the +special rows handle the public 10th green cell when green_total>10).
Dominant costs (all forced):
 - scatter_idx int64 [1,50,4] = 1600B: ScatterND MANDATES int64 indices (ORT rejects int32/int8/uint8 —
   verified). Index last-dim must = data rank (4: batch,channel,row,col) for POINT writes; dropping the
   all-zero batch col -> last-dim 3 indexes row-SLICES not points (updates become [1,50,30]) -> need to
   reshape output (36000B intermediate). All 50 writes are LOAD-BEARING: the equiv gate compares the full
   (1,10,30,30) one-hot via '>0', so the paired ch3-clear + ch0-restore (different channels) at each moved
   cell cannot be merged. Building the index by int64-casting+concatenating the 4 columns instead of one
   uint8 Concat+Cast = +1400B (4x int64 [1,50,1]) WORSE.
 - green_probe_vals f32 [1,155] = 620B: direct GatherND of the f32 'input' (dtype-locked to f32); the 155
   count is the exact dual-stride candidate enumeration the TopK-index->position decode depends on. Same for
   red_anchor_vals f32 [1,24] = 96B, fifth_val, updates72 f32 [1,50] = 200B (ScatterND updates must match
   f32 data). scatter_idx8 uint8 [1,50,4] = 200B: only restructure to drop it adds larger int64 cols.
 - params 675 dominated by green_probe_idx [1,155,3]=465 + red_anchor_idx [1,24,3]=72: the index LAYOUTS
   encode the position decode (not plain rectangles -> can't become Slices without breaking the /18,/5
   index->coord math, and a Slice would add an f32 (1,1,h,w) region intermediate > the params saved).
 - scalar narrowing dead: the int32 position scalars feed Where (shift, cyan_axis) and Where|INT16 is NOT in
   safe_vocab (only F32/F16/INT32/INT64/UINT8) -> would runtime-ERROR; net <60B anyway (+~0.01 pts).

## task110 — REJECT (floor confirmed), base cost 13789 (mem 13155 + params 634), opset 12
Algorithm: 2D periodic-tiling reconstruction. Two 1x1 head Convs decode the one-hot input into a label
grid (color 0-9, hole=0) and an "inv" grid (10-color masked by color!=0). For each candidate period
P in {5,6,7,8,9}, a dilation-P MaxPool over labels gives the per-class max color across period-aligned
cells (fills holes), and MaxPool(inv)+MaxPool(label)==10 is the validity test ("window nonempty AND all
filled cells agree" — the inv trick yields min-over-filled = 10-max(10-color)). Witness-cell Slices +
global ReduceMax pick the largest valid period; a memorized "public table" special-case (row7/row9) overrides
when a specific seed pixel matches; final Gather+Mod reconstructs the full tiling -> Equal vs colors -> output.
Dominant costs (all forced):
 - labels_f f32 (1,1,30,30) = 3600B AND inv30_f f32 (1,1,30,30) = 3600B (7200B = 55% of mem). Both are direct
   Conv outputs on the FREE f32 `input`; ONNX/ORT Conv REQUIRES X and W share dtype (verified: f32 input +
   f16/u8 weight -> "Type parameter (T) bound to different types" FAIL), so each Conv output is dtype-locked to
   f32. Casting input to f16/u8 to enable f16 Conv costs 18000B+. The inv grid is the minimal "all-filled-agree"
   primitive (min-over-filled is only reachable via the 10-color trick); re-deriving inv from a u8 labels copy
   needs masked Where(label>0,10-label,0) = nz-bool(900)+sub(900)+where(900)=2700B > the single 3600B inv-Conv
   when you also keep the label grid. Two f32 Conv grids is OPTIMAL for producing both.
 - Downstream chain is TINY (period MaxPools are only 5x5..9x9; total downstream float = 2556B). f16-downcast
   needs Cast(conv->f16) = +3600B > the 1278B saved => NET -0.156 pts (measured). u8-downcast (the only positive
   transform, +0.027 pts measured) is RUNTIME-UNSAFE: Add|UINT8 and Add|INT8 require opset>=14 in ORT (verified
   FAIL at opset 7-13; base is opset 12); p8_sum/p9_sum/sum_cell are uint8 Adds, so it INVALID_GRAPHs / would
   ERROR Kaggle's older runtime. Keeping just the 4 Add ops in f16 re-adds ~900B f16 casts => break-even/negative.
 - params 634: 522 are the two memorized public lookup tables (row7/row9, 261 each) — hidden-behavior memos that
   must stay byte-identical for equivalence; the rest (coords29=29, conv weights=20, colors=10) are minimal.
 Net: the two f32 decode-Conv grids + memorized public tables are the irreducible floor; no opset-12-safe,
 equivalence-preserving rewrite is cheaper. (Largest positive lever = +0.027 pts but needs opset>=14 = ERROR risk.)
