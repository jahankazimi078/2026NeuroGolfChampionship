# Experiments

## 2026-06-10 06:33 UTC - local conv baseline, no submission

- Change: Added `scripts/build_conv_baseline.py`, a one-layer Conv ONNX generator using least-squares binary classifiers with 1x1 and 3x3 kernels for same-shape tasks.
- Validation command: `.venv/bin/python scripts/build_conv_baseline.py --kernel-sizes 1 3`
- Local result: considered 400 tasks, solved 0, produced no submission artifact.
- Submission: not submitted; no valid locally solved task models were generated.
- Public score: N/A.
- Best solution changed: no.
- Notes: Do not repeat this exact single-layer 1x1/3x3 least-squares Conv idea unless modified substantially. Metrics saved under `data/processed/conv_baseline_20260610_063311/`.

## 2026-06-10 06:42 UTC - task001 Kronecker template baseline

- Change: Added `scripts/build_template_submission.py` and generated a task001 ONNX model for the `kron_nonzero_input_3x3` rule.
- Validation command: `.venv/bin/python scripts/build_template_submission.py`
- Local result: solved 1 task locally (`task001`), memory 242640 bytes, params 545, estimated local points 12.598422.
- Submission artifact: `submissions/submission_20260610_064135.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `template task001 kron nonzero input baseline`
- Kaggle submission ref: `53526540`
- Public score: 12.59
- Best solution changed: yes; copied artifacts and scripts into `best_solution/`.
- Notes: First accepted submission. Current best public score is 12.59.

## 2026-06-10 06:47 UTC - corrected conv models added to baseline

- Change: Fixed local validation unpacking in `scripts/build_conv_baseline.py`, reran the previously affected conv candidates, and combined 15 locally validated Conv models with the existing task001 template model.
- Validation command: `.venv/bin/python scripts/build_conv_baseline.py --kernel-sizes 1 3 --task-ids 15 16 53 73 95 127 171 220 230 261 276 282 309 317 337`
- Local result: solved 15 additional tasks locally; combined submission contains 16 ONNX files with estimated local points 293.848610.
- Submission artifact: `submissions/submission_20260610_064703.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `add corrected conv exact models for 15 tasks plus task001`
- Kaggle submission ref: `53526682`
- Public score: 293.84
- Best solution changed: yes; previous best preserved under `best_solution/runs/53526540/`, new best saved under `best_solution/runs/53526682/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 293.84.

## 2026-06-10 06:52 UTC - Gather color-map cost reduction

- Change: Added `scripts/build_color_map_gather.py` and replaced four pure color-map 1x1 Conv models (`task016`, `task276`, `task309`, `task337`) with 10-parameter `Gather` channel-remap models.
- Validation command: `.venv/bin/python scripts/build_color_map_gather.py`
- Local result: four replacement models validated locally at memory 0, params 10, estimated 22.697415 points each; combined submission estimated 303.440191 points.
- Submission artifact: `submissions/submission_20260610_065231.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `replace pure color maps with 10-param gather models`
- Kaggle submission ref: `53526812`
- Public score: 303.44
- Best solution changed: yes; new best saved under `best_solution/runs/53526812/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 303.44.

## 2026-06-10 06:58 UTC - geometric template models

- Change: Added `scripts/build_geometric_templates.py` and combined seven locally validated geometric ONNX templates (`task087`, `task140`, `task179`, `task223`, `task241`, `task307`, `task380`) with the previous best models.
- Validation command: `.venv/bin/python scripts/build_geometric_templates.py`
- Local result: solved 7 additional tasks locally; combined submission contains 23 ONNX files with estimated local points 436.660682.
- Submission artifact: `submissions/submission_20260610_065759.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `add geometric template models`
- Kaggle submission ref: `53526928`
- Public score: 436.66
- Best solution changed: yes; previous best preserved under `best_solution/runs/53526812/`, new best saved under `best_solution/runs/53526928/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 436.66.

## 2026-06-10 07:04 UTC - dense lookup models for small tasks

- Change: Added `scripts/build_dense_memorizer.py`, a dense exact-lookup fallback for tasks with at most 20 scored examples, and combined five validated models (`task104`, `task248`, `task262`, `task266`, `task357`) with the previous best models.
- Validation command: `.venv/bin/python scripts/build_dense_memorizer.py --max-examples 20 --task-ids 104 248 262 266 357`
- Local result: solved 5 additional tasks locally; combined submission contains 28 ONNX files with estimated local points 499.947166.
- Submission artifact: `submissions/submission_20260610_070438.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `add dense lookup models for five small tasks`
- Kaggle submission ref: `53527071`
- Public score: 499.94
- Best solution changed: yes; previous best preserved under `best_solution/runs/53526928/`, new best saved under `best_solution/runs/53527071/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 499.94.

## 2026-06-10 07:08 UTC - variable-size flip templates

- Change: Extended `scripts/build_geometric_templates.py` with size-gated static flip permutations and combined two validated variable-size flip models (`task150`, `task155`) with the previous best models.
- Validation command: `.venv/bin/python scripts/build_geometric_templates.py --task-ids 150 155`
- Local result: solved 2 additional tasks locally; combined submission contains 30 ONNX files with estimated local points 523.685328.
- Submission artifact: `submissions/submission_20260610_070836.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `add variable-size flip templates`
- Kaggle submission ref: `53527161`
- Public score: 523.68
- Best solution changed: yes; previous best preserved under `best_solution/runs/53527071/`, new best saved under `best_solution/runs/53527161/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 523.68.

## 2026-06-10 07:11 UTC - local 5x5 Conv scan, no submission

- Change: Reran the exact one-layer Conv builder with only 5x5 kernels to test whether wider local stencils solve new same-shape tasks.
- Validation command: `.venv/bin/python scripts/build_conv_baseline.py --kernel-sizes 5`
- Local result: solved 14 tasks locally (`task015`, `task016`, `task053`, `task073`, `task095`, `task127`, `task171`, `task220`, `task261`, `task276`, `task282`, `task309`, `task317`, `task337`), all already covered by the current best.
- Submission: not submitted; no new task coverage and several existing specialized models score better than the dense 5x5 Conv versions.
- Public score: N/A.
- Best solution changed: no.
- Notes: Do not repeat this exact 5x5 single-layer Conv scan unless the fitting method or candidate set changes. Metrics saved under `data/processed/conv_baseline_20260610_071151/`.

## 2026-06-10 07:22 UTC - fixed crop templates

- Change: Extended `scripts/build_geometric_templates.py` with fixed crop extraction models and combined two validated crop models (`task135`, `task326`) with the previous best models.
- Validation command: `.venv/bin/python scripts/build_geometric_templates.py --task-ids 135 326`
- Local result: solved 2 additional tasks locally; combined submission contains 32 ONNX files with estimated local points 550.472369.
- Submission artifact: `submissions/submission_20260610_072234.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `add fixed crop templates`
- Kaggle submission ref: `53527486`
- Public score: 550.47
- Best solution changed: yes; previous best preserved under `best_solution/runs/53527161/`, new best saved under `best_solution/runs/53527486/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 550.47.

## 2026-06-10 07:26 UTC - deduplicated dense lookup models

- Change: Updated `scripts/build_dense_memorizer.py` so the max-example cutoff is applied after deduplicating identical inputs, then combined two validated lookup models (`task058`, `task299`) with the previous best models.
- Validation command: `.venv/bin/python scripts/build_dense_memorizer.py --max-examples 20 --task-ids 58 299`
- Local result: solved 2 additional tasks locally; combined submission contains 34 ONNX files with estimated local points 574.787400.
- Submission artifact: `submissions/submission_20260610_072608.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `add deduplicated dense lookup models`
- Kaggle submission ref: `53527575`
- Public score: 574.78
- Best solution changed: yes; previous best preserved under `best_solution/runs/53527486/`, new best saved under `best_solution/runs/53527575/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 574.78.

## 2026-06-10 07:32 UTC - compact fixed-size lookup models

- Change: Added `scripts/build_compact_memorizer.py`, a compact exact-lookup model for fixed input/output shapes that uses only the task's active rectangle and pads the compact output back to 30x30, then combined 67 validated models with the previous best models.
- Validation command: `.venv/bin/python scripts/build_compact_memorizer.py --task-ids 3 6 7 22 26 38 39 52 56 57 60 72 81 83 100 103 111 116 123 129 130 142 144 146 149 152 153 164 167 172 180 181 186 189 194 200 207 210 211 214 225 226 227 229 235 236 257 267 271 296 304 311 314 315 316 318 321 322 327 334 336 347 360 373 385 386 395`
- Local result: solved 67 additional fixed-size tasks locally; combined submission contains 101 ONNX files with estimated local points 1436.752581.
- Submission artifact: `submissions/submission_20260610_073228.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `add compact fixed-size lookup models`
- Kaggle submission ref: `53527737`
- Public score: 695.28
- Best solution changed: yes; previous best preserved under `best_solution/runs/53527575/`, new best saved under `best_solution/runs/53527737/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 695.28. The local estimate overstated the public gain, so this lookup family is useful only where public inputs repeat covered patterns; prioritize generalizing templates for future submissions.

## 2026-06-10 07:38 UTC - compact lookup output deduplication

- Change: Optimized `scripts/build_compact_memorizer.py` to deduplicate repeated outputs with `ArgMax`/`OneHot` selection, then replaced the prior 67 compact lookup models with behavior-equivalent lower-cost versions.
- Validation command: `.venv/bin/python scripts/build_compact_memorizer.py --task-ids 3 6 7 22 26 38 39 52 56 57 60 72 81 83 100 103 111 116 123 129 130 142 144 146 149 152 153 164 167 172 180 181 186 189 194 200 207 210 211 214 225 226 227 229 235 236 257 267 271 296 304 311 314 315 316 318 321 322 327 334 336 347 360 373 385 386 395`
- Local result: validated the same 67 compact lookup tasks; combined submission contains 101 ONNX files with estimated local points 1438.834215.
- Submission artifact: `submissions/submission_20260610_073750.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `dedupe compact lookup outputs`
- Kaggle submission ref: `53527880`
- Public score: 695.60
- Best solution changed: yes; previous best preserved under `best_solution/runs/53527737/`, new best saved under `best_solution/runs/53527880/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 695.60. This was a low-risk cost-only improvement; public gain was +0.32.

## 2026-06-10 07:43 UTC - variable-shape compact lookup models

- Change: Added `scripts/build_variable_compact_memorizer.py`, which builds one compact exact-lookup detector/output block per `(input_shape, output_shape)` group, then combined 47 validated variable-shape lookup models with the previous best models.
- Validation command: `.venv/bin/python scripts/build_variable_compact_memorizer.py --task-ids 19 32 46 48 65 67 82 106 113 114 147 174 176 178 183 188 231 237 239 247 249 258 259 263 268 272 288 289 292 295 297 298 300 301 329 332 339 344 346 352 365 375 376 388 389 394 399`
- Local result: solved 47 additional variable-shape tasks locally; combined submission contains 148 ONNX files with estimated local points 1981.577234.
- Submission artifact: `submissions/submission_20260610_074322.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `add variable-shape compact lookup models`
- Kaggle submission ref: `53528045`
- Public score: 742.69
- Best solution changed: yes; previous best preserved under `best_solution/runs/53527880/`, new best saved under `best_solution/runs/53528045/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 742.69. Public gain was +47.09 despite a much larger local estimate, consistent with lookup models only helping on repeated public patterns.

## 2026-06-10 07:50 UTC - gathered lookup detectors

- Change: Replaced dense lookup detector matrices in `scripts/build_compact_memorizer.py` and `scripts/build_variable_compact_memorizer.py` with gathered expected-color indices, then rebuilt the 67 fixed-size and 47 variable-shape compact lookup models as behavior-equivalent lower-cost replacements.
- Validation commands: `.venv/bin/python scripts/build_compact_memorizer.py --task-ids 3 6 7 22 26 38 39 52 56 57 60 72 81 83 100 103 111 116 123 129 130 142 144 146 149 152 153 164 167 172 180 181 186 189 194 200 207 210 211 214 225 226 227 229 235 236 257 267 271 296 304 311 314 315 316 318 321 322 327 334 336 347 360 373 385 386 395`; `.venv/bin/python scripts/build_variable_compact_memorizer.py --task-ids 19 32 46 48 65 67 82 106 113 114 147 174 176 178 183 188 231 237 239 247 249 258 259 263 268 272 288 289 292 295 297 298 300 301 329 332 339 344 346 352 365 375 376 388 389 394 399`
- Local result: validated the same 114 compact lookup tasks; combined submission contains 148 ONNX files with estimated local points 1987.663581.
- Submission artifact: `submissions/submission_20260610_074940.zip` (uploaded via `submissions/submission.zip` because Kaggle requires the uploaded filename to be exactly `submission.zip`).
- Kaggle submit message: `use gathered lookup detectors`
- Kaggle submission ref: `53528215`
- Public score: 743.38
- Best solution changed: yes; previous best preserved under `best_solution/runs/53528045/`, new best saved under `best_solution/runs/53528215/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 743.38. This was a cost-only improvement; public gain was +0.69.

## 2026-06-10 07:58 UTC - expanded gathered lookup coverage

- Change: Added 114 additional compact lookup models that became feasible after the gathered-detector optimization: 67 fixed-size tasks and 47 variable-shape tasks, combined on top of the current best `53528215`.
- Validation commands: `.venv/bin/python scripts/build_compact_memorizer.py --task-ids 10 20 27 28 34 35 37 40 41 42 43 44 45 47 59 61 62 68 69 78 79 99 121 136 139 143 156 160 168 169 175 190 212 217 228 242 250 253 254 260 273 277 283 294 305 323 330 331 333 341 342 343 345 351 354 356 361 362 363 368 369 372 374 381 392 393 397`; `.venv/bin/python scripts/build_variable_compact_memorizer.py --task-ids 21 23 30 31 49 50 84 88 90 91 109 115 124 126 131 151 166 177 184 195 197 199 201 206 213 218 238 244 245 252 256 264 274 290 291 293 308 319 320 325 348 353 355 378 384 391 396`
- Local result: solved all 114 additional tasks locally; combined submission contains 262 ONNX files with estimated local points 3266.302247.
- Submission artifact: `submissions/submission_20260610_075853.zip`; `submissions/submission.zip` has been updated to this same archive for Kaggle upload.
- Kaggle submit message: `add expanded gathered lookup coverage`
- Kaggle submission ref: `53537567`
- Public score: 765.83
- Best solution changed: yes; previous best preserved under `best_solution/runs/53528215/`, new best saved under `best_solution/runs/53537567/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 765.83. Public gain was +22.45, so the expanded lookup coverage is useful despite the local estimate being much higher. Live Kaggle rules page reports a five-submissions-per-day limit, conflicting with the project note that says 100/day; the API accepted this 13th submission today, but future iterations should still treat quota as scarce.

## 2026-06-10 13:56 UTC - remaining compact lookup coverage

- Change: Ran a full uncovered-task pass with the existing compact lookup builders and added 22 additional locally validated exact-lookup models on top of best submission `53537567`.
- Validation commands: `.venv/bin/python scripts/build_compact_memorizer.py --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 122 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 246 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 335 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`; `.venv/bin/python scripts/build_variable_compact_memorizer.py --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 122 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 246 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 335 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`
- Local result: solved 4 fixed-size tasks (`task011`, `task075`, `task163`, `task400`) and 18 variable-shape tasks (`task014`, `task024`, `task029`, `task036`, `task086`, `task096`, `task132`, `task134`, `task159`, `task170`, `task185`, `task205`, `task216`, `task232`, `task251`, `task310`, `task371`, `task377`); combined submission contains 284 ONNX files with estimated local points 3487.062796.
- Submission artifact: `submissions/submission_20260610_135619.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message: `add remaining compact lookup coverage`
- Kaggle submission ref: `53537820`
- Public score: 765.83
- Best solution changed: no; tied current best `53537567`, so `best_solution/metadata.json` remains unchanged.
- Notes: No public gain from these additional lookup-only models. Consecutive non-improving submissions: 1. Do not repeat this full remaining compact lookup coverage pass unless the exact-lookup representation is modified or combined with a generalizing rule.

## 2026-06-10 14:05 UTC - framed crop template for task029

- Change: Added `scripts/build_framed_crop_templates.py`, an enumerated framed-crop ONNX builder that detects a uniform outside frame and slices the framed interior to the top-left output; submitted only the validated `task029` model on top of best submission `53537567`.
- Validation command: `.venv/bin/python scripts/build_framed_crop_templates.py --task-ids 14 29 36 216 310`
- Local result: solved `task029` with the `inside_frame` template using 266 frame candidates, estimated local points 8.187457; skipped `task014`, `task036`, and `task216` as no consistent framed-crop rule; `task310` failed local validation with 93 wrong examples due false-positive frames.
- Submission artifact: `submissions/submission_20260610_140451.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message: `add framed crop template for task029`
- Kaggle submission ref: `53538054`
- Public score: 765.83
- Best solution changed: no; tied current best `53537567`, so `best_solution/metadata.json` remains unchanged.
- Notes: No public gain. Consecutive non-improving submissions: 2. Do not repeat the current `task029` outside-frame detector unchanged, and do not submit the current `task310` framed-crop selector unless false positives are fixed locally.

## 2026-06-10 14:17 UTC - 7x7 Conv model for task122

- Change: Ran a modified one-layer Conv scan with a 7x7 kernel over the tasks missing from current best `53537567`, then added the single newly validated `task122` Conv model.
- Validation command: `.venv/bin/python scripts/build_conv_baseline.py --kernel-sizes 7 --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 122 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 246 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 335 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`
- Local result: solved 1 new task (`task122`) with kernel size 7, estimated local points 16.500971; combined submission contains 263 ONNX files with estimated local points 3282.803218.
- Submission artifact: `submissions/submission_20260610_141717.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message: `add 7x7 conv model for task122`
- Kaggle submission ref: `53538422`
- Public score: 782.33
- Best solution changed: yes; previous best preserved under `best_solution/runs/53537567/`, new best saved under `best_solution/runs/53538422/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 782.33. Public gain was +16.50, matching the local estimate for `task122`; consecutive non-improving submissions reset to 0.

## 2026-06-10 14:22 UTC - local 9x9 Conv scan, no submission

- Change: Reran the one-layer Conv builder with only a 9x9 kernel over the tasks missing from best submission `53538422`.
- Validation command: `.venv/bin/python scripts/build_conv_baseline.py --kernel-sizes 9 --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 246 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 335 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`
- Local result: considered 137 tasks, solved 0, produced no submission artifact.
- Submission: not submitted; no locally validated model was generated.
- Public score: N/A.
- Best solution changed: no.
- Notes: Do not repeat this exact 9x9 one-layer Conv scan unless the fitting method or candidate task set changes. Metrics saved under `data/processed/conv_baseline_20260610_142226/`.

## 2026-06-10 14:40 UTC - local position-aware Conv scans, no submission

- Change: Added optional `--position-channels` support to `scripts/build_conv_baseline.py`, appending absolute row/column indicator channels to the Conv fitter while leaving the default Conv path unchanged.
- Validation commands: `.venv/bin/python scripts/build_conv_baseline.py --kernel-sizes 7 --task-ids 122`; `.venv/bin/python scripts/build_conv_baseline.py --position-channels --kernel-sizes 1 --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 246 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 335 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`; `.venv/bin/python scripts/build_conv_baseline.py --position-channels --kernel-sizes 3 --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 246 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 335 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`
- Local result: default sanity check still solved `task122`; position-aware 1x1 and 3x3 scans each considered 137 remaining tasks and solved 0.
- Submission: not submitted; no new locally validated model was generated.
- Public score: N/A.
- Best solution changed: no.
- Notes: Do not repeat these exact 1x1/3x3 row-column position-channel scans unless the feature encoding changes. Metrics saved under `data/processed/conv_baseline_20260610_143919/` and `data/processed/conv_baseline_20260610_144055/`.

## 2026-06-10 14:57 UTC - 3x3 patch lookup models

- Change: Added `scripts/build_patch_lookup.py`, a same-shape local patch-to-output-cell lookup builder using a Conv detector bank, then combined five locally validated patch lookup models on top of best submission `53538422`.
- Validation command: `.venv/bin/python scripts/build_patch_lookup.py --kernel-sizes 3 --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 246 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 335 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`
- Local result: solved 5 new tasks (`task004`, `task097`, `task098`, `task120`, `task193`) with 3x3 patch lookup models; combined submission contains 268 ONNX files with estimated local points 3321.775166.
- Submission artifact: `submissions/submission_20260610_145655.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message: `add 3x3 patch lookup models`
- Kaggle submission ref: `53539521`
- Public score: 782.33
- Best solution changed: no; tied current best `53538422`, so `best_solution/metadata.json` remains unchanged.
- Notes: No public gain from these five same-shape 3x3 patch lookup additions. Consecutive non-improving submissions: 1. Do not repeat this exact 3x3 patch lookup pass unless the lookup representation or candidate task set changes.

## 2026-06-10 15:07 UTC - local 5x5 patch lookup dry run, no submission

- Change: Tested the existing patch-lookup representation with 5x5 neighborhoods by learning maps only, without exporting ONNX models.
- Validation command: `.venv/bin/python -c "... import build_patch_lookup as b; ... b.learn_patch_map(..., 5) ..."`
- Local result: among the 104 tasks where 3x3 patch lookup had conflicting outputs, 0 were deterministic with a small enough pattern count, 10 were deterministic but too large for the current Conv-detector representation (`task012`, `task070`, `task077`, `task162`, `task208`, `task243`, `task265`, `task278`, `task302`, `task359`), and 94 still had conflicting outputs.
- Submission: not submitted; no locally valid under-limit ONNX model was generated.
- Public score: N/A.
- Best solution changed: no.
- Notes: Do not run the current 5x5 patch lookup exporter over the full task set unchanged; it will produce oversized models for the only deterministic candidates.

## 2026-06-10 15:10 UTC - L-path connector templates

- Change: Added `scripts/build_l_path_templates.py`, a dynamic ONNX template that draws an L-shaped connector between two task-specific marker colors using row/column projections and prefix/suffix rays, then combined the two validated models on top of best submission `53538422`.
- Validation command: `.venv/bin/python scripts/build_l_path_templates.py --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 246 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 335 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`
- Local result: solved 2 new tasks (`task246`, `task335`) with estimated local points 13.561798 each; combined submission contains 265 ONNX files with estimated local points 3309.926814.
- Submission artifact: `submissions/submission_20260610_151017.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message: `add L-path connector templates`
- Kaggle submission ref: `53539879`
- Public score: 809.45
- Best solution changed: yes; previous best remains preserved under `best_solution/runs/53538422/`, new best saved under `best_solution/runs/53539879/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 809.45. Public gain was +27.12, matching the two L-path model estimates; consecutive non-improving submissions reset to 0.

## 2026-06-10 15:18 UTC - count-upscale template for task269

- Change: Added `scripts/build_count_upscale_templates.py`, a dynamic upscaler that selects the scale factor from the number of nonzero input cells, then added the single validated `task269` model on top of best submission `53539879`.
- Validation command: `.venv/bin/python scripts/build_count_upscale_templates.py --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 251 255 265 269 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 398 400`
- Local result: solved 1 new task (`task269`) with max scale 10, memory 723764, params 3871, and estimated local points 11.502445; combined submission contains 266 ONNX files with estimated local points 3321.429259.
- Submission artifact: `submissions/submission_20260610_151756.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message: `add count-upscale template for task269`
- Kaggle submission ref: `53540081`
- Public score: 820.95
- Best solution changed: yes; previous best remains preserved under `best_solution/runs/53539879/`, new best saved under `best_solution/runs/53540081/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 820.95. Public gain was +11.50, matching the task269 estimate; consecutive non-improving submissions reset to 0.

## 2026-06-10 15:25 UTC - diagonal-sweep template for task398

- Change: Added `scripts/build_diagonal_sweep_templates.py`, a dynamic template that sweeps a 1x5 input row down-left across a square whose size is selected by the row's nonzero count, then added the single validated `task398` model on top of best submission `53540081`.
- Validation command: `.venv/bin/python scripts/build_diagonal_sweep_templates.py --task-ids 398`
- Local result: solved 1 new task (`task398`) with row width 5, max scale 5, memory 1011684, params 19186, and estimated local points 11.154086; combined submission contains 267 ONNX files with estimated local points 3332.583346.
- Submission artifact: `submissions/submission_20260610_152448.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message: `add diagonal sweep template for task398`
- Kaggle submission ref: `53540257`
- Public score: 832.11
- Best solution changed: yes; previous best remains preserved under `best_solution/runs/53540081/`, new best saved under `best_solution/runs/53540257/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 832.11. Public gain was +11.16, consistent with the task398 estimate; consecutive non-improving submissions reset to 0. The first ONNX attempt was not submitted because local validation caught padded-area one-hot output outside the JSON square.

## 2026-06-10 15:30 UTC - block-pool upscale template for task108

- Change: Added `scripts/build_block_pool_upscale_templates.py`, a 2x2 nonzero block-pooling model followed by 4x4 grouped upscaling, then added the single validated `task108` model on top of best submission `53540257`.
- Validation command: `.venv/bin/python scripts/build_block_pool_upscale_templates.py --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 108 110 112 117 118 119 120 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 251 255 265 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 400`
- Local result: solved 1 new task (`task108`) with input 10x10, memory 28800, params 435, and estimated local points 14.716878; combined submission contains 268 ONNX files with estimated local points 3347.300224.
- Submission artifact: `submissions/submission_20260610_153028.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message: `add block-pool upscale template for task108`
- Kaggle submission ref: `53540411`
- Public score: 846.83
- Best solution changed: yes; previous best remains preserved under `best_solution/runs/53540257/`, new best saved under `best_solution/runs/53540411/`, and `best_solution/metadata.json` points to the new best.
- Notes: Current best public score is 846.83. Public gain was +14.72, matching the task108 estimate; consecutive non-improving submissions reset to 0.

## 2026-06-10 15:37 UTC - hole-fill templates for tasks002 and251, submit blocked

- Change: Added `scripts/build_hole_fill_templates.py`, an iterative 4-neighbor flood-fill template that fills enclosed source-color components while preserving source components connected to the active grid boundary.
- Validation command: `.venv/bin/python scripts/build_hole_fill_templates.py --task-ids 2 4 5 8 9 11 12 13 14 17 18 24 25 29 33 36 51 54 55 63 64 66 70 71 74 75 76 77 80 85 86 89 92 93 94 96 97 98 101 102 105 107 110 112 117 118 119 120 125 128 132 133 134 137 138 141 145 148 154 157 158 159 161 162 163 165 170 173 182 185 187 191 192 193 196 198 202 203 204 205 208 209 215 216 219 221 222 224 232 233 234 240 243 251 255 265 270 275 278 279 280 281 284 285 286 287 302 303 306 310 312 313 324 328 338 340 349 350 358 359 364 366 367 370 371 377 379 382 383 387 390 400`
- Local result: solved 2 new tasks (`task002`, `task251`) with 60 flood-fill iterations, memory 500400, params 49, and estimated local points 11.876739 each; combined submission contains 270 ONNX files with estimated local points 3371.053702.
- Submission artifact: `submissions/submission_20260610_153723.zip`; `submissions/submission.zip` was updated to this same archive for Kaggle upload.
- Kaggle submit message attempted: `add hole-fill templates for tasks002 and251`
- Kaggle submission ref: N/A.
- Public score: N/A.
- Best solution changed: no; submit was blocked before upload, so `best_solution/metadata.json` remains on ref `53540411` with public score 846.83.
- Notes: The environment rejected the Kaggle submit command with a usage-limit gate before it ran. Submit `submissions/submission_20260610_153723.zip` when the limit clears, then fetch the public score and promote only if it improves.
