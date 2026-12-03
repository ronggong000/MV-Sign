# BANZ-FS wrist position refinement

Run `refine_hamer_wrists.py` **after** the existing News/Web single-view or Lab
three-view fusion. The input is the already fused NPZ, so the earlier wrist
rotation checks, finger repair, three-view alignment, frame mapping, body,
shape (`betas`), and expression (`smplx_expr`) are retained. The script adds
per-hand raw HaMeR image-space wrist position correction; it does not rerun
AiOS or HaMeR. It writes one NPZ per video with the same filename.

The arm solver moves the shoulder and elbow while preserving the fused global
wrist orientation. A bounded hand-mesh orientation fit may then improve the
raw HaMeR silhouette. A small orientation overshoot is clamped along the
rotation path to 44 degrees from the fused wrist, preserving the fitted wrist
position. A fit that creates an adjacent-frame rotation above 45 degrees and
more than 25 degrees above the fused motion is reset. The final result is
checked again after the silhouette gate; affected hands are rerun with their
original global wrist orientation when that gate creates a new rotation spike. Missing HaMeR hands and synthetic/padded
Lab frames are not used. A hand edit is accepted only if its projected
hand-mesh overlap improves. This guard repairs the 2026-12-03 issue where
the position refinement introduced wrist rotation flips after the original
fusion's rotation checks had finished. On 2026-12-04, the guard was updated
to clamp small overshoots instead of resetting a single frame, fixing the
Lab CENTIMETRE t-1 c-3 clip's frame-22 wrist discontinuity.

```bash
python pipeline/banz_fs/refine_hamer_wrists.py \
  --split News \
  --dataset-root /path/to/Fingerspelling_Recognition \
  --source-root /path/to/already_fused_banz_npz \
  --output /path/to/refined_banz_npz/News \
  --smplx-model-path /path/to/smplx_models \
  --mano-model-path /path/to/mano_models \
  --vertex-map /path/to/MANO_SMPLX_vertex_ids.pkl
```

Use `--split Lab` or `--split Web` for the other subsets. `--shards N
--shard I` divides a large subset across CPU workers. The original fused
NPZ and raw HaMeR `hamer.pkl` files are required. The output records
`refinement_attempted_mask`, `refinement_accepted_mask`, and
`refinement_orientation_accepted_mask` so accepted position and orientation
changes can be audited separately. Model assets and raw videos are not
included in this repository.
