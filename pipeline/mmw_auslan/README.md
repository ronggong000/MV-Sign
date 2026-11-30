# MM-WLAuslan wrist refinement

`refine_wilor_wrists.py` adjusts each frontal SMPL-X shoulder, elbow and wrist
to the corresponding raw WiLoR hand in image space. It keeps the AiOS torso,
shape, camera, expression, final fingers, cross-view decisions and frame mapping.
The script reruns WiLoR on retained frontal video frames because the compact
WiLoR NPZ export does not store its full-frame camera translation. A candidate
hand is accepted only when its projected hand-mesh overlap with raw WiLoR
improves and the wrist moves closer to WiLoR. Temporal checking removes
individual problematic frames before considering a whole-hand fallback. The
input NPZ is never edited.

The JSON manifest is a list of records with `split`, `id`, `npz`,
`source_video`, and optional `shard` fields. Each record points to one final
frontal NPZ and its original frontal RGB video. The original three-view fusion
must already have run. `source_frame_index` identifies the source frame for
every retained real frame; padding and synthetic bridge frames are excluded
from WiLoR fitting.

Run image-space recovery on a GPU, then fit the saved motions on CPU. PyTorch,
WiLoR-mini, SMPL-X, OpenCV, NumPy and SciPy are required. Obtain pretrained
weights and body models separately under their respective terms:

```bash
export WILOR_MINI_ROOT=/path/to/WiLoR-mini
python pipeline/mmw_auslan/extract_wilor_pixels.py \
  --manifest /path/to/manifest.json --output /path/to/wilor_pixels --shard 0
python pipeline/mmw_auslan/refine_wilor_wrists.py \
  --manifest /path/to/manifest.json --output /path/to/refined_npz \
  --raw-cache-dir /path/to/wilor_pixels --shard 0 \
  --smplx-model-path /path/to/smplx_models \
  --mano-model-path /path/to/mano_models \
  --vertex-map /path/to/MANO_SMPLX_vertex_ids.pkl
```

Outputs are written as `<output>/<split>/<id>_mv3d.npz`. The added
`refinement_*` fields record attempted and accepted hands, hand-mask IoU,
raw WiLoR wrist pixels and temporal fallbacks. `smpl_kp3d` and
`smplx_joint_proj` are recomputed after pose edits. The output frame-rate
fields come from the decoded source video; the available test variants include
15 and 60 FPS material.

This process was quality-gated on source-frame wrist offsets and hand-only
silhouette overlap before the full dataset run. Refer to the dataset card for
the resulting release's complete counts and limitations.
