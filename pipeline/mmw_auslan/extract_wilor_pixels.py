"""Recover WiLoR's omitted frontal image-space camera outputs, once per video."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import traceback

import numpy as np
import torch

from refine_wilor_wrists import WiLorHandPose3dEstimationPipeline, raw_hands


def extract_one(row, target, pipe):
    with np.load(row['npz'], allow_pickle=False) as src:
        indices = src['source_frame_index'].copy()
        valid = src['wilor_hand_valid_mask'] & ~src['source_padding_mask'][:, None] & \
            ~src['synthetic_bridge_mask'][:, None] & (indices[:, None] >= 0)
    n = len(indices)
    reverse = {}
    for t in range(n):
        if valid[t].any():
            reverse.setdefault(int(indices[t]), []).append(t)
    raw, width, height, fps = raw_hands(pipe, Path(row['source_video']),
                                        set(reverse), reverse)
    wrists = np.zeros((n, 2, 2), np.float32)
    vertices = np.zeros((n, 2, 778, 2), np.float32)
    mask = np.zeros((n, 2), bool)
    for (t, hand), (wrist, mesh) in raw.items():
        if not valid[t, hand]:
            continue
        if mesh.shape != (778, 2):
            raise ValueError('WiLoR mesh vertex count changed')
        wrists[t, hand] = wrist
        vertices[t, hand] = mesh
        mask[t, hand] = True
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name+'.partial.npz')
    partial.unlink(missing_ok=True)
    np.savez_compressed(partial, source_frame_index=indices,
                        source_video=np.asarray(row['source_video']),
                        width=np.asarray(width), height=np.asarray(height),
                        fps=np.asarray(fps, np.float32), valid_mask=mask,
                        wrist_pixels=wrists, vertex_pixels=vertices)
    with np.load(partial, allow_pickle=False) as check:
        if check['wrist_pixels'].shape != (n, 2, 2) or \
                check['vertex_pixels'].shape != (n, 2, 778, 2) or \
                not np.isfinite(check['vertex_pixels']).all():
            raise ValueError('WiLoR pixel cache readback failed')
    os.replace(partial, target)
    return dict(split=row['split'], id=row['id'], frames=n,
                valid_hands=int(mask.sum()), fps=fps)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--shard',type=int,required=True)
    args=parser.parse_args()
    rows=[r for r in json.loads(args.manifest.read_text()) if r['shard']==args.shard]
    if not rows:
        raise ValueError('Empty shard')
    pipe=WiLorHandPose3dEstimationPipeline(device=torch.device('cuda'),
                                          dtype=torch.float16,verbose=False)
    reports=[]; failures=[]
    report_path=args.output/f'_shard_{args.shard:04d}.json'
    for i,row in enumerate(rows,1):
        target=args.output/row['split']/(row['id']+'_wilor_pixels.npz')
        if target.is_file():
            continue
        try:
            reports.append(extract_one(row,target,pipe))
        except Exception:
            failures.append(dict(split=row['split'],id=row['id'],traceback=traceback.format_exc()))
        if i%10==0 or i==len(rows):
            report_path.parent.mkdir(parents=True,exist_ok=True)
            report_path.write_text(json.dumps({'selected':len(rows),'newly_completed':len(reports),
                                               'failures':failures,'records':reports},indent=2)+'\n')
            print(json.dumps({'processed':i,'selected':len(rows),'newly_completed':len(reports),
                              'failed':len(failures)}),flush=True)
    if failures:
        raise SystemExit(1)


if __name__=='__main__':
    main()
