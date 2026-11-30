"""Refine final frontal SMPL-X arms against raw WiLoR image-space hands.

Input NPZs are immutable. A hand is retained only when its projected mesh
overlap with WiLoR improves and its wrist approaches WiLoR's wrist.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import smplx
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wrist_helpers import ARMS, joint_state, rest_joints, solve_arm, silhouette, aios_image_camera, mesh_and_joints  # noqa: E402
from extract_wilor import WiLorHandPose3dEstimationPipeline, padded_rgb  # noqa: E402


def project(points, fx, fy, cx, cy):
    points = np.asarray(points)
    return np.stack((points[..., 0] / points[..., 2] * fx + cx,
                     points[..., 1] / points[..., 2] * fy + cy), axis=-1)


def raw_hands(pipe, video: Path, indices: set[int], final_indices: dict[int, list[int]]):
    """Rerun only the frontal frames retained by the final NPZ."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError('Cannot open ' + str(video))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError('Invalid video metadata ' + str(video))
    frames, source_indices = [], []
    try:
        for source_index in range(max(indices, default=-1) + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Video ended before source frame {source_index}: {video}')
            if source_index in indices:
                frames.append(padded_rgb(frame))
                source_indices.append(source_index)
    finally:
        cap.release()
    pad_x = (frames[0].shape[1] - width) // 2 if frames else 0
    pad_y = (frames[0].shape[0] - height) // 2 if frames else 0
    out = {}
    for begin in range(0, len(frames), 24):
        batch = frames[begin:begin+24]
        detections = pipe.hand_detector(batch, conf=.3, verbose=False, batch=24)
        boxes = []
        for detection in detections:
            best = {}
            for box in detection.boxes:
                hand, score = int(box.cls.item()), float(box.conf.item())
                if hand in (0, 1) and (hand not in best or score > best[hand][0]):
                    best[hand] = (score, box.xyxy.cpu().numpy().reshape(4))
            boxes.append(best)
        pairs = [(i, hand) for i, best in enumerate(boxes) for hand in sorted(best)]
        for offset in range(0, len(pairs), 24):
            chunk = pairs[offset:offset+24]
            predictions = pipe.predict_with_bboxes(
                [batch[i] for i, _ in chunk],
                np.stack([boxes[i][hand][1] for i, hand in chunk]),
                [hand for _, hand in chunk])
            if len(predictions) != len(chunk):
                raise ValueError('WiLoR returned wrong prediction count')
            for (i, hand), result in zip(chunk, predictions):
                pred = result.get('wilor_preds') if result else None
                if pred is None:
                    continue
                vertices = np.asarray(pred['pred_vertices'][0], np.float64)
                camera = np.asarray(pred['pred_cam_t_full'][0], np.float64)
                focal = float(pred['scaled_focal_length'])
                center = np.array(batch[i].shape[1::-1], np.float64) / 2
                pixels = project(vertices + camera, focal, focal, *center) - [pad_x, pad_y]
                wrist = np.asarray(pred['pred_keypoints_2d'][0, 0], np.float64) - [pad_x, pad_y]
                if np.isfinite(pixels).all() and np.isfinite(wrist).all():
                    for t in final_indices[source_indices[begin+i]]:
                        out[t, hand] = (wrist, pixels)
    return out, width, height, fps


def iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.


def refine_one(row, output: Path, model, mano_faces, ids, faces, pipe,
               raw_cache_dir: Path | None = None):
    source = Path(row['npz'])
    with np.load(source, allow_pickle=False) as src:
        data = {key: src[key].copy() for key in src.files}
    n = len(data['poses'])
    indices = data['source_frame_index']
    valid = data['wilor_hand_valid_mask'] & ~data['source_padding_mask'][:, None] & \
        ~data['synthetic_bridge_mask'][:, None] & (indices[:, None] >= 0)
    final_indices = {}
    for t in range(n):
        if valid[t].any():
            final_indices.setdefault(int(indices[t]), []).append(t)
    if raw_cache_dir is None:
        raw, width, height, fps = raw_hands(pipe, Path(row['source_video']),
                                            set(final_indices), final_indices)
    else:
        cache = raw_cache_dir / row['split'] / (row['id']+'_wilor_pixels.npz')
        with np.load(cache, allow_pickle=False) as saved:
            if not np.array_equal(saved['source_frame_index'], indices) or \
                    saved['source_video'].item() != row['source_video']:
                raise ValueError('WiLoR pixel cache does not match final sequence: '+str(cache))
            mask = saved['valid_mask'].copy()
            wrists = saved['wrist_pixels'].copy()
            vertices = saved['vertex_pixels'].copy()
            width, height, fps = (int(saved['width']), int(saved['height']), float(saved['fps']))
        raw = {(int(t), int(hand)): (wrists[t, hand], vertices[t, hand])
               for t, hand in np.argwhere(mask)}
    fx, fy, cx, cy, sx, sy, padx, pady = aios_image_camera(width, height)
    poses = data['poses'].copy()
    original = poses.copy()
    beta, expr, camera = data['betas'], data['smplx_expr'], data['cam_trans']
    rest = rest_joints(model, beta)
    parents = model.parents.cpu().numpy()
    old_verts, old_joints = mesh_and_joints(model, original, beta, expr)
    previous = [np.zeros(6), np.zeros(6)]
    attempted = np.zeros((n, 2), bool)
    raw_pixels = np.full((n, 2, 2), np.nan, np.float32)
    for t in range(n):
        for hand, joints in enumerate(ARMS):
            if not valid[t, hand] or (t, hand) not in raw:
                continue
            wrist_px, _ = raw[t, hand]
            depth = joint_state(rest, parents, original[t])[0][20+hand, 2] + camera[t, 2]
            if depth <= 0:
                continue
            target = np.array([(wrist_px[0]-cx)*depth/fx,
                               (wrist_px[1]-cy)*depth/fy, depth]) - camera[t]
            updated, offset = solve_arm(rest, parents, poses[t], joints,
                                        target, previous[hand])
            poses[t] = updated
            previous[hand] = offset
            attempted[t, hand] = True
            raw_pixels[t, hand] = wrist_px
    if attempted.any():
        intermediate_verts, intermediate_joints = mesh_and_joints(model, poses, beta, expr)
        sample = np.arange(0, 778, 3)
        for t, hand in np.argwhere(attempted):
            selected = ids['left' if hand == 0 else 'right'][sample]
            target = raw[t, hand][1][sample]
            wrist = intermediate_joints[t, 20+hand] + camera[t]
            relative = intermediate_verts[t, selected] + camera[t] - wrist

            def residual(angle):
                moved = Rotation.from_rotvec(angle).apply(relative) + wrist
                return np.r_[(project(moved, fx, fy, cx, cy)-target).reshape(-1), angle*2]

            fit = least_squares(residual, np.zeros(3), bounds=(-np.ones(3)*1.2,
                              np.ones(3)*1.2), loss='soft_l1', f_scale=5, max_nfev=55)
            rotations = joint_state(rest, parents, poses[t])[1]
            wrist_joint = 20+hand
            new_global = Rotation.from_rotvec(fit.x).as_matrix() @ rotations[wrist_joint]
            poses[t, wrist_joint] = Rotation.from_matrix(
                rotations[parents[wrist_joint]].T @ new_global).as_rotvec()
        new_verts, new_joints = mesh_and_joints(model, poses, beta, expr)
    else:
        new_verts, new_joints = old_verts, old_joints
    accepted = np.zeros((n, 2), bool)
    old_iou = np.full((n, 2), np.nan, np.float32)
    new_iou = old_iou.copy()
    for t, hand in np.argwhere(attempted):
        name = 'left' if hand == 0 else 'right'
        reference = silhouette(raw[t, hand][1], mano_faces, height, width)
        old_mask = silhouette(project(old_verts[t]+camera[t], fx, fy, cx, cy),
                              faces[name], height, width)
        new_mask = silhouette(project(new_verts[t]+camera[t], fx, fy, cx, cy),
                              faces[name], height, width)
        old_iou[t, hand], new_iou[t, hand] = iou(old_mask, reference), iou(new_mask, reference)
        old_wrist = project(old_joints[t, 20+hand]+camera[t], fx, fy, cx, cy)
        new_wrist = project(new_joints[t, 20+hand]+camera[t], fx, fy, cx, cy)
        target_wrist = raw_pixels[t, hand]
        if new_iou[t, hand] > old_iou[t, hand] and \
                np.linalg.norm(new_wrist-target_wrist) < np.linalg.norm(old_wrist-target_wrist):
            accepted[t, hand] = True
        else:
            poses[t, list(ARMS[hand])] = original[t, list(ARMS[hand])]
    if (attempted & ~accepted).any():
        _, new_joints = mesh_and_joints(model, poses, beta, expr)
    # Guard actual wrist velocity against both the old output and raw WiLoR.
    # Remove the weaker endpoint of a bad edge before considering a whole-hand
    # fallback, so stable nearby contact frames are not discarded with it.
    reverted_hands = []
    temporal_bad_edges = [0, 0]
    temporal_removed_frames = [0, 0]
    pre_temporal_accepted = accepted.sum(axis=0).astype(int).tolist()
    for hand in (0, 1):
        if not accepted[:, hand].any():
            continue
        old_xy = project(old_joints[:, 20+hand]+camera, fx, fy, cx, cy)
        consecutive = (np.diff(indices) == 1) & \
            ~data['source_padding_mask'][:-1] & ~data['source_padding_mask'][1:] & \
            ~data['synthetic_bridge_mask'][:-1] & ~data['synthetic_bridge_mask'][1:]
        old_speed = np.linalg.norm(np.diff(old_xy, axis=0), axis=1)
        raw_speed = np.linalg.norm(np.diff(raw_pixels[:, hand], axis=0), axis=1)
        both_raw = attempted[:-1, hand] & attempted[1:, hand]
        reference_speed = np.where(both_raw, np.maximum(old_speed, raw_speed), old_speed)
        for iteration in range(8):
            new_xy = project(new_joints[:, 20+hand]+camera, fx, fy, cx, cy)
            new_speed = np.linalg.norm(np.diff(new_xy, axis=0), axis=1)
            bad = consecutive & (new_speed > reference_speed + 12.)
            if iteration == 0:
                temporal_bad_edges[hand] = int(bad.sum())
            if not bad.any():
                break
            remove = set()
            for edge in np.flatnonzero(bad):
                candidates = [t for t in (int(edge), int(edge)+1)
                              if accepted[t, hand]]
                if candidates:
                    remove.add(min(candidates,
                                   key=lambda t: float(new_iou[t, hand]-old_iou[t, hand])))
            if not remove:
                break
            for t in remove:
                poses[t, list(ARMS[hand])] = original[t, list(ARMS[hand])]
                accepted[t, hand] = False
                new_iou[t, hand] = old_iou[t, hand]
            temporal_removed_frames[hand] += len(remove)
            _, new_joints = mesh_and_joints(model, poses, beta, expr)
        new_xy = project(new_joints[:, 20+hand]+camera, fx, fy, cx, cy)
        new_speed = np.linalg.norm(np.diff(new_xy, axis=0), axis=1)
        bad = consecutive & (new_speed > reference_speed + 12.)
        if bad.any():
            poses[:, list(ARMS[hand])] = original[:, list(ARMS[hand])]
            accepted[:, hand] = False
            new_iou[:, hand] = old_iou[:, hand]
            reverted_hands.append(hand)
    if reverted_hands:
        _, new_joints = mesh_and_joints(model, poses, beta, expr)
    projected = project(new_joints+camera[:, None, :], fx, fy, cx, cy)
    projected[..., 0] = (projected[..., 0]+padx)*sx
    projected[..., 1] = (projected[..., 1]+pady)*sy
    data.update(poses=poses, root_pose=poses[:, 0].copy(),
                body_pose=poses[:, 1:22].reshape(n, 63).copy(),
                lhand_pose=poses[:, 25:40].reshape(n, 45).copy(),
                rhand_pose=poses[:, 40:55].reshape(n, 45).copy(),
                smpl_kp3d=new_joints.astype(np.float32),
                smplx_joint_proj=projected.astype(np.float32),
                smpl_kp3d_source=np.array('per_hand_wilor_pixel_fit'),
                smpl_kp3d_semantics=np.array('SMPL-X forward-kinematics joints after per-hand WiLoR fit'),
                fusion_method=np.array(str(data['fusion_method'])+'; per-hand WiLoR wrist and orientation fit'),
                refinement_attempted_mask=attempted,
                refinement_accepted_mask=accepted,
                refinement_hand_iou_old=np.nan_to_num(old_iou),
                refinement_hand_iou_new=np.nan_to_num(new_iou),
                refinement_raw_wrist_pixels=np.nan_to_num(raw_pixels),
                refinement_temporal_fallback_hands=np.array(reverted_hands, np.int8),
                mocap_framerate=np.asarray(fps, np.float32), source_fps=np.asarray(fps, np.float32))
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name+'.partial.npz')
    partial.unlink(missing_ok=True)
    np.savez_compressed(partial, **data)
    with np.load(partial, allow_pickle=False) as check:
        if not np.array_equal(check['smplx_expr'], expr) or \
                not np.array_equal(check['betas'], beta) or \
                not np.array_equal(check['source_frame_index'], indices) or \
                not np.isfinite(check['poses']).all():
            raise ValueError('Readback failed ' + str(output))
    os.replace(partial, output)
    return {'split': row['split'], 'id': row['id'], 'frames': n,
            'attempted': int(attempted.sum()), 'accepted': int(accepted.sum()),
            'pre_temporal_accepted': pre_temporal_accepted,
            'temporal_bad_edges': temporal_bad_edges,
            'temporal_removed_frames': temporal_removed_frames,
            'fallback_hands': reverted_hands, 'fps': fps,
            'mean_iou_gain_accepted': float(np.nanmean((new_iou-old_iou)[accepted]))
                                      if accepted.any() else 0.}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--raw-cache-dir', type=Path,
                        help='Use separately recovered WiLoR image-space hands; no GPU needed')
    parser.add_argument('--smplx-model-path', required=True)
    parser.add_argument('--mano-model-path', required=True)
    parser.add_argument('--vertex-map', type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())
    if rows and 'shard' in rows[0]:
        rows = [row for row in rows if row['shard'] == args.shard]
    if args.limit:
        rows = rows[:args.limit]
    torch.set_num_threads(4)
    model = smplx.create(model_path=args.smplx_model_path, model_type='smplx', gender='NEUTRAL',
                         use_pca=False, flat_hand_mean=True, num_betas=10,
                         num_expression_coeffs=10, use_face_contour=True).eval()
    mano = smplx.MANO(model_path=args.mano_model_path, is_rhand=True)
    with args.vertex_map.open('rb') as stream:
        hand_ids = pickle.load(stream, encoding='latin1')
    ids = {name: np.asarray(hand_ids[name+'_hand'], np.int64) for name in ('left', 'right')}
    faces = {name: model.faces[np.isin(model.faces, vertices).all(axis=1)]
             for name, vertices in ids.items()}
    pipe = None if args.raw_cache_dir is not None else WiLorHandPose3dEstimationPipeline(
        device=torch.device('cuda'), dtype=torch.float16, verbose=False)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / f'_shard_{args.shard:04d}.json'
    records = []
    failures = []
    for i, row in enumerate(rows, 1):
        path = args.output / row['split'] / (row['id']+'_mv3d.npz')
        if path.is_file():
            continue
        try:
            records.append(refine_one(row, path, model, mano.faces, ids, faces, pipe,
                                      args.raw_cache_dir))
        except Exception as error:
            import traceback
            failures.append({'split': row['split'], 'id': row['id'],
                             'error': str(error), 'traceback': traceback.format_exc()})
        if i % 10 == 0 or i == len(rows):
            report_path.write_text(json.dumps({'selected': len(rows), 'completed': len(records),
                                               'failures': failures, 'records': records}, indent=2)+'\n')
            print(json.dumps({'processed': i, 'selected': len(rows), 'completed': len(records),
                              'failed': len(failures)}), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
