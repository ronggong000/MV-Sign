"""Refine BANZ-FS fusion with per-hand HaMeR pixel anchors.

This is a second stage over existing News/Web single-view and Lab multiview
NPZs. It preserves all input fields and only changes a hand's shoulder,
elbow and wrist rotations when that hand's projected mesh mask improves over
the original fusion. Missing or synthetic front frames are left untouched.
"""
import argparse
import json
import os
import pickle
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import smplx
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mmw_auslan.wrist_helpers import (ARMS, aios_image_camera, joint_state,
                                     mesh_and_joints, rest_joints, silhouette,
                                     solve_arm)  # noqa: E402

ROOT = None
SOURCE = None


def to_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def joint_positions(rest, parents, pose):
    return joint_state(rest, parents, pose)[0]


def project(points, fx, fy, cx, cy):
    return np.stack((points[..., 0] / points[..., 2] * fx + cx,
                     points[..., 1] / points[..., 2] * fy + cy), axis=-1)


def raw_folder(split, name, data):
    if split == 'News':
        return ROOT / 'output/News_FS_Recognition_Frames' / name.split('|')[0] / name
    if split == 'Lab':
        return ROOT / 'output/Lab_FS_Recognition_Frames' / Path(str(data['source_video'])).name
    return ROOT / 'output/Web_FS_Recognition_Frames' / name


def image_folder(split, name, data):
    if split == 'Lab':
        return Path(str(data['source_video']))
    if split == 'News':
        return ROOT / 'News_FS_Recognition_Frames' / name.split('|')[0] / name
    return ROOT / 'Web_FS_Recognition_Frames' / name


def raw_frame_number(split, data, frame):
    if split == 'Lab':
        if bool(data['source_padding_mask'][frame]) or bool(data['synthetic_bridge_mask'][frame]):
            return None
        index = int(data['source_frame_index'][frame])
        return index + 1 if index >= 0 else None
    return frame + 1


def hand_iou(candidate, reference):
    union = np.count_nonzero(candidate | reference)
    return np.count_nonzero(candidate & reference) / union if union else 0.0


WRIST_CHAINS = ((0, 3, 6, 9, 13, 16, 18, 20),
                (0, 3, 6, 9, 14, 17, 19, 21))


def global_wrist_rotations(poses, hand):
    chain = WRIST_CHAINS[hand]
    rotation = Rotation.from_rotvec(poses[:, chain[0]])
    for joint in chain[1:]:
        rotation = rotation * Rotation.from_rotvec(poses[:, joint])
    return rotation


def guard_wrist_rotations(source, position_only, candidate, attempted):
    """Keep source global orientation when image-space fitting causes a flip.

    The arm solver preserves source global wrist orientation while moving the
    wrist. Restoring its wrist local rotation therefore leaves the improved
    wrist position intact, including in the three-view Lab result.
    """
    retained = attempted.copy()
    n = len(candidate)
    valid_edges = np.ones(max(n-1, 0), bool)
    if {'source_frame_index', 'source_padding_mask',
        'synthetic_bridge_mask'} <= set(source):
        valid_edges &= np.diff(source['source_frame_index']) == 1
        valid_edges &= ~source['source_padding_mask'][:-1] & ~source['source_padding_mask'][1:]
        valid_edges &= ~source['synthetic_bridge_mask'][:-1] & ~source['synthetic_bridge_mask'][1:]
    for hand in (0, 1):
        wrist = 20 + hand
        old = global_wrist_rotations(source['poses'], hand)
        old_velocity = (old[:-1].inv() * old[1:]).magnitude()
        for _ in range(n + 1):
            current = global_wrist_rotations(candidate, hand)
            delta = (old.inv() * current).magnitude()
            large = retained[:, hand] & (delta > np.deg2rad(45))
            # Bring an otherwise good pixel fit just inside the rotation cap.
            # A hard reset to the source pose can create a one-frame flip and
            # discard the HaMeR wrist position even when the excess is tiny.
            for frame in np.flatnonzero(large):
                relative = old[frame].inv() * current[frame]
                bounded = old[frame] * Rotation.from_rotvec(
                    relative.as_rotvec() * (np.deg2rad(44) / delta[frame]))
                parent = Rotation.identity()
                for joint in WRIST_CHAINS[hand][:-1]:
                    parent = parent * Rotation.from_rotvec(candidate[frame, joint])
                candidate[frame, wrist] = (parent.inv() * bounded).as_rotvec()
            if large.any():
                current = global_wrist_rotations(candidate, hand)
            new_velocity = (current[:-1].inv() * current[1:]).magnitude()
            spike = valid_edges & (new_velocity > np.deg2rad(45)) & \
                (new_velocity > old_velocity + np.deg2rad(25))
            reset = np.zeros(n, bool)
            edges = np.flatnonzero(spike)
            reset[edges] |= retained[edges, hand]
            reset[edges + 1] |= retained[edges + 1, hand]
            if not reset.any():
                if spike.any():
                    raise ValueError(f'Unresolved wrist rotation jump, hand {hand}')
                break
            candidate[reset, wrist] = position_only[reset, wrist]
            retained[reset, hand] = False
        else:
            raise ValueError(f'Wrist rotation guard did not converge, hand {hand}')
    return retained


def new_rotation_spike_hands(source, pose, accepted):
    """Find accepted hands whose final IoU gating introduced a wrist flip."""
    n = len(pose)
    valid_edges = np.ones(max(n - 1, 0), bool)
    if {'source_frame_index', 'source_padding_mask',
        'synthetic_bridge_mask'} <= set(source):
        valid_edges &= np.diff(source['source_frame_index']) == 1
        valid_edges &= ~source['source_padding_mask'][:-1] & ~source['source_padding_mask'][1:]
        valid_edges &= ~source['synthetic_bridge_mask'][:-1] & ~source['synthetic_bridge_mask'][1:]
    result = set()
    for hand in (0, 1):
        old = global_wrist_rotations(source['poses'], hand)
        new = global_wrist_rotations(pose, hand)
        old_velocity = (old[:-1].inv() * old[1:]).magnitude()
        new_velocity = (new[:-1].inv() * new[1:]).magnitude()
        changed = accepted[:-1, hand] | accepted[1:, hand]
        spike = changed & valid_edges & (new_velocity > np.deg2rad(45)) & \
            (new_velocity > old_velocity + np.deg2rad(25))
        if spike.any():
            result.add(hand)
    return result


def refine_one(model, mano_faces, ids, faces, split, source, output,
               disable_orientation_hands=()):
    with np.load(source, allow_pickle=False) as src:
        data = {key: src[key].copy() for key in src.files}
    n = len(data['poses'])
    name = source.name.removesuffix('_aioshamer.npz').removesuffix('_multiview.npz')
    folder = raw_folder(split, name, data)
    pkl_path = folder / 'hamer/hamer.pkl'
    if not pkl_path.is_file():
        raise FileNotFoundError(pkl_path)
    with pkl_path.open('rb') as stream:
        raw = pickle.load(stream)
    first_image = image_folder(split, name, data) / 'images/0001.jpg'
    image = cv2.imread(str(first_image))
    if image is None:
        raise FileNotFoundError(first_image)
    height, width = image.shape[:2]
    fx, fy, cx, cy, sx, sy, padx, pady = aios_image_camera(width, height)
    hf = 1000 / 256 * max(width, height)
    beta, expr, cam = data['betas'], data['smplx_expr'], data['cam_trans']
    original = data['poses'].copy()
    rest = rest_joints(model, beta)
    parents = model.parents.cpu().numpy()
    old_verts, old_joints = mesh_and_joints(model, original, beta, expr)
    pose = original.copy()
    previous = [np.zeros(6), np.zeros(6)]
    raw_hands = {}
    attempted = np.zeros((n, 2), bool)
    raw_pixels = np.full((n, 2, 2), np.nan, np.float64)
    for t in range(n):
        number = raw_frame_number(split, data, t)
        if number is None:
            continue
        entry = raw.get(f'{number:04d}.jpg')
        if entry is None:
            continue
        output_raw, centers, _, sides, hcam = entry
        sides = to_numpy(sides).reshape(-1).astype(int)
        centers = to_numpy(centers).reshape(-1, 2)
        hverts = to_numpy(output_raw['pred_vertices']).copy()
        hkeypoints = to_numpy(output_raw['pred_keypoints_3d']).copy()
        hverts[:, :, 0] *= (2*sides-1)[:, None]
        hkeypoints[:, :, 0] *= (2*sides-1)[:, None]
        base = joint_positions(rest, parents, original[t])[[20, 21]]
        for hand, joints in enumerate(ARMS):
            if not bool(data['hamer_hand_source_mask'][t, hand]):
                continue
            candidates = np.flatnonzero(sides == hand)
            if not len(candidates):
                continue
            old_px = project(old_joints[t, 20+hand] + cam[t], fx, fy, cx, cy)
            index = int(candidates[np.argmin(np.linalg.norm(centers[candidates]-old_px, axis=1))])
            hcamera = np.asarray(hcam)[index]
            target_vertices = hverts[index] + hcamera
            target_pixels = project(target_vertices, hf, hf, width/2, height/2)
            wrist_pixel = project(hkeypoints[index, 0] + hcamera,
                                  hf, hf, width/2, height/2)
            depth = base[hand, 2] + cam[t, 2]
            if depth <= 0 or not np.isfinite(wrist_pixel).all():
                continue
            target_camera = np.array([(wrist_pixel[0]-cx)*depth/fx,
                                      (wrist_pixel[1]-cy)*depth/fy,
                                      depth])
            target_model = target_camera - cam[t]
            updated, offset = solve_arm(rest, parents, pose[t], joints,
                                        target_model, previous[hand])
            pose[t] = updated
            previous[hand] = offset
            raw_hands[(t, hand)] = target_pixels
            raw_pixels[t, hand] = wrist_pixel
            attempted[t, hand] = True
    orientation_retained = np.zeros((n, 2), bool)
    if attempted.any():
        position_only = pose.copy()
        anchored_verts, anchored_joints = mesh_and_joints(model, pose, beta, expr)
        sample = np.arange(0, 778, 3)
        for t, hand in np.argwhere(attempted):
            if hand in disable_orientation_hands:
                continue
            name_hand = 'left' if hand == 0 else 'right'
            selected = ids[name_hand][sample]
            target = raw_hands[(t, hand)][sample]
            wrist = anchored_joints[t, 20+hand] + cam[t]
            relative = anchored_verts[t, selected] + cam[t] - wrist

            def residual(angle):
                moved = Rotation.from_rotvec(angle).apply(relative) + wrist
                projected = project(moved, fx, fy, cx, cy)
                return np.r_[(projected-target).reshape(-1), angle*2]

            fit = least_squares(residual, np.zeros(3),
                                bounds=(-np.ones(3)*1.2, np.ones(3)*1.2),
                                loss='soft_l1', f_scale=5, max_nfev=55)
            global_rotations = joint_state(rest, parents, pose[t])[1]
            wrist_joint = 20+hand
            # Allow a small overshoot and clamp the resulting global wrist
            # rotation in guard_wrist_rotations before the IoU gate.
            if np.isfinite(fit.x).all() and Rotation.from_rotvec(fit.x).magnitude() <= np.deg2rad(50):
                new_global = Rotation.from_rotvec(fit.x).as_matrix() @ global_rotations[wrist_joint]
                pose[t, wrist_joint] = Rotation.from_matrix(
                    global_rotations[parents[wrist_joint]].T @ new_global).as_rotvec()
                orientation_retained[t, hand] = True
        orientation_retained = guard_wrist_rotations(data, position_only, pose,
                                                      orientation_retained)
        new_verts, new_joints = mesh_and_joints(model, pose, beta, expr)
    else:
        new_verts, new_joints = old_verts, old_joints
    accepted = np.zeros((n, 2), bool)
    iou_old = np.full((n, 2), np.nan, np.float32)
    iou_new = np.full((n, 2), np.nan, np.float32)
    for t, hand in np.argwhere(attempted):
        name_hand = 'left' if hand == 0 else 'right'
        raw_mask = silhouette(raw_hands[(t, hand)], mano_faces, height, width)
        old_mask = silhouette(project(old_verts[t] + cam[t], fx, fy, cx, cy),
                              faces[name_hand], height, width)
        new_mask = silhouette(project(new_verts[t] + cam[t], fx, fy, cx, cy),
                              faces[name_hand], height, width)
        before = hand_iou(old_mask, raw_mask)
        after = hand_iou(new_mask, raw_mask)
        iou_old[t, hand], iou_new[t, hand] = before, after
        if after > before:
            accepted[t, hand] = True
        else:
            for joint in ARMS[hand]:
                pose[t, joint] = original[t, joint]
            orientation_retained[t, hand] = False
    if np.any(attempted & ~accepted):
        _, new_joints = mesh_and_joints(model, pose, beta, expr)
    spikes = new_rotation_spike_hands(data, pose, accepted)
    if spikes:
        disabled = set(disable_orientation_hands)
        if spikes <= disabled:
            raise ValueError(f'{source.name}: rotation spikes remain after position-only rerun')
        return refine_one(model, mano_faces, ids, faces, split, source, output,
                          disabled | spikes)
    camera_joints = new_joints + cam[:, None, :]
    projected = project(camera_joints, fx, fy, cx, cy)
    projected[..., 0] = (projected[..., 0] + padx) * sx
    projected[..., 1] = (projected[..., 1] + pady) * sy
    if new_joints.shape != data['smpl_kp3d'].shape:
        raise ValueError(f'{source.name}: joint shape {new_joints.shape}')
    data.update(poses=pose, root_pose=pose[:, 0].copy(),
                body_pose=pose[:, 1:22].reshape(n, 63).copy(),
                lhand_pose=pose[:, 25:40].reshape(n, 45).copy(),
                rhand_pose=pose[:, 40:55].reshape(n, 45).copy(),
                smpl_kp3d=new_joints.astype(np.float32),
                smplx_joint_proj=projected.astype(np.float32),
                smpl_kp3d_source=np.array('per_hand_pixel_fit'),
                smpl_kp3d_semantics=np.array('SMPL-X forward-kinematics joints after per-hand pixel fit'),
                fusion_method=np.array(str(data['fusion_method'])+'; per-hand pixel wrist and orientation fit'),
                refinement_attempted_mask=attempted,
                refinement_accepted_mask=accepted,
                refinement_orientation_accepted_mask=orientation_retained,
                refinement_hand_iou_old=iou_old,
                refinement_hand_iou_new=iou_new,
                refinement_raw_wrist_pixels=raw_pixels)
    partial = output.with_name(output.name + '.partial.npz')
    partial.unlink(missing_ok=True)
    np.savez_compressed(partial, **data)
    with np.load(partial, allow_pickle=False) as check:
        if not np.array_equal(check['image_idx'], data['image_idx']) or \
           not np.array_equal(check['smplx_expr'], expr) or \
           not np.array_equal(check['betas'], beta) or \
           not np.isfinite(check['poses']).all():
            raise ValueError(f'{source.name}: output readback failed')
    os.replace(partial, output)
    return dict(frames=n, attempted=int(attempted.sum()), accepted=int(accepted.sum()),
                skipped=int(attempted.sum()-accepted.sum()),
                mean_iou_gain=float(np.nanmean((iou_new-iou_old)[accepted])) if accepted.any() else 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('News', 'Lab', 'Web'), required=True)
    parser.add_argument('--dataset-root', type=Path, required=True,
                        help='BANZ_FS/Fingerspelling_Recognition root')
    parser.add_argument('--source-root', type=Path, required=True,
                        help='Already fused News, Lab and Web NPZ root')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smplx-model-path', required=True)
    parser.add_argument('--mano-model-path', required=True)
    parser.add_argument('--vertex-map', type=Path, required=True,
                        help='MANO_SMPLX_vertex_ids.pkl')
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--sample', action='append')
    parser.add_argument('--repair-manifest', type=Path,
                        help='JSON mapping split and filename to hands requiring position-only rerun')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    global ROOT, SOURCE
    ROOT, SOURCE = args.dataset_root, args.source_root
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error('Invalid shard assignment')
    torch.set_num_threads(4)
    model = smplx.create(model_path=args.smplx_model_path, model_type='smplx',
                         gender='NEUTRAL', use_pca=False, flat_hand_mean=True,
                         num_betas=10, num_expression_coeffs=10,
                         use_face_contour=True).eval()
    mano = smplx.MANO(model_path=args.mano_model_path, is_rhand=True)
    with args.vertex_map.open('rb') as stream:
        hand_ids = pickle.load(stream, encoding='latin1')
    ids = {name: np.asarray(hand_ids[name+'_hand'], np.int64)
           for name in ('left', 'right')}
    faces = {name: model.faces[np.isin(model.faces, vertices).all(axis=1)]
             for name, vertices in ids.items()}
    files = sorted((SOURCE / args.split).glob('*.npz'))
    repair_hands = {}
    if args.repair_manifest:
        repair_hands = json.loads(args.repair_manifest.read_text()).get(args.split, {})
        files = [path for path in files if path.name in repair_hands]
        if len(files) != len(repair_hands):
            raise ValueError('Repair manifest contains missing source files')
    if args.sample:
        selected = set(args.sample)
        files = [path for path in files if path.name in selected]
        if len(files) != len(selected):
            raise ValueError('One or more requested sample files are missing')
    else:
        files = [path for index, path in enumerate(files)
                 if index % args.shards == args.shard]
    args.output.mkdir(parents=True, exist_ok=True)
    totals = dict(split=args.split, shard=args.shard, clips=len(files),
                  completed=0, existing=0, failed=0, frames=0,
                  attempted=0, accepted=0, skipped=0)
    failures = []
    for index, source in enumerate(files, 1):
        target = args.output / source.name
        if target.exists() and not args.overwrite:
            totals['existing'] += 1
            continue
        try:
            result = refine_one(model, mano.faces, ids, faces,
                                args.split, source, target,
                                repair_hands.get(source.name, ()))
            totals['completed'] += 1
            for key in ('frames', 'attempted', 'accepted', 'skipped'):
                totals[key] += result[key]
        except Exception:
            totals['failed'] += 1
            failures.append(dict(file=str(source), traceback=traceback.format_exc()))
        if index % 25 == 0 or index == len(files):
            print(json.dumps(dict(processed=index, **totals)), flush=True)
    report = args.output / f'_refine_{args.split.lower()}_shard_{args.shard}.json'
    report.write_text(json.dumps(dict(summary=totals, failures=failures), indent=2) + '\n')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
