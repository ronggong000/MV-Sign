"""Geometry helpers for per-hand image-space wrist alignment."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

ARMS = ((16, 18, 20), (17, 19, 21))


def aios_image_camera(width, height):
    if width / height > 16 / 9:
        padded_width, padded_height = width, int(width / (16 / 9))
        pad_x, pad_y = 0, (padded_height - height) // 2
    elif abs(width / height - 16 / 9) < 1e-4:
        padded_width, padded_height = width, height
        pad_x = pad_y = 0
    else:
        padded_width, padded_height = int(height * (16 / 9)), height
        pad_x, pad_y = (padded_width - width) // 2, 0
    short, long = min(padded_width, padded_height), max(padded_width, padded_height)
    target_short = 800
    if long / short * target_short > 1333:
        target_short = int(round(1333 * short / long))
    if padded_width < padded_height:
        target_width, target_height = target_short, int(target_short * padded_height / padded_width)
    else:
        target_height, target_width = target_short, int(target_short * padded_width / padded_height)
    sx, sy = target_width / padded_width, target_height / padded_height
    return (5000 / sx, 5000 / sy, target_width / (2 * sx)-pad_x,
            target_height / (2 * sy)-pad_y, sx, sy, pad_x, pad_y)


def silhouette(points, faces, height, width):
    mask = np.zeros((height, width), np.uint8)
    for triangle in np.rint(points[faces]).astype(np.int32):
        cv2.fillConvexPoly(mask, triangle, 255)
    return mask > 0


def mesh_and_joints(model, poses, beta, expression):
    n = len(poses)
    pose = np.asarray(poses, dtype=np.float32)
    with torch.no_grad():
        result = model(
            global_orient=torch.from_numpy(pose[:, 0]),
            body_pose=torch.from_numpy(pose[:, 1:22].reshape(n, 63)),
            left_hand_pose=torch.from_numpy(pose[:, 25:40].reshape(n, 45)),
            right_hand_pose=torch.from_numpy(pose[:, 40:55].reshape(n, 45)),
            jaw_pose=torch.from_numpy(pose[:, 22]),
            leye_pose=torch.zeros((n, 3)), reye_pose=torch.zeros((n, 3)),
            betas=torch.from_numpy(np.repeat(np.asarray(beta, np.float32)[None], n, axis=0)),
            expression=torch.from_numpy(np.asarray(expression, np.float32)),
            transl=torch.zeros((n, 3)), return_verts=True)
    return result.vertices.numpy(), result.joints.numpy()


def rest_joints(model, beta):
    with torch.no_grad():
        result = model(global_orient=torch.zeros((1, 3)),
                       body_pose=torch.zeros((1, 63)),
                       left_hand_pose=torch.zeros((1, 45)),
                       right_hand_pose=torch.zeros((1, 45)),
                       jaw_pose=torch.zeros((1, 3)),
                       leye_pose=torch.zeros((1, 3)),
                       reye_pose=torch.zeros((1, 3)),
                       betas=torch.from_numpy(np.asarray(beta, np.float32))[None],
                       expression=torch.zeros((1, 10)),
                       transl=torch.zeros((1, 3)), return_verts=False)
    return result.joints.numpy()[0, :22].astype(np.float64)


def joint_state(rest, parents, pose):
    local = Rotation.from_rotvec(np.asarray(pose[:22], np.float64)).as_matrix()
    rotations = np.empty((22, 3, 3), np.float64)
    positions = np.empty((22, 3), np.float64)
    rotations[0], positions[0] = local[0], rest[0]
    for joint in range(1, 22):
        parent = int(parents[joint])
        rotations[joint] = rotations[parent] @ local[joint]
        positions[joint] = positions[parent] + rotations[parent] @ (rest[joint]-rest[parent])
    return positions, rotations


def _apply_offsets(pose, joints, offsets):
    result = pose.copy()
    for joint, delta in zip(joints[:2], offsets.reshape(2, 3)):
        result[joint] = (Rotation.from_rotvec(delta)*Rotation.from_rotvec(pose[joint])).as_rotvec()
    return result


def solve_arm(rest, parents, pose, joints, target, prior):
    base_positions, base_rotations = joint_state(rest, parents, pose)
    base_wrist_global = base_rotations[joints[2]].copy()
    elbow_base = base_positions[joints[1]].copy()

    def residual(delta):
        altered = _apply_offsets(pose, joints, delta)
        positions = joint_state(rest, parents, altered)[0]
        return np.concatenate(((positions[joints[2]]-target)*1000,
                               (positions[joints[1]]-elbow_base)*100,
                               delta*25, (delta-prior)*10))

    bound = np.asarray([.7, .7, .7, 1., 1., 1.])
    fit = least_squares(residual, np.clip(prior, -bound, bound),
                        bounds=(-bound, bound), max_nfev=45,
                        ftol=1e-5, xtol=1e-5, gtol=1e-5)
    altered = _apply_offsets(pose, joints, fit.x)
    new_elbow_global = joint_state(rest, parents, altered)[1][joints[1]]
    altered[joints[2]] = Rotation.from_matrix(
        new_elbow_global.T @ base_wrist_global).as_rotvec()
    return altered, fit.x
