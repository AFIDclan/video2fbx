"""Stage 3: per-frame MHR estimates -> one motion file for Blender, plus the scene geometry
(ground plane, camera height and tilt) and a summary for the metadata.

Runs in the export venv (.venv). video2fbx.py calls it; by hand:

    .venv/Scripts/python pipeline/prepare_motion.py <params_dir> <out.npz> --info <out.json>
        [--fps 30] [--width 1920] [--height 1080] [--origin subject|camera] [--world_from <info.json>]

<params_dir>: per-frame .npz from smooth_motion.py (or raw from run_body4d.py).

The motion file holds, in Blender camera axes (x right, y forward, z up, metres, the camera at
the origin looking +Y):
  names, parents          the 127 MHR joints
  rest_R, rest_p          rest pose (this subject's proportions, no pose) at the origin
  pose_R, pose_p          per frame global joint rotations / positions
  rest_verts, faces, skin_idx, skin_w   LOD1 mesh in the rest pose, for skinning
  frame_idx               the clip frame each row is (a person can be missing in some frames)
  focal_px, width, height, fps
and the world it is exported in:
  world_R, world_t        p_world = world_R @ p + world_t
  cam_world               4x4 Blender object matrix of the camera in that world

World: Z up from a plane fitted to the feet's ground contacts, ground at z = 0, +Y the camera's
viewing direction along the ground. Origin under the subject's root on its first frame
(--origin subject) or under the camera (--origin camera). --world_from reuses another
person's world so several people share one scene.

Axes: MHR is Y-up centimetres; SAM-3D-Body's camera frame is OpenCV (y down, z forward) =
MHR scaled by 0.01 with y and z negated, plus pred_cam_t. Blender camera axes: x = x_cv,
y = z_cv, z = -y_cv; for MHR vectors that is (x, -z, y).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from mhr import MHR

A = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)     # MHR (Y up) -> Blender (Z up)
CV2B = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)  # OpenCV camera -> Blender camera axes
F = np.diag([1.0, -1.0, -1.0])                                    # MHR -> OpenCV axes
CAM_OBJ_R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)  # Blender camera object looking +Y, up +Z

LIMBS = {"left_arm": ("l_uparm", "l_lowarm", "l_wrist"), "right_arm": ("r_uparm", "r_lowarm", "r_wrist"),
         "left_leg": ("l_upleg", "l_lowleg", "l_foot"), "right_leg": ("r_upleg", "r_lowleg", "r_foot"),
         "torso": ("c_spine1", "c_spine3", "c_neck"), "head": ("c_head",)}


def quat_to_mat(q):
    """(..., 4) quaternions, x y z w -> (..., 3, 3)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def ranges(idx):
    """[3, 4, 5, 9] -> [[3, 5], [9, 9]]"""
    out = []
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def fit_ground(contacts, body_up):
    """contacts: list of (k, 3) lowest mesh points per frame, Blender camera axes. body_up: rough up.
    Plane through the frames where the body touches the ground (airborne frames are rejected as
    outliers above it). -> (unit up normal, a point on the plane, report dict)."""
    body_up = body_up / np.linalg.norm(body_up)
    keep = np.ones(len(contacts), bool)
    n, c = body_up, np.concatenate(contacts).mean(0)
    for _ in range(4):
        pts = np.concatenate([p for p, k in zip(contacts, keep) if k])
        c = pts.mean(0)
        _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
        n = vt[2] if vt[2] @ body_up > 0 else -vt[2]
        lowest = np.array([((p - c) @ n).min() for p in contacts])
        mad = 1.4826 * np.median(np.abs(lowest[keep] - np.median(lowest[keep])))
        keep = lowest < max(0.03, 3 * mad)
    spread = s[1] / np.sqrt(len(pts))           # std of the contacts across their narrower direction
    tilt = np.degrees(np.arccos(np.clip(n @ body_up, -1, 1)))
    method = "plane fit to foot contacts"
    if spread < 0.06 or tilt > 25:
        # contacts too bunched up to fix a tilt (standing still), or a fit that disagrees with the
        # body: up = the body's mean head-over-feet direction, height from the contacts
        n = body_up
        method = (f"mean body up direction (contacts {'too bunched up' if spread < 0.06 else f'tilted {tilt:.0f} deg'}"
                  " for a plane fit)")
    res = np.concatenate([(p - c) @ n for p, k in zip(contacts, keep) if k])
    return n, c, dict(method=method, contact_frames=int(keep.sum()), frames=len(contacts),
                      rms_m=round(float(np.sqrt((res ** 2).mean())), 4),
                      contact_spread_m=round(float(spread), 3), tilt_vs_body_up_deg=round(float(tilt), 1))


def world_from_ground(n, c, root0, origin):
    """Blender camera axes -> world (Z up = n, ground z = 0, +Y = view direction along the ground)."""
    f = np.array([0.0, 1.0, 0.0])
    y = f - (f @ n) * n
    y /= np.linalg.norm(y)
    x = np.cross(y, n)
    R = np.stack([x, y, n])
    t = np.array([0.0, 0.0, -(n @ c)])          # camera (origin) at its height above the ground
    if origin == "subject":
        r = R @ root0 + t
        t -= np.array([r[0], r[1], 0.0])
    return R, t


def camera_report(R, t, focal, W, H):
    fwd, right = R @ np.array([0.0, 1, 0]), R @ np.array([1.0, 0, 0])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R @ CAM_OBJ_R, t
    Mcv = np.eye(4)
    Mcv[:3, :3], Mcv[:3, 3] = R @ CV2B, t
    r6 = lambda a: np.round(a, 6).tolist()  # noqa: E731
    return dict(
        position_m=r6(t), height_above_ground_m=round(float(t[2]), 3),
        pitch_deg=round(float(np.degrees(np.arcsin(fwd[2]))), 2),
        roll_deg=round(float(np.degrees(np.arcsin(right[2]))), 2),
        world_from_camera_blender=r6(M), world_from_camera_opencv=r6(Mcv),
        hfov_deg=round(float(np.degrees(2 * np.arctan(W / 2 / focal))), 2),
        vfov_deg=round(float(np.degrees(2 * np.arctan(H / 2 / focal))), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params_dir")
    ap.add_argument("out")
    ap.add_argument("--info", help="write a JSON summary here")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--assets", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "assets", "mhr"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--origin", choices=["subject", "camera"], default="subject")
    ap.add_argument("--world_from", help="reuse the world of another person's --info JSON")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.params_dir, "*.npz")))
    if not files:
        raise SystemExit(f"no .npz in {args.params_dir}")
    frames = [dict(np.load(f)) for f in files]
    frame_idx = np.array([int(os.path.basename(f)[:-4]) for f in files])
    T = len(frames)
    print(f"{T} frames ({frame_idx[0]}..{frame_idx[-1]})")

    model = MHR.from_files(args.assets, device="cpu", lod=1)
    rig = np.load(os.path.join(args.assets, "rig.npz"))
    lod = np.load(os.path.join(args.assets, "lod1.npz"))
    names = [str(n) for n in rig["joint_names"]]
    J = {n: i for i, n in enumerate(names)}
    parents = rig["joint_parents"].astype(np.int32)
    scaling = rig["scaling_parameters"][:204]

    shape = torch.tensor(frames[0]["shape_params"])[None]
    expr = torch.zeros(1, 72)
    params = torch.tensor(np.stack([f["mhr_model_params"] for f in frames]))
    cam_t = np.stack([f["pred_cam_t"] for f in frames]).astype(np.float64)       # OpenCV
    # rough up (Blender camera axes): the body's mean head-over-feet direction
    jc = np.stack([f["pred_joint_coords"] for f in frames]).astype(np.float64) @ CV2B.T
    up0 = jc[:, J["c_head"]] - 0.5 * (jc[:, J["l_foot"]] + jc[:, J["r_foot"]])
    up0 = (up0 / np.linalg.norm(up0, axis=1, keepdims=True)).mean(0)
    up0 /= np.linalg.norm(up0)
    skel, contacts = [], []
    with torch.no_grad():
        for a in range(0, T, 128):                    # in chunks: posed meshes are 18k verts a frame
            b = min(T, a + 128)
            v, sk = model(shape.expand(b - a, -1), params[a:b], expr.expand(b - a, -1), apply_correctives=False)
            skel.append(sk.numpy().astype(np.float64))
            if a == 0:
                verts0 = v.numpy()
            vb = np.einsum("ij,tvj->tvi", A, v.numpy().astype(np.float64) * 0.01) + (cam_t[a:b] @ CV2B.T)[:, None]
            for k in range(b - a):                     # each frame: the mesh's lowest 1 cm (soles in contact)
                h = vb[k] @ up0
                sel = np.where(h < h.min() + 0.01)[0]
                contacts.append(vb[k][sel[:: max(1, len(sel) // 40)]])
        rest_params = torch.zeros(1, 204)
        rest_params[0, torch.tensor(scaling)] = params[0, torch.tensor(scaling)]
        rest_verts, rest_skel = model(shape, rest_params, expr, apply_correctives=False)
    skel = np.concatenate(skel)
    rest_skel = rest_skel[0].numpy().astype(np.float64)

    # sanity: our joints and rotations vs what SAM-3D-Body reported
    P = frames[0]["pred_joint_coords"]
    Jcv = (skel[0, :, :3] * 0.01) @ F.T
    joint_err_mm = float(np.abs(Jcv - P).max() * 1000)
    msg = f"joint check vs pred_joint_coords: max {joint_err_mm:.2f} mm"
    if "visibility" not in frames[0]:   # raw estimates (the smoother doesn't rewrite pred_global_rots)
        msg += f"; rotations max {np.abs(F @ quat_to_mat(skel[0, :, 3:7]) @ F - frames[0]['pred_global_rots']).max():.1e}"
    print(msg)

    pose_p = np.einsum("ij,tkj->tki", A, skel[:, :, :3] * 0.01) + (cam_t @ CV2B.T)[:, None, :]
    pose_R = np.einsum("ij,tkjl->tkil", A, quat_to_mat(skel[:, :, 3:7]))
    rest_p = (rest_skel[:, :3] * 0.01) @ A.T
    rest_R = np.einsum("ij,kjl->kil", A, quat_to_mat(rest_skel[:, 3:7]))
    rv = (rest_verts[0].numpy().astype(np.float64) * 0.01) @ A.T

    # posed mesh check: skin the rest mesh with our rigid matrices, compare with MHR's own
    Mr = np.zeros((127, 4, 4)); Mr[:, :3, :3] = rest_R; Mr[:, :3, 3] = rest_p; Mr[:, 3, 3] = 1
    Mp = np.zeros((127, 4, 4)); Mp[:, :3, :3] = pose_R[0]; Mp[:, :3, 3] = pose_p[0]; Mp[:, 3, 3] = 1
    K = Mp @ np.linalg.inv(Mr)
    idx, w = lod["skin_indices"], lod["skin_weights"]
    skinned = np.einsum("vk,vkij,vj->vi", w, K[idx], np.c_[rv, np.ones(len(rv))])[:, :3]
    ref = (verts0[0] * 0.01) @ A.T + cam_t[0] @ CV2B.T
    skin_err_mm = float(np.linalg.norm(skinned - ref, axis=1).mean() * 1000)
    print(f"skinning check (rigid matrices vs MHR): mean {skin_err_mm:.1f} mm")

    focal = float(frames[0]["focal_length"])
    W, H = args.width, args.height

    # ---- ground and world ----
    up, c, ground = fit_ground(contacts, up0)
    if args.world_from:
        with open(args.world_from) as f:
            wf = json.load(f)
        world_R, world_t = np.array(wf["world_R"]), np.array(wf["world_t"])
        ground["method"] = f"shared with {os.path.basename(args.world_from)}"
    else:
        world_R, world_t = world_from_ground(up, c, pose_p[0, J["root"]], args.origin)
    cam = camera_report(world_R, world_t, focal, W, H)
    cam_world = np.array(cam["world_from_camera_blender"])
    print(f"ground: {ground['method']}, rms {ground['rms_m'] * 100:.1f} cm over {ground['contact_frames']} frames; "
          f"camera {cam['height_above_ground_m']:.2f} m up, pitch {cam['pitch_deg']:+.1f} deg, roll {cam['roll_deg']:+.1f} deg")

    np.savez_compressed(
        args.out, names=np.array(names), parents=parents,
        rest_R=rest_R, rest_p=rest_p, pose_R=pose_R, pose_p=pose_p,
        rest_verts=rv, faces=lod["faces"], skin_idx=idx, skin_w=w,
        focal_px=np.float64(focal), width=W, height=H, fps=args.fps,
        frame_idx=frame_idx, frame_names=np.array([os.path.basename(f)[:-4] for f in files]),
        world_R=world_R, world_t=world_t, cam_world=cam_world,
    )
    print(f"wrote {args.out}")

    if args.info:
        root_w = pose_p[:, J["root"]] @ world_R.T + world_t
        vis = np.stack([f["visibility"] for f in frames]) if "visibility" in frames[0] else None
        limbs = {}
        if vis is not None:
            for k, js in LIMBS.items():
                v = vis[:, [J[j] for j in js]].mean(1)
                limbs[k] = dict(mean=round(float(v.mean()), 3),
                                low_visibility_frames=ranges(frame_idx[v < 0.3].tolist()))
        info = dict(
            frames=T, first_frame=int(frame_idx[0]), last_frame=int(frame_idx[-1]),
            missing_frames=ranges(sorted(set(range(frame_idx[0], frame_idx[-1] + 1)) - set(frame_idx.tolist()))),
            focal_px=focal, width=W, height=H, fps=args.fps,
            subject_height_m=round(float(rv[:, 2].max() - rv[:, 2].min()), 3),
            ground=ground, camera=cam,
            world_R=world_R.tolist(), world_t=np.round(world_t, 6).tolist(),
            up_in_camera_opencv=np.round(CV2B.T @ up, 4).tolist(),
            root_path_m=dict(start=np.round(root_w[0], 3).tolist(), end=np.round(root_w[-1], 3).tolist(),
                             distance_from_camera_m=[round(float(np.linalg.norm(pose_p[:, J["root"]], axis=1).min()), 2),
                                                     round(float(np.linalg.norm(pose_p[:, J["root"]], axis=1).max()), 2)]),
            visibility=limbs or None,
            checks=dict(joint_max_err_mm=round(joint_err_mm, 3), skinning_mean_err_mm=round(skin_err_mm, 2)),
        )
        with open(args.info, "w") as f:
            json.dump(info, f, indent=2)
        print(f"wrote {args.info}")


if __name__ == "__main__":
    main()
