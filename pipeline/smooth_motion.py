"""Smooth a whole clip of sam-body4d per-frame MHR estimates, trusting each joint by how much
of it the camera can see, then clamp to MHR's joint limits.

Runs in the export venv (.venv). video2fbx.py calls it; by hand:

    .venv/Scripts/python pipeline/smooth_motion.py <params_dir> <masks_dir> <out_params_dir>
        [--person_id 1] [--fps 30] [--sigma_deg 2] [--accel_deg 10] [--max_ratio 40] [--no_limits]

<params_dir>: <body4d>/params_4d_individual/<id>/ from run_body4d.py (raw per-frame estimates:
SAM-3D-Body's own smoothing is off there, as it restarts every batch). <masks_dir>:
<body4d>/masks/ (SAM-3 masks). Writes the same per-frame .npz files with mhr_model_params,
pred_cam_t and pred_joint_coords replaced, plus 'visibility' (per joint, 0..1), for
prepare_motion.py.

The rates are tuned at 30 fps and given per 30 fps frame; at another --fps the process
noise is rescaled so the filter means the same thing in seconds.

1. Visibility. Each frame's raw mesh is projected into the camera; a vertex counts as
   seen if it is the front surface there (a coarse z-buffer) and inside the person's
   mask. A joint's visibility is the seen fraction of the vertices that move with it
   (its subtree). A pose parameter's is the mean over the joints it drives.
2. Smoothing. Each pose parameter is a constant-velocity Kalman filter run forwards and
   backwards (RTS: no lag). Its per-frame measurement noise is sigma / visibility (capped
   at max_ratio x sigma): a seen joint's estimate passes nearly unchanged (fast real
   motion such as a throw survives), a hidden one leans on its neighbours in time. One
   reweighting pass downweights isolated outliers. The global rotation is smoothed as a
   quaternion (its Euler angles flip between equivalent solutions), the camera-space
   translation per axis.
3. Joint limits. Pose parameters are clamped to rig.npz's limit_min / limit_max.
"""
import argparse
import glob
import os

import cv2
from PIL import Image
import numpy as np
import torch
from mhr import MHR

F_CV = np.array([1.0, -1.0, -1.0])  # MHR axes -> OpenCV camera axes


# ---------------------------------------------------------------- rotations (MHR: R = Rz Ry Rx)
def euler_to_quat(e):
    """(..., 3) roll pitch yaw -> (..., 4) x y z w, as mhr._torch_rig._euler_xyz_to_quaternion."""
    r, p, y = e[..., 0] * 0.5, e[..., 1] * 0.5, e[..., 2] * 0.5
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy], -1)


def quat_to_euler_near(q, prev):
    """x y z w -> the roll pitch yaw (of the two equivalent solutions, each unwrapped) nearest prev."""
    x, y, z, w = q
    R20 = 2 * (x * z - w * y)
    R21, R22 = 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    R10, R00 = 2 * (x * y + w * z), 1 - 2 * (y * y + z * z)
    p = np.arcsin(np.clip(-R20, -1, 1))
    a = np.array([np.arctan2(R21, R22), p, np.arctan2(R10, R00)])
    b = np.array([a[0] + np.pi, np.pi - p, a[2] + np.pi])
    best = None
    for c in (a, b):
        c = prev + (c - prev + np.pi) % (2 * np.pi) - np.pi  # unwrap each angle toward prev
        if best is None or np.abs(c - prev).sum() < np.abs(best - prev).sum():
            best = c
    return best


# ---------------------------------------------------------------- smoother
def rts_smooth(z, sigma, accel):
    """Constant-velocity Kalman + RTS smoother over axis 0.
    z: (T, N) measurements, sigma: (T, N) measurement std, accel: (N,) process accel std per frame^2."""
    T, N = z.shape
    Fm = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = (accel ** 2)[:, None, None] * np.array([[0.25, 0.5], [0.5, 1.0]])[None]
    xf = np.zeros((T, N, 2))
    Pf = np.zeros((T, N, 2, 2))
    xp_all = np.zeros((T, N, 2))
    Pp_all = np.zeros((T, N, 2, 2))
    x = np.stack([z[0], np.zeros(N)], -1)
    P = np.zeros((N, 2, 2))
    P[:, 0, 0] = sigma[0] ** 2
    P[:, 1, 1] = (accel * 10) ** 2
    for t in range(T):
        if t > 0:
            x = x @ Fm.T
            P = Fm @ P @ Fm.T + Q
        xp_all[t], Pp_all[t] = x, P
        S = P[:, 0, 0] + sigma[t] ** 2
        K = P[:, :, 0] / S[:, None]
        x = x + K * (z[t] - x[:, 0])[:, None]
        P = P - K[:, :, None] * P[:, 0, :][:, None, :]
        xf[t], Pf[t] = x, P
    xs = xf.copy()
    for t in range(T - 2, -1, -1):
        C = Pf[t] @ Fm.T @ np.linalg.inv(Pp_all[t + 1])
        xs[t] = xf[t] + np.einsum("nij,nj->ni", C, xs[t + 1] - xp_all[t + 1])
    return xs[:, :, 0]


def robust_smooth(z, sigma, accel, k=4.0):
    """rts_smooth, then once more with frames whose residual exceeds k sigma downweighted."""
    s = rts_smooth(z, sigma, accel)
    r = np.abs(z - s) / sigma
    return rts_smooth(z, sigma * np.maximum(1.0, r / k), accel)


# ---------------------------------------------------------------- visibility
def vertex_visibility(Xcv, focal, W, H, mask, cell=4, tol=0.04):
    """Xcv: (V, 3) OpenCV camera-space vertices (m). mask: (H, W) bool. -> (V,) bool seen."""
    gw, gh = W // cell, H // cell
    Z = Xcv[:, 2]
    u = focal * Xcv[:, 0] / Z + W / 2
    v = focal * Xcv[:, 1] / Z + H / 2
    ui = np.clip((u / cell).astype(int), 0, gw - 1)
    vi = np.clip((v / cell).astype(int), 0, gh - 1)
    zbuf = np.full((gh, gw), np.inf, np.float32)
    np.minimum.at(zbuf, (vi, ui), Z.astype(np.float32))
    zbuf = cv2.erode(zbuf, np.ones((5, 5), np.uint8))  # fill the gaps between splats with the front surface
    front = Z <= zbuf[vi, ui] + tol
    m = cv2.resize(mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H) & m[vi, ui]
    return front & inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params_dir")
    ap.add_argument("masks_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--assets", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "assets", "mhr"))
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate of the clip")
    ap.add_argument("--person_id", type=int, default=1)
    ap.add_argument("--sigma_deg", type=float, default=2.0, help="measurement std of a fully seen joint")
    ap.add_argument("--accel_deg", type=float, default=10.0, help="process accel std, deg / (30 fps frame)^2")
    ap.add_argument("--max_ratio", type=float, default=40.0, help="cap on sigma / visibility, in sigmas")
    ap.add_argument("--no_limits", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.params_dir, "*.npz")))
    frames = [dict(np.load(f)) for f in files]
    T = len(frames)
    masks = []
    for f in files:
        mp = os.path.join(args.masks_dir, os.path.basename(f)[:-4] + ".png")
        masks.append(np.array(Image.open(mp)) == args.person_id)  # palette PNG: index = person id
    H, W = masks[0].shape[:2]
    focal = float(frames[0]["focal_length"])

    rig = np.load(os.path.join(args.assets, "rig.npz"))
    lod = np.load(os.path.join(args.assets, "lod1.npz"))
    parents = rig["joint_parents"].astype(int)
    names = [str(n) for n in rig["joint_names"]]
    pose_mask = rig["pose_parameters"][:204].astype(bool)
    rigid = np.where(rig["rigid_parameters"][:204])[0]          # tx ty tz rx ry rz
    nj = len(names)

    model = MHR.from_files(args.assets, device="cpu", lod=1)
    shape = torch.tensor(frames[0]["shape_params"])[None]
    expr = torch.zeros(1, 72)
    P0 = np.stack([f["mhr_model_params"] for f in frames]).astype(np.float64)
    cam_t = np.stack([f["pred_cam_t"] for f in frames]).astype(np.float64)
    with torch.no_grad():
        verts, _ = model(shape.expand(T, -1), torch.tensor(P0, dtype=torch.float32),
                         expr.expand(T, -1), apply_correctives=False)
    Xcv = verts.numpy() * 0.01 * F_CV + cam_t[:, None, :]

    # sanity: our projection reproduces SAM-3D-Body's 2D keypoints
    k3 = frames[0]["pred_keypoints_3d"] + frames[0]["pred_cam_t"]
    k2 = focal * k3[:, :2] / k3[:, 2:] + np.array([W / 2, H / 2])
    print(f"projection check vs pred_keypoints_2d: median {np.median(np.linalg.norm(k2 - frames[0]['pred_keypoints_2d'], axis=1)):.1f} px")

    # ---- 1. visibility ----
    dom = lod["skin_indices"][np.arange(len(lod["skin_weights"])), lod["skin_weights"].argmax(1)]
    subtree = [[j] for j in range(nj)]
    for j in range(nj - 1, -1, -1):          # parents come before children in MHR's order
        if parents[j] >= 0:
            subtree[parents[j]] += subtree[j]
    vis_v = np.stack([vertex_visibility(Xcv[t], focal, W, H, masks[t]) for t in range(T)])   # (T, V)
    vis_j = np.ones((T, nj))
    for j in range(nj):
        sel = np.isin(dom, subtree[j])
        if sel.sum() >= 20:
            v = vis_v[:, sel].mean(1)
            # a limb in full view still hides its own back half: scale by its best frames
            vis_j[:, j] = np.clip(v / max(np.percentile(v, 90), 0.35), 0, 1)
    pt = rig["parameter_transform"][:, :204]
    vis_p = np.ones((T, 204))
    for p in np.where(pose_mask)[0]:
        js = np.unique(np.nonzero(pt[:, p])[0] // 7)
        if len(js):
            vis_p[:, p] = vis_j[:, js].mean(1)
    for nm in ("l_uparm", "l_lowarm", "l_wrist", "r_uparm", "r_lowarm", "r_wrist"):
        v = vis_j[:, names.index(nm)]
        print(f"visibility {nm:9s} min {v.min():.2f} mean {v.mean():.2f}  frames < 0.3: {np.where(v < 0.3)[0].tolist()}")

    # ---- joint limits (only real ranges: min == max entries are the solver's soft pulls toward 0
    # on the *_flexible parameters, not anatomy) ----
    li = rig["limit_parameter_index"]
    lo, hi = rig["limit_min"], rig["limit_max"]
    ok = (li < 204) & (hi - lo > 0.05) & ~np.isin(li, rigid)
    ok &= pose_mask[np.minimum(li, 203)]
    li, lo, hi = li[ok], lo[ok], hi[ok]
    pnames = [str(n) for n in rig["parameter_names"][:204]]

    def clamp(X):
        n = ((X[:, li] < lo - 1e-4) | (X[:, li] > hi + 1e-4)).sum(0)
        if not args.no_limits:
            X[:, li] = np.clip(X[:, li], lo, hi)
        return n

    P = P0.copy()
    n_raw = clamp(P)
    worst = np.argsort(-n_raw)[:5]
    print(f"joint limits: {n_raw.sum()} raw parameter-frames outside {len(li)} ranges; most: "
          + ", ".join(f"{pnames[li[k]]} {n_raw[k]}" for k in worst if n_raw[k]))

    # ---- body proportions estimated per frame: hold at the clip's median ----
    body = np.where(pose_mask)[0]
    body = body[~np.isin(body, rigid)]
    prop = np.array([p for p in body if "length" in pnames[p] or "width" in pnames[p]], int)
    P[:, prop] = np.median(P[:, prop], 0)
    print("held at median:", ", ".join(f"{pnames[p]} (range {np.ptp(P0[:, p]):.2f})" for p in prop))
    body = body[~np.isin(body, prop)]

    # ---- 2. smoothing ----
    sig = np.radians(args.sigma_deg)
    rate = (30.0 / args.fps) ** 2           # per-frame^2 quantities at this frame rate
    acc = np.radians(args.accel_deg) * rate
    sigma = sig * np.minimum(1.0 / np.maximum(vis_p[:, body], 1e-3), args.max_ratio)
    P[:, body] = robust_smooth(P[:, body], sigma, np.full(len(body), acc))

    rx = rigid[3:6]
    q = euler_to_quat(P0[:, rx])
    for t in range(1, T):                     # one hemisphere
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    qs = robust_smooth(q, np.full((T, 4), sig / 2), np.full(4, acc / 2))
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    prev = P0[0, rx]
    for t in range(T):
        prev = quat_to_euler_near(qs[t], prev)
        P[t, rx] = prev
    rt = np.abs(np.einsum("ti,ti->t", euler_to_quat(P[:, rx]), qs))
    assert rt.min() > 1 - 1e-6, f"global rotation round trip failed ({rt.min()})"

    cam_s = robust_smooth(cam_t, np.tile([0.005, 0.005, 0.03], (T, 1)), np.array([0.01, 0.01, 0.02]) * rate)

    # ---- 3. joint limits ----
    print(f"joint limits after smoothing: {clamp(P).sum()} parameter-frames outside"
          + (", clamped" if not args.no_limits else " (not clamped)"))

    # ---- report: local rotation speed, deg/s ----
    with torch.no_grad():
        _, sk0 = model(shape.expand(T, -1), torch.tensor(P0, dtype=torch.float32), expr.expand(T, -1), apply_correctives=False)
        verts_s, sk1 = model(shape.expand(T, -1), torch.tensor(P, dtype=torch.float32), expr.expand(T, -1), apply_correctives=False)

    def local_speed(sk, j):
        def qm(a):
            x, y, z, w = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
            return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                             np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                             np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
        s = sk.numpy().astype(np.float64)
        q_ = s[:, :, 3:7] / np.linalg.norm(s[:, :, 3:7], axis=-1, keepdims=True)
        L = np.swapaxes(qm(q_[:, parents[j]]), -1, -2) @ qm(q_[:, j])
        c = (np.trace(np.swapaxes(L[:-1], -1, -2) @ L[1:], axis1=-2, axis2=-1) - 1) / 2
        return np.degrees(np.arccos(np.clip(c, -1, 1))) * args.fps

    print("peak local rotation speed, deg/s (raw -> smoothed):")
    for nm in ("l_uparm", "l_lowarm", "l_wrist", "r_uparm", "r_lowarm", "r_wrist", "c_spine3", "l_lowleg", "r_lowleg"):
        a, b = local_speed(sk0, names.index(nm)), local_speed(sk1, names.index(nm))
        print(f"  {nm:9s} max {a.max():6.0f} -> {b.max():6.0f}   median {np.median(a):5.0f} -> {np.median(b):5.0f}")

    # ---- write ----
    os.makedirs(args.out_dir, exist_ok=True)
    jc = sk1.numpy()[:, :, :3] * 0.01 * F_CV
    for t, f in enumerate(files):
        d = dict(frames[t])
        d["mhr_model_params"] = P[t].astype(np.float32)
        d["pred_cam_t"] = cam_s[t].astype(np.float32)
        d["pred_joint_coords"] = jc[t].astype(np.float32)
        d["visibility"] = vis_j[t].astype(np.float32)
        np.savez(os.path.join(args.out_dir, os.path.basename(f)), **d)
    print(f"wrote {T} frames to {args.out_dir}")


if __name__ == "__main__":
    main()
