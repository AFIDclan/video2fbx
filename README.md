# video2fbx

Turn a video of a person into a smoothed FBX animation, with the recording camera and
metadata about it. It runs on one consumer GPU; an 8 GB GTX 1070 is enough.

```
python video2fbx.py my_clip.mp4 out/
```

```
out/
  my_clip.fbx           armature (127 joints) + skinned body + the camera, animated; Z up, feet on the ground
  my_clip.json          camera intrinsics, height, tilt and matrices; ground fit; timing; per-limb visibility
  my_clip_preview.mp4   the footage beside the reconstructed body
  _work/                intermediates (frames, masks, raw + smoothed estimates, logs)
```

## How it works

| stage | what | runs in |
|---|---|---|
| 1. video | ffmpeg retimes slow-mo to real time (`--speed`), resamples to `--fps`, trims and downscales | ffmpeg |
| 2. body4d | [sam-body4d](https://github.com/gaomingqi/sam-body4d): ViTDet finds the person; SAM-3 tracks a mask through the clip; MoGe-1 estimates the focal length (or give it with `--focal-mm`); SAM-3D-Body fits the MHR body model to every frame | `third_party/sam-body4d/.venv` |
| 3. smooth | Smooths the whole clip, trusting each joint by how much of it the camera can see (see below) | `.venv` |
| 4. prepare | Builds the motion file; fits the ground plane to the feet's contacts → camera height, pitch and roll; sets up a Z-up world | `.venv` |
| 5. fbx | Blender builds the armature, skinned mesh and camera, then exports the FBX | Blender |

The code lives in [`pipeline/`](pipeline/). Each stage is a script you can also run by hand; usage is in its header.

### Smoothing

Per-frame estimates jitter, and a limb the body hides from the camera (the throwing arm behind
the back, say) flails. [`pipeline/smooth_motion.py`](pipeline/smooth_motion.py) handles both:

1. **Visibility.** Each frame's mesh is z-buffered into the camera and checked against SAM-3's
   mask. A joint's visibility is the fraction of its vertices that are seen.
2. **Smoothing.**
   - Each pose parameter runs through a constant-velocity Kalman filter forwards and an RTS
     pass backwards, so the result has no lag.
   - Measurement noise is `sigma / visibility`. A joint in view follows its estimate, so fast
     real motion survives; a hidden joint leans on the frames around it.
   - One reweighting pass drops outliers.
   - Global rotation is smoothed as a quaternion.
3. **Limits.**
   - Limb lengths are held at the clip median.
   - Joints are clamped to MHR's real joint limits. The `*_flexible` entries are solver pulls,
     not limits, so they are left alone.

Knobs:
- `--sigma-deg` (default 2): how much to trust a joint the camera sees fully.
- `--accel-deg` (default 10): how much acceleration to allow; higher means less smoothing.
- `--no-smooth`: export the raw per-frame estimates.
- `--no-limits`: don't clamp to joint limits.

## Usage

```
python video2fbx.py <video> <out_dir> [options]
```

| option | default | |
|---|---|---|
| `--speed N` | 1 | How many times slower than real time the file plays, e.g. 4 for a 1/4× slow-mo. Phones usually don't record this in the file, so you have to give it. |
| `--fps` | 30 | Animation frame rate, in real time. |
| `--start / --end` | | Trim, in seconds of the source file. |
| `--vram low\|high\|auto` | auto | **low** fits 8 GB: models load one at a time, SAM-3 keeps frames and state in system RAM, SAM-3D-Body batch 32. **high** suits 16 GB+: everything stays on the GPU, batch 64. **auto** picks low under 16 GB. |
| `--batch-size` | from `--vram` | SAM-3D-Body batch size. |
| `--max-people N` | 1 | Track up to N people, largest first; you get one FBX each, all in the same world. |
| `--per-batch-fov` | off | Re-estimate the focal length per batch, for a zooming camera. |
| `--focal-mm F` | | The camera's focal length, if you know it, in mm on a 36 mm-wide (full-frame) sensor; skips estimation. It's the same unit as `focal_length_mm_36mm_sensor` in the output JSON. A phone's "26 mm equivalent" is usually measured on the diagonal of its 4:3 photo frame, so it doesn't carry over directly to 16:9 video. |
| `--fov-model` | moge1 | Focal length estimator. `moge2` is upstream's choice, but its weights are non-commercial and `install.py` doesn't download them. |
| `--world ground\|camera` | ground | **ground**: Z up, feet on z = 0. **camera**: the raw camera frame (camera at the origin looking +Y). |
| `--origin subject\|camera` | subject | Put the world origin under the subject's first position, or under the camera. |
| `--no-mesh`, `--blend` | | Export the armature and camera only; or also save the `.blend`. |
| `--resume` | | Reuse finished stages in `_work/`. Reruns after changing smoothing take seconds. |
| `--clean` | | Delete `_work/` when done. |

Example: a phone's 1/4× slow-mo clip, trimmed to the throw:

```
python video2fbx.py PXL_20260625_191552795.mp4 out/ --name throw --speed 4 --start 2 --end 11
```

Precision is set by the GPU's architecture, separately from `--vram`.
- **Before Ampere (GTX 10/16, RTX 20):** bf16 is emulated there, which is slow and spills out of
  VRAM, so SAM-3 runs in fp32 and SAM-3D-Body's backbone in fp16.
- **Ampere and newer:** the release bf16 settings are used.
- **To override:** set the `SAM3_AUTOCAST_DTYPE` (`bf16|fp16|off`) and `SAM3DB_BACKBONE_DTYPE`
  (`bf16|fp16|fp32`) environment variables.

Speed on a GTX 1070 in low mode: about 8 s per frame end to end. The 3.2 s test clip (95 frames at 30 fps) took 13 minutes. After that, `--resume` reruns of the smoothing or export take seconds.

## Output conventions

- **FBX.** The armature is `MHR_rig` and the mesh `MHR_body`. The camera is `RecordingCamera`,
  static, using the focal length on a 36 mm sensor. Axes are converted to -Z forward / Y up, the
  convention Unity, Godot and Unreal import as-is.
  - **Frames:** clip frame k is at time k / fps. Blender's FBX importer shows it at frame k + 1.
  - **Skeleton:** MHR (Momentum Human Rig), 127 joints. Bone rest frames are MHR's joint frames, so
    retarget by joint name, not by bone direction.
  - **Pose data:** fingers are estimated. Face expression comes out zeroed (SAM-3D-Body doesn't
    predict it).
- **World** (with `--world ground`): metres and Z up. The ground is a plane fitted to the soles in
  contact, at z = 0. +Y is the camera's view direction along the ground.
- **`<name>.json`**:
  - `camera`:
    - intrinsics: `fx fy cx cy`, `K`, field of view, 35 mm-equivalent focal;
    - position and height above the ground, pitch and roll;
    - `world_from_camera_opencv` / `_blender` 4×4 matrices.
  - `ground`: fit method, RMS and the up vector in camera coordinates.
  - `timing`: source time ↔ frame mapping.
  - `people[]`: frames, missing frames, subject height, root path, per-limb visibility (with
    the frame ranges where a limb is mostly hidden: the smoothed motion there is a guess), and
    self-checks.
  - `processing`: GPU, VRAM mode, precision, smoothing.

**Limitations:**
- The camera is assumed static: one pose and one focal length for the whole clip. A handheld
  camera that turns makes the body's world path turn too.
- The pitch and roll are only as good as the ground fit. See `ground.rms_m`; a few cm is typical.

## Install

You need:
- an NVIDIA GPU with 8 GB or more;
- the CUDA 12.6 toolkit;
- on Windows, Visual Studio 2022 with the C++ build tools (to build detectron2);
- `git`, [`uv`](https://docs.astral.sh/uv/), `ffmpeg` and Blender 4.2+ (tested with 5.2).

1. Request access to the gated models
   [facebook/sam3](https://huggingface.co/facebook/sam3) and
   [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3).
2. Log in once:
   ```
   third_party/sam-body4d/.venv/Scripts/python -m huggingface_hub.cli.hf auth login
   ```
   This needs the capture env to exist, so run `install.py` first and repeat it after logging in.
3. Run the installer:
   ```
   python install.py           # idempotent; resumes where it stopped
   python install.py --check   # report only
   ```

It sets up:
- `third_party/sam-body4d`: upstream at a pinned commit, plus
  [`patches/sam-body4d-lowvram.patch`](patches/sam-body4d-lowvram.patch). The patch adds:
  - precision switches;
  - a CPU fallback for SAM-3's Triton EDT kernel (needed on Windows and pre-Volta GPUs);
  - an off switch for the in-batch smoothing;
  - Windows fixes.
- The two Python 3.12 venvs.
- About 7 GB of checkpoints.
- The MHR rig assets, in `assets/mhr`.

torch 2.8 + cu126 is pinned because it is the newest build that still supports Pascal (sm_61).

## Licences

These are what was checked when the pipeline was assembled; check them again before shipping.

- **Components used:**
  - sam-body4d: MIT.
  - SAM 3 and SAM 3D Body: SAM License, which allows commercial use.
  - MHR: Apache 2.0.
  - detectron2: Apache 2.0. The ViTDet-H weights come from the detectron2 model zoo, whose
    downloads are CC BY-SA 3.0: commercial use is allowed, with attribution, and share-alike
    if you redistribute the weights.
  - DINOv3 (SAM-3D-Body's backbone): DINOv3 License, which allows commercial use.
  - MoGe: MIT code. The `Ruicheng/moge-vitl` (MoGe-1) weights used by default are MIT.
- **Left out, for licence reasons:**
  - sam-body4d's occlusion completion, because Depth-Anything-V2-Large is CC-BY-NC.
  - MoGe-2, upstream's focal length estimator: every MoGe-2 checkpoint is CC BY-NC-SA 4.0.
    `--fov-model moge2` still runs it for non-commercial work if you download it yourself.
  - GVHMR, which is non-commercial.

`scratch/` (gitignored) holds the experiments that led here: the hero retarget and compositing,
clean plates, and the disc-throw measurements.
