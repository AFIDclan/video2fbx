#!/usr/bin/env python3
"""video2fbx: a video of a person -> a smoothed, ground-aligned FBX animation + camera metadata.

    python video2fbx.py <video> <out_dir> [options]

Writes to <out_dir>:
    <name>.fbx           armature (127 MHR joints) + skinned body + the recording camera, animated
    <name>.json          camera (intrinsics, height, tilt, matrices), ground, timing, per-person notes
    <name>_preview.mp4   the footage beside the reconstructed body, for a quick check
    <name>.blend         the Blender scene (--blend)
    _work/               intermediates (frames, masks, raw + smoothed estimates, logs); --resume reuses them
With more than one person (--max-people), one FBX per person: <name>_p<id>.fbx.

Stages, each in its own environment (install.py sets them up):
    1. video      ffmpeg: slow-mo to real time (--speed), resample to --fps, trim, downscale
    2. body4d     sam-body4d (third_party/.venv): SAM-3 masks + SAM-3D-Body MHR estimates per frame
    3. smooth     .venv: visibility-weighted RTS smoothing over the whole clip + joint limits
    4. prepare    .venv: motion file, ground-plane fit, camera height / tilt
    5. fbx        Blender: armature + mesh + camera -> FBX

Only the standard library is used here, so any Python 3.9+ can run it.
"""
import argparse
import datetime
import glob
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
SB4D = os.path.join(REPO, "third_party", "sam-body4d")
BIN = "Scripts" if os.name == "nt" else "bin"
EXE = ".exe" if os.name == "nt" else ""
SB4D_PY = os.path.join(SB4D, ".venv", BIN, "python" + EXE)
EXPORT_PY = os.path.join(REPO, ".venv", BIN, "python" + EXE)
PIPE = os.path.join(REPO, "pipeline")


# ---------------------------------------------------------------- helpers
def log(msg):
    print(f"[video2fbx {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, log_path, cwd=None):
    """Run cmd, echoing its output and saving it to log_path; raise on failure."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(" ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n\n")
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in p.stdout:
                lf.write(line)
                if not line.lstrip().startswith(("Warning", "warnings.warn")):
                    sys.stdout.write("    " + line)
            rc = p.wait()
        finally:
            if p.poll() is None:   # we're going down (Ctrl+C, error): don't leave a model holding the GPU
                p.kill()
    if rc != 0:
        raise SystemExit(f"stage failed (exit {rc}); log: {log_path}")


def find_blender(given):
    cands = [given, os.environ.get("BLENDER"), shutil.which("blender")]
    if os.name == "nt":
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        found = glob.glob(os.path.join(pf, "Blender Foundation", "Blender *", "blender.exe"))
        found.sort(key=lambda p: [int(x) if x.isdigit() else 0 for x in os.path.basename(os.path.dirname(p))[8:].split(".")])
        cands += found[::-1]
    elif sys.platform == "darwin":
        cands.append("/Applications/Blender.app/Contents/MacOS/Blender")
    for c in cands:
        if c and os.path.isfile(c):
            return c
    raise SystemExit("Blender not found: install Blender 4.2+ or pass --blender / set BLENDER")


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_packets,duration:"
                          "stream_side_data=rotation:format=duration:format_tags=make,model,creation_time,"
                          "com.apple.quicktime.make,com.apple.quicktime.model,com.android.capture.fps",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s, fmt = d["streams"][0], d.get("format", {})
    num, den = (s.get("avg_frame_rate") or s["r_frame_rate"]).split("/")
    tags = {k.split(".")[-1]: v for k, v in fmt.get("tags", {}).items()}
    rot = next((int(sd.get("rotation", 0)) for sd in s.get("side_data_list", []) if "rotation" in sd), 0)
    w, h = int(s["width"]), int(s["height"])
    if abs(rot) in (90, 270):
        w, h = h, w
    return dict(width=w, height=h, fps=round(float(num) / float(den), 4) if float(den) else None,
                frames=int(s.get("nb_read_packets", 0)) or None,
                duration_s=round(float(s.get("duration") or fmt.get("duration") or 0), 4),
                make=tags.get("make"), model=tags.get("model"), creation_time=tags.get("creation_time"),
                capture_fps=float(tags["fps"]) if "fps" in tags else None)   # Android slow-mo, when present


def git_rev(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_env(blender):
    missing = [p for p in (SB4D_PY, EXPORT_PY) if not os.path.isfile(p)]
    missing += [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if missing:
        raise SystemExit("not set up: missing " + ", ".join(missing) + "\nrun: python install.py")
    return find_blender(blender)


# ---------------------------------------------------------------- stages
def stage_video(args, src, work):
    out = os.path.join(work, "video.mp4")
    if args.resume and os.path.isfile(out):
        log("1/5 video: reusing " + out)
        return out
    vf = [f"setpts=PTS/{args.speed}" if args.speed != 1 else None, f"fps={args.fps}"]
    long_side = max(src["width"], src["height"])
    if args.max_size and long_side > args.max_size:
        k = args.max_size / long_side
        vf.append(f"scale={round(src['width'] * k / 2) * 2}:{round(src['height'] * k / 2) * 2}:flags=lanczos")
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if args.start:
        cmd += ["-ss", str(args.start)]
    if args.end:
        cmd += ["-to", str(args.end)]
    cmd += ["-i", args.video, "-vf", ",".join(v for v in vf if v), "-an", "-c:v", "libx264", "-crf", "14",
            "-pix_fmt", "yuv420p", out]
    log(f"1/5 video: {os.path.basename(args.video)} ({src['width']}x{src['height']} @ {src['fps']} fps"
        + (f", played {args.speed}x slower than real time" if args.speed != 1 else "") + f") -> {args.fps} fps")
    run(cmd, os.path.join(work, "logs", "1_video.log"))
    return out


def stage_body4d(args, video, work):
    """Masks, then body estimates, each in a fresh process (an 8 GB card can't fit SAM-3D-Body in
    the memory the tracking stage leaves behind)."""
    out = os.path.join(work, "body4d")
    run_json = os.path.join(out, "run.json")
    if args.resume and os.path.isfile(run_json):
        cam = json.load(open(run_json)).get("camera", {})
        want = dict(focal_source="given" if args.focal_mm else args.fov_model, focal_mm_given=args.focal_mm,
                    per_batch_fov=bool(args.per_batch_fov))
        have = dict(focal_source=cam.get("focal_source", "moge2"), focal_mm_given=cam.get("focal_mm_given"),
                    per_batch_fov=cam.get("per_batch_fov", False))
        if have == want:
            log("2/5 body4d: reusing " + out)
            return out
        log(f"2/5 body4d: focal length settings changed ({have} -> {want}); redoing the body estimates")
        shutil.rmtree(os.path.join(work, "smoothed"), ignore_errors=True)
    base = [SB4D_PY, os.path.join(PIPE, "run_body4d.py"), "--input_video", video, "--output_dir", out,
            "--vram", args.vram, "--fps", str(args.fps)]
    if args.resume and os.path.isfile(os.path.join(out, "tracking.json")):
        log("2/5 body4d: reusing the masks")
    else:
        log(f"2/5 body4d: tracking (SAM-3, vram {args.vram})")
        run(base + ["--stage", "track", "--max_people", str(args.max_people)],
            os.path.join(work, "logs", "2a_track.log"), cwd=SB4D)
    log("2/5 body4d: body estimates (SAM-3D-Body)")
    cmd = base + ["--stage", "reconstruct"]
    if args.batch_size:
        cmd += ["--batch_size", str(args.batch_size)]
    if args.per_batch_fov:
        cmd.append("--per_batch_fov")
    if args.focal_mm:
        cmd += ["--focal_mm", str(args.focal_mm)]
    else:
        cmd += ["--fov_model", args.fov_model]
    run(cmd, os.path.join(work, "logs", "2b_reconstruct.log"), cwd=SB4D)
    return out


def stage_person(args, body4d, work, pid, w, h, world_from=None):
    raw = os.path.join(body4d, "params_4d_individual", str(pid))
    smoothed = os.path.join(work, "smoothed", str(pid))
    if args.no_smooth:
        smoothed = raw
    elif args.resume and glob.glob(os.path.join(smoothed, "*.npz")):
        log(f"3/5 smooth: reusing person {pid}'s smoothed estimates (delete {smoothed} to redo with new settings)")
    else:
        log(f"3/5 smooth: person {pid}")
        cmd = [EXPORT_PY, os.path.join(PIPE, "smooth_motion.py"), raw, os.path.join(body4d, "masks"), smoothed,
               "--person_id", str(pid), "--fps", str(args.fps), "--sigma_deg", str(args.sigma_deg),
               "--accel_deg", str(args.accel_deg)]
        if args.no_limits:
            cmd.append("--no_limits")
        run(cmd, os.path.join(work, "logs", f"3_smooth_p{pid}.log"))
    motion = os.path.join(work, f"motion_p{pid}.npz")
    info = os.path.join(work, f"motion_p{pid}.json")
    log(f"4/5 prepare: person {pid}")
    cmd = [EXPORT_PY, os.path.join(PIPE, "prepare_motion.py"), smoothed, motion, "--info", info,
           "--fps", str(args.fps), "--width", str(w), "--height", str(h), "--origin", args.origin]
    if world_from:
        cmd += ["--world_from", world_from]
    run(cmd, os.path.join(work, "logs", f"4_prepare_p{pid}.log"))
    return motion, info


def stage_fbx(args, blender, motion, fbx, pid, work):
    log(f"5/5 fbx: person {pid} -> {fbx}")
    cmd = [blender, "-b", "--factory-startup", "-P", os.path.join(PIPE, "blender_mhr_fbx.py"), "--",
           motion, fbx, "--world", "camera" if args.world == "camera" else "ground"]
    if args.no_mesh:
        cmd.append("--no-mesh")
    if args.blend:
        cmd += ["--blend", os.path.splitext(fbx)[0] + ".blend"]
    run(cmd, os.path.join(work, "logs", f"5_fbx_p{pid}.log"))


# ---------------------------------------------------------------- metadata
def focal_source(cam):
    if cam.get("focal_source") == "given":
        return f"given: {cam['focal_mm_given']} mm on a 36 mm-wide sensor"
    name = {"moge1": "MoGe-1", "moge2": "MoGe-2"}.get(cam.get("focal_source"), "MoGe-2")  # older runs: MoGe-2
    return (f"{name} estimate on frame {cam['fov_frame']}"
            + (" (re-estimated per batch)" if cam["per_batch_fov"] else ""))


def metadata(args, src, vid, body4d, people, blender):
    run_info = json.load(open(os.path.join(body4d, "run.json")))
    p0 = people[0]["info"]
    f, w, h = p0["focal_px"], p0["width"], p0["height"]
    cam = p0["camera"]
    smoothing = None if args.no_smooth else dict(
        method="visibility-weighted constant-velocity RTS smoother over the whole clip; global rotation as "
               "quaternions; limb proportions held at the clip median; joint limits clamped",
        sigma_deg=args.sigma_deg, accel_deg_per_frame2_at_30fps=args.accel_deg, joint_limits=not args.no_limits)
    return {
        "generator": dict(tool="video2fbx", repo_commit=git_rev(REPO), sam_body4d_commit=git_rev(SB4D),
                          blender=os.path.basename(os.path.dirname(blender)),
                          created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                          command=[os.path.basename(sys.argv[0])] + sys.argv[1:]),
        "source": dict(file=os.path.basename(args.video), **{k: v for k, v in src.items() if v is not None}),
        "timing": dict(
            fps=args.fps, frames=vid["frames"], duration_s=vid["duration_s"], speed=args.speed,
            trim_start_s=args.start or 0.0, trim_end_s=args.end,
            source_time_of_frame=f"{args.start or 0} + frame * {args.speed} / {args.fps} s (in the source file)",
            real_time_of_frame=f"frame / {args.fps} s",
            fbx_time_of_frame=f"frame / {args.fps} s (Blender's FBX importer shows it at frame + 1)"),
        "camera": dict(
            model="pinhole, square pixels, principal point at the image centre, no lens distortion; "
                  "assumed static (one pose for the whole clip)",
            width=w, height=h, fx=f, fy=f, cx=w / 2, cy=h / 2,
            K=[[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
            focal_length_mm_36mm_sensor=round(f * 36 / w, 3), hfov_deg=cam["hfov_deg"], vfov_deg=cam["vfov_deg"],
            focal_source=focal_source(run_info["camera"]),
            position_m=cam["position_m"], height_above_ground_m=cam["height_above_ground_m"],
            pitch_deg=cam["pitch_deg"], roll_deg=cam["roll_deg"],
            world_from_camera_blender=cam["world_from_camera_blender"],
            world_from_camera_opencv=cam["world_from_camera_opencv"],
            fbx_object="RecordingCamera",
            notes="pitch: + = looking up; roll: + = the camera's right side raised. world_from_camera_opencv maps "
                  "OpenCV camera coordinates (x right, y down, z forward) to world; _blender is the camera "
                  "object's matrix (it looks down its -Z)."),
        "ground": dict(p0["ground"], up_in_camera_opencv=p0["up_in_camera_opencv"]),
        "world": dict(
            units="metres", up="+Z", forward="+Y = the camera's view direction along the ground",
            ground="z = 0",
            origin="on the ground under the subject's root on its first frame" if args.origin == "subject"
                   else "on the ground under the camera",
            fbx_axes="converted on export to -Z forward, Y up (Unity / Godot / Unreal importers)") if args.world != "camera"
        else dict(units="metres", frame="raw camera frame: camera at the origin looking +Y, Z up"),
        "skeleton": dict(type="MHR (Momentum Human Rig)", joints=127,
                         notes="bones' rest frames are MHR's joint frames (not aligned to the bone); the rest "
                               "pose has this subject's proportions. Retarget by joint name. Face expression "
                               "and fingers come from SAM-3D-Body (fingers estimated, expression zeroed)."),
        "people": [dict(id=p["id"], fbx=os.path.basename(p["fbx"]),
                        **{k: p["info"][k] for k in ("frames", "first_frame", "last_frame", "missing_frames",
                                                     "subject_height_m", "root_path_m", "visibility", "checks")})
                   for p in people],
        "processing": dict(body4d=run_info, smoothing=smoothing),
    }


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("video", help="input video (anything ffmpeg reads)")
    ap.add_argument("out_dir", help="output directory")
    ap.add_argument("--name", help="output file name stem (default: the video's)")
    g = ap.add_argument_group("timing")
    g.add_argument("--speed", type=float, default=1.0,
                   help="how many times slower than real time the file plays: 4 for a 1/4x slow-mo clip, "
                        "8 for 1/8x. Phones rarely record this in the file, so give it.")
    g.add_argument("--fps", type=float, default=30.0, help="animation frame rate (real time)")
    g.add_argument("--start", type=float, help="trim: start, seconds into the source file")
    g.add_argument("--end", type=float, help="trim: end, seconds into the source file")
    g.add_argument("--max-size", type=int, default=1920, help="downscale so the long side is at most this (0: never)")
    g = ap.add_argument_group("capture")
    g.add_argument("--vram", choices=["auto", "low", "high"], default="auto",
                   help="low: fits 8 GB (sequential models, CPU offload, batch 32); high: 16 GB+ (all on GPU, "
                        "batch 64); auto: by the GPU's memory")
    g.add_argument("--batch-size", type=int, help="SAM-3D-Body batch size (overrides the --vram preset)")
    g.add_argument("--max-people", type=int, default=1, help="track up to N people, largest first")
    g.add_argument("--per-batch-fov", action="store_true",
                   help="re-estimate the focal length per batch (zooming camera); default: once")
    g.add_argument("--focal-mm", type=float,
                   help="the camera's focal length, in mm on a 36 mm-wide (full-frame) sensor; skips estimation")
    g.add_argument("--fov-model", choices=["moge1", "moge2"], default="moge1",
                   help="focal length estimator: moge1 (MIT weights) or moge2 (non-commercial weights, "
                        "download it yourself)")
    g = ap.add_argument_group("smoothing")
    g.add_argument("--sigma-deg", type=float, default=2.0, help="trust in a fully visible joint (lower = follow it)")
    g.add_argument("--accel-deg", type=float, default=10.0, help="allowed joint acceleration per 30 fps frame^2 "
                                                                   "(higher = less smoothing)")
    g.add_argument("--no-smooth", action="store_true", help="export the raw per-frame estimates")
    g.add_argument("--no-limits", action="store_true", help="don't clamp to MHR's joint limits")
    g = ap.add_argument_group("export")
    g.add_argument("--world", choices=["ground", "camera"], default="ground",
                   help="ground: Z up, feet on z = 0; camera: raw camera frame")
    g.add_argument("--origin", choices=["subject", "camera"], default="subject",
                   help="world origin under the subject's first position, or under the camera")
    g.add_argument("--no-mesh", action="store_true", help="armature + camera only")
    g.add_argument("--blend", action="store_true", help="also save the Blender scene")
    g.add_argument("--blender", help="path to blender (default: BLENDER, PATH, the usual install folders)")
    g = ap.add_argument_group("run")
    g.add_argument("--work-dir", help="intermediates (default: <out_dir>/_work)")
    g.add_argument("--resume", action="store_true", help="reuse finished stages in the work dir")
    g.add_argument("--clean", action="store_true", help="delete the work dir when done")
    args = ap.parse_args()
    if args.focal_mm is not None and args.focal_mm <= 0:
        ap.error("--focal-mm must be positive")
    if args.focal_mm and args.per_batch_fov:
        ap.error("--focal-mm and --per-batch-fov don't go together")
    for stream in (sys.stdout, sys.stderr):   # progress bars use block characters a cp1252 console can't show
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    t0 = time.time()
    args.video = os.path.abspath(args.video)
    if not os.path.isfile(args.video):
        raise SystemExit(f"no such video: {args.video}")
    blender = check_env(args.blender)
    name = args.name or os.path.splitext(os.path.basename(args.video))[0]
    out_dir = os.path.abspath(args.out_dir)
    work = os.path.abspath(args.work_dir or os.path.join(out_dir, "_work"))
    os.makedirs(work, exist_ok=True)

    src = probe(args.video)
    if src.get("capture_fps") and args.speed == 1 and src["fps"] and src["capture_fps"] > src["fps"] * 1.5:
        log(f"note: the file says it was captured at {src['capture_fps']:g} fps and plays at {src['fps']:g}; "
            f"if it is slow-mo pass --speed {src['capture_fps'] / src['fps']:g}")
    video = stage_video(args, src, work)
    vid = probe(video)
    body4d = stage_body4d(args, video, work)

    ids = sorted(int(os.path.basename(d)) for d in glob.glob(os.path.join(body4d, "params_4d_individual", "*")))
    if not ids:
        raise SystemExit("no person was reconstructed; see " + os.path.join(work, "logs", "2b_reconstruct.log"))
    # the longest track sets the scene (ground, camera); everyone else shares its world
    ids.sort(key=lambda i: -len(glob.glob(os.path.join(body4d, "params_4d_individual", str(i), "*.npz"))))
    people, world_from = [], None
    for pid in ids:
        motion, info = stage_person(args, body4d, work, pid, vid["width"], vid["height"], world_from)
        world_from = world_from or info
        fbx = os.path.join(out_dir, f"{name}.fbx" if len(ids) == 1 else f"{name}_p{pid}.fbx")
        stage_fbx(args, blender, motion, fbx, pid, work)
        people.append(dict(id=pid, fbx=fbx, info=json.load(open(info))))

    meta = metadata(args, src, vid, body4d, people, blender)
    meta_path = os.path.join(out_dir, f"{name}.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    preview = os.path.join(body4d, "side_by_side.mp4")
    if os.path.isfile(preview):
        shutil.copyfile(preview, os.path.join(out_dir, f"{name}_preview.mp4"))
    if args.clean:
        shutil.rmtree(work, ignore_errors=True)

    cam = meta["camera"]
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    for p in people:
        log(f"  {p['fbx']}  ({p['info']['frames']} frames @ {args.fps:g} fps, subject {p['info']['subject_height_m']} m)")
    log(f"  {meta_path}  (camera f={cam['fx']:.0f} px / {cam['focal_length_mm_36mm_sensor']} mm FF, "
        f"{cam['height_above_ground_m']} m up, pitch {cam['pitch_deg']:+.1f}, roll {cam['roll_deg']:+.1f} deg)")


if __name__ == "__main__":
    main()
