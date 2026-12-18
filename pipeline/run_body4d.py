"""Stage 1: video -> per-frame person masks and MHR body estimates, with sam-body4d.

Runs in sam-body4d's venv (third_party/sam-body4d/.venv). video2fbx.py calls it; by hand:

    third_party/sam-body4d/.venv/Scripts/python pipeline/run_body4d.py \
        --input_video clip.mp4 --output_dir work/body4d [--vram auto|low|high] [--stage track|reconstruct|all]

video2fbx.py runs --stage track, then --stage reconstruct in a fresh process: on an 8 GB card
SAM-3D-Body at batch 32 doesn't fit in the memory the tracking stage leaves fragmented.

Writes to --output_dir: images/ (frames), masks/ (palette PNG, index = person id),
params_4d_individual/<id>/<frame>.npz (raw MHR params, joints, camera, per frame),
side_by_side.mp4 (footage | mesh preview), run.json (what was used).

The upstream OfflineApp loads the ViTDet-H detector, SAM-3, SAM-3D-Body and MoGe-2 onto the
GPU together (~11 GB of weights). The stages only pass data to each other through files, so
this runs them one at a time:

  1. ViTDet-H      -> person boxes on the first frame where a person is found
  2. SAM-3 tracker -> per-frame masks
  3. SAM-3D-Body + MoGe -> per-frame MHR estimates (camera intrinsics from MoGe, or --focal_mm)

MoGe-1 (MIT weights) estimates the focal length by default instead of upstream's MoGe-2, whose
weights are CC BY-NC-SA 4.0 (non-commercial); --fov_model moge2 still uses it if downloaded.

--vram picks how hard to squeeze memory:
  low   (8 GB cards)  SAM-3 keeps video frames and tracking state in system RAM; MoGe runs
                      once and is freed; SAM-3D-Body batch 32 (6.3 GB peak on a GTX 1070).
  high  (16 GB+)      everything stays on the GPU; SAM-3D-Body batch 64 (the release setting).
  auto  low if the GPU has under 16 GB.
Precision is separate and follows the GPU's architecture: before Ampere (compute < 8.0) bf16
is emulated, slow and memory-hungry, so SAM-3 runs fp32 and SAM-3D-Body's backbone fp16;
from Ampere on the release bf16 settings are kept. Explicit SAM3_AUTOCAST_DTYPE /
SAM3DB_BACKBONE_DTYPE environment variables win.

SAM-3D-Body's own temporal smoothing (Kalman / EMA) restarts every batch and is turned off
here: pipeline/smooth_motion.py smooths the whole clip afterwards. Occlusion completion
(Diffusion-VAS + Depth-Anything-V2) is not supported: it needs 35+ GB and
Depth-Anything-V2-Large is licensed non-commercial.
"""

import argparse
import functools
import gc
import glob
import json
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SB4D_ROOT = os.path.abspath(os.environ.get("SAM_BODY4D_ROOT", os.path.join(REPO, "third_party", "sam-body4d")))
sys.path.insert(0, os.path.join(SB4D_ROOT, "scripts"))
# offline_app adds the checkout to sys.path, picks the device and imports the models.
os.environ.setdefault("SAM3DB_TEMPORAL_SMOOTH", "off")
import offline_app as oa  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402

VRAM_PRESETS = {
    # offload: SAM-3 video frames + tracking state in system RAM; keep_fov: MoGe stays loaded
    "low": dict(batch_size=32, offload=True, keep_fov=False),
    "high": dict(batch_size=64, offload=False, keep_fov=True),
}
HIGH_VRAM_MIN_GB = 16


def free_gpu():
    """Release cached GPU memory; callers must `del` their own references first."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def log_vram(tag):
    if torch.cuda.is_available():
        print(f"[VRAM] {tag}: allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB, "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
        torch.cuda.reset_peak_memory_stats()


def resolve_vram_mode(mode):
    if mode != "auto":
        return mode
    if not torch.cuda.is_available():
        return "low"
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    return "high" if gb >= HIGH_VRAM_MIN_GB else "low"


def set_precision():
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
        # measured on a GTX 1070: SAM-3 bf16 9.4 GB / ~30 s per frame (spills to system RAM),
        # fp32 4.8 GB / 2.7 s, same masks; SAM-3D-Body fp32 9.1 GB, fp16 7.5 GB, same output
        os.environ.setdefault("SAM3_AUTOCAST_DTYPE", "off")
        os.environ.setdefault("SAM3DB_BACKBONE_DTYPE", "fp16")
    return dict(sam3_autocast=os.environ.get("SAM3_AUTOCAST_DTYPE", "bf16"),
                sam3dbody_backbone=os.environ.get("SAM3DB_BACKBONE_DTYPE", "config (bf16)"))


FOV_MODELS = {  # --fov_model -> (checkpoint folder under --ckpt_root, module, Hugging Face repo, weights' license)
    "moge1": ("moge-vitl", "moge.model.v1", "Ruicheng/moge-vitl", "MIT"),
    "moge2": ("moge-2-vitl-normal", "moge.model.v2", "microsoft/moge-2-vitl-normal", "CC BY-NC-SA 4.0: non-commercial"),
}


class FixedIntrinsics:
    """Stands in for FOVEstimator: returns one precomputed K for every frame."""

    def __init__(self, cam_int):
        self.cam_int = cam_int

    def get_cam_intrinsics(self, img, **kwargs):
        return self.cam_int.clone()


class MoGeFOV:
    """Stands in for upstream's FOVEstimator, which only loads MoGe-2; this loads either version."""

    def __init__(self, name, ckpt_root, device):
        import importlib
        from models.sam_3d_body.tools.build_fov_estimator import run_moge

        folder, module, repo, lic = FOV_MODELS[name]
        path = os.path.join(ckpt_root, folder, "model.pt")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"checkpoint missing: {path} (`hf download {repo} model.pt --local-dir "
                                    f"{os.path.dirname(path)}`; weights licensed {lic})")
        print(f"[FOV] {name}: {repo} ({lic})", flush=True)
        self.model = importlib.import_module(module).MoGeModel.from_pretrained(path).to(device).eval()
        self.run, self.device = run_moge, device

    def get_cam_intrinsics(self, img, **kwargs):
        return self.run(self.model, img, self.device)


def intrinsics_from_mm(focal_mm, width, height):
    """K (1, 3, 3) for a focal length given in mm on a 36 mm-wide (full-frame) sensor."""
    f = focal_mm / 36.0 * width
    return torch.tensor([[[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]]], dtype=torch.float32)


def list_frames(input_video):
    """-> (frame getter, frame count, what SAM-3 is given, fps or None)."""
    if os.path.isfile(input_video):
        def get(idx):
            img = oa.read_frame_at(input_video, idx)
            return None if img is None else np.array(img)
        cap = cv2.VideoCapture(input_video)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        cap.release()
        return get, n, input_video, fps
    image_list = sorted(glob.glob(os.path.join(input_video, "*.jpg")))
    return (lambda idx: np.array(Image.open(image_list[idx]).convert("RGB"))), len(image_list), image_list, None


def write_side_by_side(output_dir, out_path, fps):
    """Footage | mesh render, each at half resolution."""
    import imageio

    imgs = sorted(glob.glob(os.path.join(output_dir, "images", "*.jpg")))
    rends = sorted(glob.glob(os.path.join(output_dir, "rendered_frames", "*.jpg")))
    if not rends:
        return None
    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=8)
    for a, b in zip(imgs, rends):
        ia, ib = cv2.imread(a), cv2.imread(b)
        h, w = ia.shape[:2]
        size = (w // 2 // 8 * 8, h // 2 // 8 * 8)
        writer.append_data(cv2.cvtColor(np.hstack([cv2.resize(ia, size), cv2.resize(ib, size)]), cv2.COLOR_BGR2RGB))
    writer.close()
    return out_path


def install_param_saver(output_dir):
    """Wrap offline_app.save_mesh_results to also write each person's raw outputs (MHR
    model / shape params, joints, camera) to params_4d_individual/<id>/<frame>.npz."""
    orig = oa.save_mesh_results

    def save_with_params(outputs, faces, save_dir, focal_dir, image_path, id_current):
        orig(outputs=outputs, faces=faces, save_dir=save_dir, focal_dir=focal_dir,
             image_path=image_path, id_current=id_current)
        if outputs is None:
            return
        for pid, person in enumerate(outputs):
            # folder = track id = the person's index in masks/ (upstream's own mesh folders use pid+1)
            pid_name = id_current[pid] if id_current is not None else pid + 1
            d = os.path.join(output_dir, "params_4d_individual", str(int(pid_name)))
            os.makedirs(d, exist_ok=True)
            arrays = {}
            for k, v in person.items():
                if k in ("mask", "pred_vertices"):
                    continue  # large; the meshes are saved as .ply anyway
                if torch.is_tensor(v):
                    v = v.detach().float().cpu().numpy()
                if isinstance(v, (np.ndarray, float, int, np.floating)):
                    arrays[k] = np.asarray(v)
            np.savez(os.path.join(d, os.path.basename(image_path)[:-4] + ".npz"), **arrays)

    oa.save_mesh_results = save_with_params


def detect_people(cfg, get_frame, n_frames, bbox_thr=0.6):
    """Find the first frame with a person (same search as offline_app)."""
    from models.sam_3d_body.tools.build_detector import HumanDetector

    detector = HumanDetector(name="vitdet", device=oa.device, path=cfg.sam_3d_body["detector_path"])
    log_vram("detector loaded")
    start = min(10, max(0, n_frames - 1)) if n_frames > 10 else 0
    boxes, frame_idx, img = None, start, None
    for frame_idx in list(range(start, min(n_frames, 100))) + list(range(0, start)):
        img = get_frame(frame_idx)
        if img is None:
            continue
        # default_to_full_image=False so empty frames are skipped, not boxed whole
        boxes = detector.run_human_detection(img, bbox_thr=bbox_thr, default_to_full_image=False)
        if len(boxes) > 0:
            break
    if boxes is None or len(boxes) == 0:
        raise RuntimeError("No person detected in the first 100 frames")
    h, w = img.shape[:2]
    print(f"[Detect] {len(boxes)} person(s) on frame {frame_idx}: {boxes.round().tolist()}", flush=True)
    del detector
    free_gpu()
    return boxes, frame_idx, w, h


def run_tracking(app, cfg, args, preset, get_frame, n_frames, sam3_video):
    boxes, start_idx, width, height = detect_people(cfg, get_frame, n_frames)
    if args.max_people:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[np.argsort(-areas)[: args.max_people]]

    sam3_model, predictor = oa.build_sam3_from_config(cfg)
    log_vram("sam3 loaded")
    app.predictor = predictor
    state = predictor.init_state(video_path=sam3_video, offload_video_to_cpu=preset["offload"],
                                 offload_state_to_cpu=preset["offload"])
    predictor.clear_all_points_in_video(state)
    app.RUNTIME["inference_state"] = state
    app.RUNTIME["out_obj_ids"] = []
    for obj_id, (xmin, ymin, xmax, ymax) in enumerate(boxes):
        rel_box = np.array([[xmin / width, ymin / height, xmax / width, ymax / height]], dtype=np.float32)
        _, app.RUNTIME["out_obj_ids"], _, _ = predictor.add_new_points_or_box(
            inference_state=state, frame_idx=start_idx, obj_id=obj_id + 1, box=rel_box)
    app.on_mask_generation(start_frame_idx=0)
    log_vram("sam3 tracking done")
    obj_ids = list(app.RUNTIME["out_obj_ids"])
    app.RUNTIME["inference_state"] = None
    app.predictor = None
    del state, predictor, sam3_model
    free_gpu()
    return obj_ids, start_idx


def reuse_masks(output_dir):
    mask_paths = sorted(glob.glob(os.path.join(output_dir, "masks", "*.png")))
    if not mask_paths:
        raise FileNotFoundError(f"--reuse_masks: no masks in {output_dir}/masks")
    ids, start_idx = set(), None
    for i, mp in enumerate(mask_paths):
        u = set(np.unique(np.array(Image.open(mp))).tolist()) - {0}
        if u and start_idx is None:
            start_idx = i
        ids |= u
    print(f"[Reuse] {len(mask_paths)} masks, person ids {sorted(ids)}", flush=True)
    for d in ("rendered_frames", "rendered_frames_individual", "mesh_4d_individual", "focal_4d_individual",
              "params_4d_individual"):
        shutil.rmtree(os.path.join(output_dir, d), ignore_errors=True)
    for f in glob.glob(os.path.join(output_dir, "4d_*.mp4")):
        os.remove(f)
    return sorted(int(x) for x in ids), start_idx or 0


def run_reconstruction(app, cfg, args, preset, get_frame, start_idx, obj_ids):
    from models.sam_3d_body.sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator

    if args.focal_mm:
        h, w = get_frame(start_idx).shape[:2]
        cam_int = intrinsics_from_mm(args.focal_mm, w, h)
        focal = float(cam_int[0, 0, 0])
        print(f"[FOV] given: {args.focal_mm} mm full-frame -> f={focal:.1f} px", flush=True)
        fov = FixedIntrinsics(cam_int)
    else:
        fov = MoGeFOV(args.fov_model, cfg.paths.ckpt_root, oa.device)
        cam_int = fov.get_cam_intrinsics(get_frame(start_idx))
        focal = float(cam_int[0, 0, 0])
        if args.per_batch_fov:
            print(f"[FOV] re-estimated per batch (frame {start_idx}: f={focal:.1f} px)", flush=True)
        else:
            print(f"[FOV] fixed intrinsics from frame {start_idx}: f={focal:.1f} px", flush=True)
            if not preset["keep_fov"]:
                del fov
                free_gpu()
            fov = FixedIntrinsics(cam_int)
    model, model_cfg = load_sam_3d_body(cfg.sam_3d_body["ckpt_path"], device=oa.device,
                                        mhr_path=cfg.sam_3d_body["mhr_path"])
    app.sam3_3d_body_model = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg,
                                                human_detector=None, human_segmentor=None, fov_estimator=fov)
    log_vram("sam-3d-body loaded")
    app.RUNTIME["out_obj_ids"] = obj_ids
    with torch.autocast("cuda", enabled=False):
        app.on_4d_generation()
    log_vram("4d done")
    return dict(focal_px=focal, fov_frame=start_idx, per_batch_fov=bool(args.per_batch_fov),
                focal_source="given" if args.focal_mm else args.fov_model, focal_mm_given=args.focal_mm)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input_video", required=True, help="*.mp4 or a folder of *.jpg frames")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--vram", choices=["auto", "low", "high"], default="auto")
    ap.add_argument("--batch_size", type=int, default=None, help="SAM-3D-Body batch (default from --vram)")
    ap.add_argument("--max_people", type=int, default=None, help="track at most N people (largest first)")
    ap.add_argument("--ckpt_root", default=os.path.join(SB4D_ROOT, "checkpoints"))
    ap.add_argument("--stage", choices=["all", "track", "reconstruct"], default="all",
                    help="track: detection + SAM-3 masks only; reconstruct: body estimates from existing masks")
    ap.add_argument("--reuse_masks", action="store_true", help="same as --stage reconstruct")
    ap.add_argument("--fps", type=float, default=None, help="preview video fps (default: source fps, else 30)")
    ap.add_argument("--per_batch_fov", action="store_true",
                    help="re-estimate intrinsics per batch (zooming camera); default: once")
    ap.add_argument("--fov_model", choices=sorted(FOV_MODELS), default="moge1",
                    help="focal length estimator: moge1 (MIT weights, default) or moge2 (non-commercial weights)")
    ap.add_argument("--focal_mm", type=float, default=None,
                    help="known focal length, in mm on a 36 mm-wide (full-frame) sensor; skips estimation")
    args = ap.parse_args()
    if args.focal_mm is not None and args.focal_mm <= 0:
        ap.error("--focal_mm must be positive")
    if args.focal_mm and args.per_batch_fov:
        ap.error("--focal_mm and --per_batch_fov don't go together")

    mode = resolve_vram_mode(args.vram)
    preset = dict(VRAM_PRESETS[mode])
    if args.batch_size:
        preset["batch_size"] = args.batch_size
    precision = set_precision()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    print(f"[Setup] {gpu} ({gpu_gb:.1f} GB): vram mode {mode} {preset}, precision {precision}", flush=True)

    cfg = OmegaConf.load(os.path.join(SB4D_ROOT, "configs", "body4d.yaml"))
    cfg.paths.ckpt_root = os.path.abspath(args.ckpt_root).replace("\\", "/")
    cfg.completion.enable = False
    for k in ("sam3", "sam_3d_body"):
        for key in ("ckpt_path", "mhr_path"):  # the MoGe checkpoint is checked when it's loaded
            p = cfg[k].get(key)
            if p and not os.path.exists(p):
                raise FileNotFoundError(f"checkpoint missing: {p} (run install.py)")

    app = oa.OfflineApp.__new__(oa.OfflineApp)  # a bare OfflineApp: we manage its models
    app.CONFIG = cfg
    app.pipeline_mask = app.pipeline_rgb = app.depth_model = app.max_occ_len = app.generator = None
    app.OUTPUT_DIR = os.path.abspath(args.output_dir)
    os.makedirs(app.OUTPUT_DIR, exist_ok=True)
    app.RUNTIME = {
        "batch_size": preset["batch_size"],
        "detection_resolution": cfg.completion.get("detection_resolution", [256, 512]),
        "completion_resolution": cfg.completion.get("completion_resolution", [512, 1024]),
        "smpl_export": False,
        "bboxes": None,
    }

    get_frame, n_frames, sam3_video, src_fps = list_frames(args.input_video)
    fps = args.fps or src_fps or 30
    oa.jpg_folder_to_mp4 = functools.partial(oa.jpg_folder_to_mp4, fps=fps)  # upstream hardcodes 25

    if args.reuse_masks or args.stage == "reconstruct":
        obj_ids, start_idx = reuse_masks(app.OUTPUT_DIR)
    else:
        obj_ids, start_idx = run_tracking(app, cfg, args, preset, get_frame, n_frames, sam3_video)
        with open(os.path.join(app.OUTPUT_DIR, "tracking.json"), "w") as f:
            json.dump(dict(person_ids=[int(i) for i in obj_ids], first_person_frame=int(start_idx),
                           frames=int(n_frames)), f, indent=2)
        if args.stage == "track":
            print(f"[Done] masks for person(s) {obj_ids} in {app.OUTPUT_DIR}", flush=True)
            return
    install_param_saver(app.OUTPUT_DIR)
    cam = run_reconstruction(app, cfg, args, preset, get_frame, start_idx, obj_ids)
    sbs = write_side_by_side(app.OUTPUT_DIR, os.path.join(app.OUTPUT_DIR, "side_by_side.mp4"), fps)

    info = dict(gpu=gpu, gpu_gb=round(gpu_gb, 1), vram_mode=mode, batch_size=preset["batch_size"],
                cpu_offload=preset["offload"], precision=precision, person_ids=[int(i) for i in obj_ids],
                first_person_frame=int(start_idx), frames=int(n_frames), camera=cam,
                preview=os.path.basename(sbs) if sbs else None)
    with open(os.path.join(app.OUTPUT_DIR, "run.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[Done] {app.OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
