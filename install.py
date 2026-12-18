#!/usr/bin/env python3
"""Set up everything video2fbx.py needs. Safe to re-run: finished steps are skipped.

    python install.py            # set up / repair
    python install.py --check    # only report what is missing

Steps:
  1. tools        git, uv, ffmpeg / ffprobe on PATH; Blender 4.2+ (checked, not installed)
  2. sam-body4d   cloned to third_party/sam-body4d at a pinned commit + patches/sam-body4d-lowvram.patch
  3. capture env  third_party/sam-body4d/.venv: Python 3.12, torch 2.8 + CUDA 12.6, SAM-3, SAM-3D-Body,
                  MoGe, detectron2 (built from source: needs the CUDA toolkit, and on Windows Visual
                  Studio 2022 C++ build tools)
  4. checkpoints  from Hugging Face. facebook/sam3 and facebook/sam-3d-body-dinov3 are gated: request
                  access on their pages, then `hf auth login` once before running this
  5. export env   .venv: Python 3.12, mhr + pymomentum (CPU), OpenCV, Pillow
  6. MHR assets   assets/mhr: rig + LOD1 mesh from the MHR v1.2.2 release, checked against its hashes

torch 2.8 + cu126 is the newest build that still runs on Pascal (GTX 10-series, sm_61) cards.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

REPO = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(REPO, "third_party")
SB4D = os.path.join(TP, "sam-body4d")
SB4D_URL, SB4D_COMMIT = "https://github.com/gaomingqi/sam-body4d.git", "21af1020979ef32ddf6be3597ef59a68bad2f1bf"
D2 = os.path.join(TP, "detectron2")
D2_URL, D2_COMMIT = "https://github.com/facebookresearch/detectron2.git", "a1ce2f956a1d2212ad672e3c47d53405c2fe4312"
PATCH = os.path.join(REPO, "patches", "sam-body4d-lowvram.patch")
BIN, EXE = ("Scripts", ".exe") if os.name == "nt" else ("bin", "")
SB4D_PY = os.path.join(SB4D, ".venv", BIN, "python" + EXE)
EXPORT_PY = os.path.join(REPO, ".venv", BIN, "python" + EXE)
TORCH = ["torch==2.8.0", "torchvision==0.23.0"]
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
EXPORT_PKGS = ["mhr==1.2.2", "pymomentum-cpu==0.1.115.post0", "opencv-python-headless", "pillow"]
MHR_RELEASE = "https://github.com/facebookresearch/MHR/releases/download/v1.2.2/"
MHR_DIR = os.path.join(REPO, "assets", "mhr")
CKPT = os.path.join(SB4D, "checkpoints")
CHECKPOINTS = [  # (Hugging Face repo, files, folder under checkpoints/)
    ("facebook/sam3", ["sam3.pt"], "sam3"),
    ("facebook/sam-3d-body-dinov3", ["model.ckpt", "model_config.yaml", "assets/mhr_model.pt"], "sam-3d-body-dinov3"),
    ("Ruicheng/moge-vitl", ["model.pt"], "moge-vitl"),  # MoGe-1: MIT weights (MoGe-2's are non-commercial)
]

CHECK = False
problems = []


def say(step, msg):
    print(f"[{step}] {msg}", flush=True)


def sh(cmd, cwd=None, env=None):
    print("    $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def ok(cmd, cwd=None):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True).returncode == 0
    except OSError:
        return False


def todo(step, msg):
    """Report a missing piece; True if this run should go on and do it."""
    say(step, ("MISSING: " if CHECK else "installing: ") + msg)
    if CHECK:
        problems.append(f"{step}: {msg}")
    return not CHECK


# ---------------------------------------------------------------- steps
def tools():
    for t in ("git", "uv", "ffmpeg", "ffprobe"):
        if shutil.which(t):
            say("tools", f"{t}: {shutil.which(t)}")
        else:
            problems.append(f"tools: {t} not on PATH")
            say("tools", f"MISSING: {t} (uv: https://docs.astral.sh/uv/ ; ffmpeg: https://ffmpeg.org)")
    sys.path.insert(0, REPO)
    try:
        from video2fbx import find_blender
        say("tools", f"blender: {find_blender(None)}")
    except SystemExit:
        problems.append("tools: Blender not found (install 4.2+ from blender.org, or set BLENDER)")
        say("tools", "MISSING: Blender (install 4.2+ from blender.org, or set BLENDER=<path to blender>)")


def sam_body4d():
    if not os.path.isdir(os.path.join(SB4D, ".git")):
        if not todo("sam-body4d", f"clone {SB4D_URL}"):
            return
        os.makedirs(TP, exist_ok=True)
        sh(["git", "clone", SB4D_URL, SB4D])
        sh(["git", "checkout", SB4D_COMMIT], cwd=SB4D)
    if ok(["git", "apply", "--reverse", "--check", PATCH], cwd=SB4D):
        say("sam-body4d", "patch applied")
    elif ok(["git", "apply", "--check", PATCH], cwd=SB4D):
        if todo("sam-body4d", "apply patches/sam-body4d-lowvram.patch"):
            sh(["git", "apply", PATCH], cwd=SB4D)
    else:
        problems.append("sam-body4d: the patch neither applies nor is applied: the checkout has other changes")
        say("sam-body4d", f"PROBLEM: the patch doesn't apply cleanly; compare `git -C {SB4D} diff` with {PATCH}")


def capture_env():
    if not os.path.isdir(SB4D):
        return
    if not os.path.isfile(SB4D_PY):
        if not todo("capture env", "venv + torch + sam-body4d requirements (several GB)"):
            return
        sh(["uv", "venv", "--python", "3.12", ".venv"], cwd=SB4D)
    uvpip = ["uv", "pip", "install", "--python", SB4D_PY]
    if not ok([SB4D_PY, "-c", "import torch; assert torch.__version__.startswith('2.8.0')"]):
        if todo("capture env", "torch 2.8.0 (CUDA 12.6)"):
            sh(uvpip + TORCH + ["--index-url", TORCH_INDEX])
    if not ok([SB4D_PY, "-c", "import sam3, moge, pyrender, decord, models.sam_3d_body"], cwd=SB4D):
        if todo("capture env", "sam-body4d + SAM-3 requirements"):
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
                f.write("numpy>=2,<2.3\n")   # SAM-3 pins numpy 1.26; MoGe needs 2
            sh(uvpip + ["--index-strategy", "unsafe-best-match", "--extra-index-url", TORCH_INDEX, "--override",
                        f.name, "-e", "models/sam3", "-e", ".", "setuptools", "wheel", "ninja", "scikit-image",
                        "huggingface_hub[cli]"], cwd=SB4D)
    if ok([SB4D_PY, "-c", "import detectron2._C"]):
        say("capture env", "ok (torch, sam-body4d, detectron2)")
    elif todo("capture env", f"detectron2 {D2_COMMIT[:7]} (built from source)"):
        build_detectron2()


def build_detectron2():
    if not os.path.isdir(D2):
        sh(["git", "clone", D2_URL, D2])
    sh(["git", "checkout", D2_COMMIT], cwd=D2)
    cap = subprocess.run([SB4D_PY, "-c", "import torch; c = torch.cuda.get_device_capability(); print(f'{c[0]}.{c[1]}')"],
                         capture_output=True, text=True).stdout.strip() or "6.1;7.5;8.6;8.9"
    env = dict(os.environ, FORCE_CUDA="1", TORCH_CUDA_ARCH_LIST=cap, MAX_JOBS=os.environ.get("MAX_JOBS", "6"),
               DISTUTILS_USE_SDK="1")
    cmd = ["uv", "pip", "install", "--python", SB4D_PY, "--no-build-isolation", "--no-deps", "."]
    if os.name == "nt":
        # MSVC needs its environment: run the build inside vcvars64
        vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                               "Microsoft Visual Studio", "Installer", "vswhere.exe")
        vs = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                             "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                            capture_output=True, text=True).stdout.strip() if os.path.isfile(vswhere) else ""
        if not vs:
            raise SystemExit("detectron2 needs Visual Studio 2022 with the C++ build tools (vswhere found none)")
        vcvars = os.path.join(vs, "VC", "Auxiliary", "Build", "vcvars64.bat")
        with tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False) as f:
            f.write(f'@call "{vcvars}" >nul\r\n' + subprocess.list2cmdline(cmd) + "\r\n")
        cmd = ["cmd", "/c", f.name]
    sh(cmd, cwd=D2, env=env)


def checkpoints():
    # the CLI as a module: uv's hf.exe launcher breaks when the venv's Python is moved or upgraded
    hf = [SB4D_PY, "-m", "huggingface_hub.cli.hf"]
    for repo, files, sub in CHECKPOINTS:
        d = os.path.join(CKPT, sub)
        missing = [f for f in files if not os.path.isfile(os.path.join(d, f))]
        if not missing:
            say("checkpoints", f"{repo}: ok")
            continue
        if not todo("checkpoints", f"{repo}: {', '.join(missing)}"):
            continue
        if not ok(hf + ["version"]):
            raise SystemExit("the hf CLI is missing from the capture env; run install.py again after it is set up")
        try:
            sh(hf + ["download", repo, *missing, "--local-dir", d])
        except subprocess.CalledProcessError:
            raise SystemExit(f"download of {repo} failed. If it is gated: request access at "
                             f"https://huggingface.co/{repo}, run `{' '.join(hf)} auth login`, then re-run install.py")


def export_env():
    if not os.path.isfile(EXPORT_PY):
        if not todo("export env", ".venv (mhr, pymomentum, opencv, pillow)"):
            return
        sh(["uv", "venv", "--python", "3.12", ".venv"], cwd=REPO)
    if ok([EXPORT_PY, "-c", "import mhr, pymomentum, cv2, PIL"]):
        say("export env", "ok")
    elif todo("export env", " ".join(EXPORT_PKGS)):
        sh(["uv", "pip", "install", "--python", EXPORT_PY] + EXPORT_PKGS)


def mhr_assets():
    need = {"rig.npz": "mhr-assets-v1-common.zip", "lod1.npz": "mhr-assets-v1-lod1.zip"}
    missing = [f for f in need if not os.path.isfile(os.path.join(MHR_DIR, f))]
    if not missing:
        say("MHR assets", "ok")
        return
    if not todo("MHR assets", ", ".join(missing) + f" from {MHR_RELEASE}"):
        return
    os.makedirs(MHR_DIR, exist_ok=True)
    manifest_path = os.path.join(MHR_DIR, "mhr-assets-v1.json")
    urllib.request.urlretrieve(MHR_RELEASE + "mhr-assets-v1.json", manifest_path)
    manifest = json.load(open(manifest_path))
    sums = {manifest["common"]["filename"]: manifest["common"]["sha256"],
            **{v["filename"]: v["sha256"] for v in manifest["lods"].values()}}
    for f in missing:
        z = os.path.join(MHR_DIR, need[f])
        if not os.path.isfile(z):
            print(f"    downloading {need[f]}", flush=True)
            urllib.request.urlretrieve(MHR_RELEASE + need[f], z)
        h = hashlib.sha256(open(z, "rb").read()).hexdigest()
        if h != sums[need[f]]:
            os.remove(z)
            raise SystemExit(f"{need[f]}: sha256 mismatch, removed; re-run install.py")
        zipfile.ZipFile(z).extractall(MHR_DIR)


def main():
    global CHECK
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only report what is missing")
    CHECK = ap.parse_args().check
    tools()
    if any(p.startswith("tools: git") or p.startswith("tools: uv") for p in problems) and not CHECK:
        raise SystemExit("install git and uv first")
    sam_body4d()
    capture_env()
    checkpoints()
    export_env()
    mhr_assets()
    if problems:
        print("\nnot ready:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("\nready: python video2fbx.py <video> <out_dir>")


if __name__ == "__main__":
    main()
