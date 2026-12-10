"""Stage 4: build the MHR body (armature + skinned LOD1 mesh) animated from a motion file, with
the recording camera, and export FBX (and optionally .blend).

    blender -b --factory-startup -P pipeline/blender_mhr_fbx.py -- <motion.npz> <out.fbx>
        [--no-mesh] [--blend <out.blend>] [--world camera]

Scene: Z up, metres. By default the motion file's world (ground at z = 0, see prepare_motion.py);
--world camera keeps the raw camera frame (camera at the origin looking +Y). Bones' rest frames
are MHR's own joint frames, so the keyed rotations are MHR's joint rotations exactly (bones may
point along odd local axes). Clip frame k is keyed at scene frame k, i.e. FBX time k / fps
(Blender's FBX importer shows it at frame k + 1). The camera is
keyed static, with the estimated focal length on a 36 mm wide sensor.

FBX axes: exported -Z forward / Y up, the convention of Unity, Godot and Unreal importers.
"""
import argparse
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

ap = argparse.ArgumentParser(prog="blender_mhr_fbx.py")
ap.add_argument("motion")
ap.add_argument("out_fbx")
ap.add_argument("--no-mesh", action="store_true")
ap.add_argument("--blend")
ap.add_argument("--world", choices=["ground", "camera"], default="ground")
ap.add_argument("--name", default="MHR")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

D = np.load(args.motion)
names = [str(n) for n in D["names"]]
parents = D["parents"]
T = D["pose_R"].shape[0]
fps = float(D["fps"])
frame_idx = D["frame_idx"] if "frame_idx" in D else np.arange(T)
if args.world == "ground" and "world_R" in D:
    WR, Wt, cam_M = D["world_R"], D["world_t"], D["cam_world"]
else:
    WR, Wt = np.eye(3), np.zeros(3)
    cam_M = np.eye(4)
    cam_M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # look +Y, up +Z
pose_R = np.einsum("ij,tkjl->tkil", WR, D["pose_R"])
pose_p = D["pose_p"] @ WR.T + Wt


def mat4(R, p):
    m = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            m[i][j] = float(R[i, j])
        m[i][3] = float(p[i])
    return m


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = int(round(fps))
scene.render.fps_base = scene.render.fps / fps
scene.frame_start, scene.frame_end = int(frame_idx[0]), int(frame_idx[-1])   # FBX time = frame / fps
scene.unit_settings.system = "METRIC"

# ---- armature at rest ----
arm_data = bpy.data.armatures.new(f"{args.name}_rig")
arm = bpy.data.objects.new(f"{args.name}_rig", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
rest = [mat4(D["rest_R"][j], D["rest_p"][j]) for j in range(len(names))]
for j, n in enumerate(names):
    eb = arm_data.edit_bones.new(n)
    kids = [k for k in range(len(names)) if parents[k] == j]   # length: to the first child, else 3 cm
    length = max(0.01, float(np.linalg.norm(D["rest_p"][kids[0]] - D["rest_p"][j]))) if kids else 0.03
    eb.head = (0, 0, 0)
    eb.tail = (0, length, 0)
    eb.matrix = rest[j]
for j, n in enumerate(names):
    if parents[j] >= 0:
        arm_data.edit_bones[n].parent = arm_data.edit_bones[names[parents[j]]]
bpy.ops.object.mode_set(mode="OBJECT")

# ---- skinned mesh ----
if not args.no_mesh:
    rv, faces = D["rest_verts"], D["faces"]
    me = bpy.data.meshes.new(f"{args.name}_body")
    me.from_pydata(rv.tolist(), [], faces.tolist())
    me.update()
    body = bpy.data.objects.new(f"{args.name}_body", me)
    scene.collection.objects.link(body)
    for f in me.polygons:
        f.use_smooth = True
    groups = [body.vertex_groups.new(name=n) for n in names]
    idx, w = D["skin_idx"], D["skin_w"]
    for v in range(len(rv)):
        for k in range(idx.shape[1]):
            if w[v, k] > 1e-5:
                groups[int(idx[v, k])].add([v], float(w[v, k]), "REPLACE")
    body.parent = arm
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = arm

# ---- animation: pose_bone.matrix_basis from global joint frames ----
pb = arm.pose.bones
for b in pb:
    b.rotation_mode = "QUATERNION"
rest_local = [(rest[parents[j]].inverted() @ rest[j]) if parents[j] >= 0 else rest[j] for j in range(len(names))]
for t in range(T):
    G = [mat4(pose_R[t, j], pose_p[t, j]) for j in range(len(names))]
    key = int(frame_idx[t])
    for j, n in enumerate(names):
        p = parents[j]
        local = (G[p].inverted() @ G[j]) if p >= 0 else G[j]
        loc, rot, _ = (rest_local[j].inverted() @ local).decompose()
        b = pb[n]
        b.location = loc
        b.rotation_quaternion = rot
        b.keyframe_insert("location", frame=key)
        b.keyframe_insert("rotation_quaternion", frame=key)

# ---- camera (static) ----
cam_data = bpy.data.cameras.new("RecordingCamera")
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = 36.0
cam_data.lens = float(D["focal_px"]) * 36.0 / float(D["width"])
cam = bpy.data.objects.new("RecordingCamera", cam_data)
cam.matrix_world = mat4(np.asarray(cam_M)[:3, :3], np.asarray(cam_M)[:3, 3])
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = int(D["width"]), int(D["height"])

os.makedirs(os.path.dirname(os.path.abspath(args.out_fbx)), exist_ok=True)
if args.blend:
    bpy.context.preferences.filepaths.save_version = 0   # no .blend1 backups next to the outputs
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.blend))
bpy.ops.export_scene.fbx(
    filepath=args.out_fbx, use_selection=False, object_types={"ARMATURE", "MESH", "CAMERA"},
    add_leaf_bones=False, bake_anim=True, bake_anim_use_all_actions=False,
    bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0.0,
    axis_forward="-Z", axis_up="Y", apply_scale_options="FBX_SCALE_UNITS",
)
print(f"[fbx] wrote {args.out_fbx} ({T} frames @ {fps} fps, {len(names)} joints, "
      f"mesh={not args.no_mesh}, world={args.world})")
