"""
Targets for a downloaded human model (for example the Mixamo X Bot) from the dancer joint angles.

The dancer rig (video_catalog.rig_angles) gives rotations per part for the articulated figure. A real human model has its own
bone axes, so instead of copying angles we give every bone a DIRECTION in figure space (x right, y away from the audience,
z up; the figure faces -y). Inside Blender the bones are turned so that they point that way (see blender_stage_builder.MODEL_SOLVE).
"""
import numpy as np
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 1.0])
DOWN = np.array([0.0, 0.0, -1.0])
# Bones that receive a direction, in the order the solver visits them (parents first).
BONES = ["Spine", "Spine1", "Spine2", "LeftArm", "LeftForeArm", "RightArm", "RightForeArm",
         "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot"]
# The figure's own names are the viewer's left / right: the +x side is the figure's anatomical left.
SIDE = {"Left": "R", "Right": "L"}


def _rot(ax, ay):
    return Rotation.from_euler("y", ay).as_matrix() @ Rotation.from_euler("x", ax).as_matrix()


def frame_targets(rig, i):
    """rig: the per-character dict {part: {"x": [...], "y": [...]}}. Returns {bone: direction or None} for frame i."""
    g = lambda part: (rig[part]["x"][min(i, len(rig[part]["x"]) - 1)], rig[part]["y"][min(i, len(rig[part]["y"]) - 1)])
    Rc = _rot(*g("chest"))
    out = {}
    rv = Rotation.from_matrix(Rc).as_rotvec()
    for k, name in enumerate(("Spine", "Spine1", "Spine2")):
        out[name] = (Rotation.from_rotvec(rv * (k + 1) / 3.0).as_matrix() @ UP).tolist()
    for side, n in SIDE.items():
        arm = Rc @ _rot(*g("arm" + n))
        out[side + "Arm"] = (arm @ DOWN).tolist()
        out[side + "ForeArm"] = (arm @ _rot(*g("fore" + n)) @ DOWN).tolist()
        leg = _rot(*g("leg" + n))
        out[side + "UpLeg"] = (leg @ DOWN).tolist()
        out[side + "Leg"] = (leg @ _rot(*g("shin" + n)) @ DOWN).tolist()
        out[side + "Foot"] = None                      # the foot stays as it is in the T-pose (flat on the ground)
    return out


def targets(rig, n):
    """All frames: {bone: [direction, ...]} (None where the bone keeps its rest direction)."""
    per = [frame_targets(rig, i) for i in range(n)]
    return {b: [round_dir(p[b]) for p in per] for b in BONES}


def round_dir(v):
    return None if v is None else [round(float(x), 4) for x in v]
