"""
A simple jointed mannequin built from geometry, dressed from a costume model (shape_analysis.costume_model).

Hierarchy (every pivot is relative to its parent, metres, front of the figure faces -y at yaw 0):
  root (on the floor, moved by the choreography)
    hips  pivot z=0.9      pelvis, torso, neck, garment (lathe from the drawn silhouette)
      head      pivot above the hips
      armL/armR pivot at the shoulders, hanging limb, sleeve colour then skin
    legL/legR   pivot at the hip joints, hanging limb, leg colour then shoe
Forward swing of a limb is a NEGATIVE rotation about x.
"""
import numpy as np
from pathlib import Path

import geometry as g
import relief
from scipy import ndimage as ndi

HIPS_Z = 0.9
SHOULDER_Z = 1.40
HEAD_Z = 1.50


def default_model():
    return {"height": 1.75, "legs": True, "skin": "#d9b99b", "hair": "#2a1f1a", "torso": "#6b7280", "sleeve": "#6b7280",
            "lower": "#374151", "leg": "#374151", "hem": "#374151", "shoe": "#111111", "shoulder_r": 0.2, "waist_r": 0.15,
            "garment": "trousers", "rings": [[1.4, 0.18, 0.11, 0], [1.15, 0.17, 0.1, 0], [0.95, 0.15, 0.09, 0]],
            "mats": ["#6b7280"], "bands": {"neck": 0.14, "shoulder": 0.22, "waist": 0.5}}


def _uv(mesh, offset, aspect, height=1.75):
    """Front projection: the drawing is wrapped on the figure as seen from the audience (x across, z up)."""
    ox, oy, oz = offset
    w = height * aspect
    uv = []
    for f in mesh["faces"]:
        uv.append([[round(min(max(0.5 + (mesh["verts"][i][0] + ox) / w, 0.0), 1.0), 4),
                    round(min(max((mesh["verts"][i][2] + oz) / height, 0.0), 1.0), 4)] for i in f])
    return uv


def figure(model=None, wrap=None, solid=True):
    m = {**default_model(), **(model or {})}
    frag = _fragments(m, wrap) if (wrap and solid) else None
    sr = float(m["shoulder_r"])
    rings = [list(r) for r in m["rings"]]
    # the garment is built in hips space (z - HIPS_Z) and never sits tighter than the torso
    garment_rings = [(z - HIPS_Z, max(rx, 0.1), max(ry, 0.07), mi) for z, rx, ry, mi in rings]
    parts = []
    parts.append({"name": "hips", "parent": "root", "pivot": [0.0, 0.0, HIPS_Z], "meshes": [
        g.lathe([(-0.12, 0.13, 0.09, 0), (0.0, 0.16, 0.1, 0), (0.1, 0.14, 0.09, 1)], 14, True, [m["lower"], m["torso"]]),
        g.lathe([(0.1, 0.14, 0.09, 0), (0.35, sr * 0.82, 0.1, 0), (SHOULDER_Z - HIPS_Z, sr * 0.85, 0.1, 0)], 14, True, [m["torso"]]),
        g.lathe(garment_rings, 20, True, m["mats"]),
    ]})
    parts.append({"name": "head", "parent": "hips", "pivot": [0.0, 0.0, HEAD_Z - HIPS_Z - 0.04], "meshes": [
        g.lathe([(-0.08, 0.04, 0.04, 0), (0.0, 0.045, 0.045, 0)], 8, False, [m["skin"]]),
        g.translate(g.sphere(0.105, 14, 9, cap_from=0.15, colour=m["skin"], cap_colour=m["hair"]), 0.0, 0.0, 0.1),
    ]})
    for side, sx in (("L", -1.0), ("R", 1.0)):
        parts.append({"name": "arm" + side, "parent": "hips",
                      "pivot": [sx * (sr * 0.95 + 0.045), 0.0, SHOULDER_Z - HIPS_Z - 0.03],
                      "meshes": [g.limb(0.68, 0.052, 0.036, [(0.62, m["sleeve"]), (1.0, m["skin"])], 10)]})
    leg_bands = [(0.9, m["leg"]), (1.0, m["shoe"])] if m["legs"] else [(0.88, m["skin"]), (1.0, m["shoe"])]
    for side, sx in (("L", -1.0), ("R", 1.0)):
        parts.append({"name": "leg" + side, "parent": "hips", "pivot": [sx * 0.085, 0.0, -0.02],
                      "meshes": [g.limb(HIPS_Z - 0.02, 0.078, 0.05, leg_bands, 10)]})
    out = []
    for p in parts:
        mesh = g.merge(p["meshes"])
        px, py, pz = p["pivot"]
        extra = HIPS_Z if p["parent"] == "hips" else 0.0
        if frag and p["name"] in ("armL", "armR", "legL", "legR") and p["name"] not in frag:
            # this limb is not in the drawing (hidden or merged into the garment): keep an almost invisible stub so the motion still works
            stub = {"verts": [[0, 0, 0], [0.001, 0, 0], [0, 0, -0.001]], "faces": [[0, 1, 2]], "fmat": [0], "mats": ["#d8d4cc"]}
            out.append({"name": p["name"], "parent": p["parent"], "pivot": p["pivot"], "mesh": stub})
            continue
        if frag and p["name"] in frag:
            fm, fpivot, fparent = frag[p["name"]]
            out.append({"name": p["name"], "parent": fparent, "pivot": fpivot, "mesh": fm})
            continue
        textured = wrap and (p["name"] in ("hips", "head") or (p["name"] in ("legL", "legR") and m["legs"]))
        if textured:
            mesh["uv"] = _uv(mesh, (px, py, pz + extra), wrap["aspect"], m["height"])
        out.append({"name": p["name"], "parent": p["parent"], "pivot": p["pivot"], "mesh": mesh})
    return {"parts": out, "height": m["height"], "eye_z": 1.62, "texture": (wrap or {}).get("path")}


def _fragments(model, wrap):
    """
    Split the drawn figure into fragments (head, torso with garment, two arms, and two legs for trousers) and give every
    fragment a solid slab, so the figure is the drawn silhouette in 3D and the limbs can still move.
    Returns {part name: (mesh in part space, pivot, parent)} or None when the mask is not usable.
    """
    from PIL import Image
    mp = (wrap or {}).get("mask_path")
    if not mp or not Path(mp).exists():
        return None
    mask = np.asarray(Image.open(mp).convert("L")) > 127
    h, w = mask.shape
    if mask.sum() < 400:
        return None
    H = float(model["height"])
    w_m = H * float(wrap["aspect"])
    px = w_m / float(w)
    bands = model.get("bands", {})
    t_neck, t_sh, t_waist = float(bands.get("neck", 0.14)), float(bands.get("shoulder", 0.22)), float(bands.get("waist", 0.5))
    rows = np.arange(h)[:, None] / float(h)
    cols = np.arange(w)[None, :]
    r0, r1 = int(t_sh * h), max(int(t_waist * h), int(t_sh * h) + 2)
    mids = [np.where(mask[r])[0] for r in range(r0, r1)]
    mids = [(x.min() + x.max()) / 2.0 for x in mids if len(x) > 3]
    cx = float(np.median(mids)) if mids else w / 2.0
    cut = max(float(model.get("shoulder_r", 0.2)) * 1.05 / px, 4.0)
    head = mask & (rows < t_neck)
    zone = mask & ~head & (rows >= t_neck + 0.01) & (rows < t_waist + 0.02)
    left = zone & (cols < cx - cut)
    right = zone & (cols > cx + cut)
    for arm in (left, right):          # drop crumbs: a fragment must be a real piece
        lab, n = ndi.label(arm)
        for i in range(1, n + 1):
            if (lab == i).sum() < 0.004 * mask.sum():
                arm &= lab != i
    legs_on = bool(model.get("legs"))
    hip_t = 1.0 - HIPS_Z / H
    legL = legR = np.zeros_like(mask)
    if legs_on:
        low = mask & (rows >= hip_t)
        legL, legR = low & (cols < cx), low & (cols >= cx)
    body = mask & ~head & ~left & ~right & ~legL & ~legR
    out = {}
    sr = float(model.get("shoulder_r", 0.2))

    def add(name, region, parent, pivot_world, parent_world):
        mesh = relief.slab(mask, region, w_m, H, rows=64, cap=0.075, x0_px=cx)
        if mesh is None:
            return
        local = relief.translate(mesh, -pivot_world[0], -pivot_world[1], -pivot_world[2])
        pivot_local = [pivot_world[i] - parent_world[i] for i in range(3)]
        out[name] = (local, pivot_local, parent)

    hips_w = (0.0, 0.0, HIPS_Z)
    add("hips", body, "root", hips_w, (0.0, 0.0, 0.0))
    add("head", head, "hips", (0.0, 0.0, HEAD_Z - 0.04), hips_w)
    add("armL", left, "hips", (-(sr * 0.95 + 0.045), 0.0, SHOULDER_Z - 0.03), hips_w)
    add("armR", right, "hips", ((sr * 0.95 + 0.045), 0.0, SHOULDER_Z - 0.03), hips_w)
    if legs_on:
        add("legL", legL, "hips", (-0.085, 0.0, HIPS_Z - 0.02), hips_w)
        add("legR", legR, "hips", (0.085, 0.0, HIPS_Z - 0.02), hips_w)
    return out if "hips" in out else None


def dancer_figure(model=None):
    """
    Articulated figure for motion taken from a video (elbows and knees bend). Plain colours, no wrapped drawing.
    Parts and parents: hips > chest > head, armL/armR (upper arm) > foreL/foreR, hips > legL/legR (thigh) > shinL/shinR.
    Every pivot is relative to the parent's own origin, limbs hang down from their pivot.
    """
    m = {**default_model(), **(model or {})}
    sr = float(m["shoulder_r"])
    chest_z = 0.1
    sh_z = SHOULDER_Z - HIPS_Z - 0.03 - chest_z
    parts = [
        {"name": "hips", "parent": "root", "pivot": [0.0, 0.0, HIPS_Z],
         "mesh": g.lathe([(-0.12, 0.13, 0.09, 0), (0.0, 0.16, 0.1, 0), (0.1, 0.14, 0.09, 1)], 14, True, [m["lower"], m["torso"]])},
        {"name": "chest", "parent": "hips", "pivot": [0.0, 0.0, chest_z],
         "mesh": g.lathe([(0.0, 0.14, 0.09, 0), (0.3, sr * 0.82, 0.1, 0), (0.4, sr * 0.85, 0.1, 0)], 14, True, [m["torso"]])},
        {"name": "head", "parent": "chest", "pivot": [0.0, 0.0, 0.40],
         "mesh": g.merge([g.lathe([(-0.06, 0.04, 0.04, 0), (0.0, 0.045, 0.045, 0)], 8, False, [m["skin"]]),
                          g.translate(g.sphere(0.105, 14, 9, cap_from=0.15, colour=m["skin"], cap_colour=m["hair"]), 0.0, 0.0, 0.1)])},
    ]
    for side, sx in (("L", -1.0), ("R", 1.0)):
        parts.append({"name": "arm" + side, "parent": "chest", "pivot": [sx * (sr * 0.95 + 0.045), 0.0, sh_z],
                      "mesh": g.limb(0.32, 0.05, 0.04, [(1.0, m["sleeve"])], 10)})
        parts.append({"name": "fore" + side, "parent": "arm" + side, "pivot": [0.0, 0.0, -0.32],
                      "mesh": g.limb(0.30, 0.04, 0.03, [(1.0, m["skin"])], 10)})
    for side, sx in (("L", -1.0), ("R", 1.0)):
        parts.append({"name": "leg" + side, "parent": "hips", "pivot": [sx * 0.085, 0.0, -0.02],
                      "mesh": g.limb(0.45, 0.078, 0.06, [(1.0, m["leg"] if m["legs"] else m["skin"])], 10)})
        parts.append({"name": "shin" + side, "parent": "leg" + side, "pivot": [0.0, 0.0, -0.45],
                      "mesh": g.limb(0.43, 0.058, 0.045, [(0.88, m["leg"] if m["legs"] else m["skin"]), (1.0, m["shoe"])], 10)})
    return {"parts": parts, "height": m["height"], "eye_z": 1.62, "texture": None, "rig": True}
