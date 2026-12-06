"""
Small mesh toolbox in pure numpy/Python. Geometry is built HERE and sent to Blender as plain vertex and face
lists, so it can be tested without Blender. Every mesh is a dict:
  {"verts": [[x, y, z], ...], "faces": [[i, j, k, ...], ...], "fmat": [material index per face], "mats": ["#rrggbb", ...]}
Axes: x right, y away from the audience, z up. Metres.
"""
import math

import numpy as np


def _mesh(verts, faces, fmat, mats):
    return {"verts": [[round(float(c), 4) for c in v] for v in verts], "faces": [list(map(int, f)) for f in faces],
            "fmat": [int(m) for m in fmat], "mats": list(mats)}


def lighten(hex_colour, amount=0.18):
    c = [int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]
    c = [min(255, int(v + (255 - v) * amount)) for v in c]
    return "#%02x%02x%02x" % tuple(c)


def box(sx, sy, sz, colour="#888888", top_colour=None, base=True):
    """Box centred on x/y. base=True puts the bottom on z=0. The top face can have its own colour."""
    z0 = 0.0 if base else -sz / 2.0
    x, y = sx / 2.0, sy / 2.0
    v = [(-x, -y, z0), (x, -y, z0), (x, y, z0), (-x, y, z0), (-x, -y, z0 + sz), (x, -y, z0 + sz), (x, y, z0 + sz), (-x, y, z0 + sz)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mats = [colour, top_colour or lighten(colour)]
    return _mesh(v, f, [0, 1, 0, 0, 0, 0], mats)


def merge(meshes):
    verts, faces, fmat, mats = [], [], [], []
    for m in meshes:
        off, moff = len(verts), len(mats)
        verts += m["verts"]
        faces += [[i + off for i in f] for f in m["faces"]]
        fmat += [k + moff for k in m["fmat"]]
        mats += m["mats"]
    return _mesh(verts, faces, fmat, mats)


def stairs(width, depth, height, n, colour="#8a8a8a", top_colour=None):
    """n boxes of rising height. The low step is at the audience side (small y), the top step at the back."""
    n = int(max(2, n))
    dh, dd = height / n, depth / n
    parts = []
    for i in range(n):
        d_i = depth - i * dd           # step i reaches from its front edge back to the full depth
        b = box(width, d_i, dh * (i + 1), colour, top_colour)
        for v in b["verts"]:
            v[1] += -depth / 2.0 + i * dd + d_i / 2.0
        parts.append(b)
    return merge(parts)


def lathe(rings, segs=20, caps=True, mats=None, smooth_ready=True):
    """
    Revolve rings around the z axis. rings: list of (z, rx, ry, material_index), any order of z.
    Face material = material of the lower ring of each band. mats = list of hex colours.
    """
    rings = sorted(rings, key=lambda r: r[0])
    verts, faces, fmat = [], [], []
    for z, rx, ry, _ in rings:
        for s in range(segs):
            a = 2 * math.pi * s / segs
            verts.append((rx * math.cos(a), ry * math.sin(a), z))
    for r in range(len(rings) - 1):
        for s in range(segs):
            a, b = r * segs + s, r * segs + (s + 1) % segs
            faces.append((a, b, b + segs, a + segs))
            fmat.append(rings[r][3])
    if caps:
        for idx, flip in ((0, True), (len(rings) - 1, False)):
            z, rx, ry, mi = rings[idx]
            c = len(verts)
            verts.append((0.0, 0.0, z))
            for s in range(segs):
                a, b = idx * segs + s, idx * segs + (s + 1) % segs
                faces.append((c, b, a) if flip else (c, a, b))
                fmat.append(mi)
    return _mesh(verts, faces, fmat, mats or ["#888888"])


def sphere(r, segs=14, rings_n=9, cap_from=None, colour="#d9b99b", cap_colour=None):
    """Sphere. Rings above cap_from (fraction of the radius, 0..1) get cap_colour (a hair cap, for example)."""
    rings = []
    for i in range(rings_n + 1):
        t = -math.pi / 2 + math.pi * i / rings_n
        z, rr = r * math.sin(t), r * math.cos(t)
        mi = 1 if (cap_from is not None and z > cap_from * r) else 0
        rings.append((z, max(rr, 1e-4), max(rr, 1e-4) * 0.92, mi))
    return lathe(rings, segs, caps=False, mats=[colour, cap_colour or colour])


def limb(length, r_top, r_bot, bands, segs=10):
    """
    A tapered limb hanging down from its pivot at z=0. bands = [(fraction_end, hex), ...] from the top down.
    """
    mats = [b[1] for b in bands]
    rings = []
    n = 8
    for i in range(n + 1):
        t = i / n
        mi = next((k for k, b in enumerate(bands) if t <= b[0] + 1e-9), len(bands) - 1)
        r = r_top + (r_bot - r_top) * t
        rings.append((-length * t, r, r * 0.9, mi))
    return lathe(rings, segs, True, mats)


def bounds(mesh):
    a = np.array(mesh["verts"])
    return a.min(axis=0).tolist(), a.max(axis=0).tolist()


def translate(mesh, dx=0.0, dy=0.0, dz=0.0):
    out = dict(mesh)
    out["verts"] = [[v[0] + dx, v[1] + dy, v[2] + dz] for v in mesh["verts"]]
    return out
