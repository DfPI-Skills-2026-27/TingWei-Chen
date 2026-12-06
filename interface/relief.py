"""
Turn a flat cut-out (a mask in a picture) into a solid, rounded 3D slab ("inflated relief").

The picture is sampled on a coarse grid. Every grid point inside the mask becomes a vertex on the front surface and one on the
back surface. The thickness comes from the distance to the silhouette, so the outline stays exactly the drawn shape and the
middle bulges like a pillow. The picture is projected from the front (the same UV on both faces).
Pure numpy/scipy, no Blender needed. A mesh is {"verts", "faces", "fmat", "mats", "uv"} (see geometry.py).
"""
import numpy as np
from scipy import ndimage as ndi


def slab(mask, region, w_m, h_m, rows=70, cap=0.08, x0_px=None, z_shift=0.0, front_only=False):
    """
    mask    full figure mask (h x w, bool): gives the thickness everywhere, also across the cuts between fragments
    region  bool mask (same size): the fragment to build
    w_m,h_m size of the whole picture in metres (x right, z up, the picture stands on z=0)
    cap     largest half thickness in metres
    x0_px   pixel column that becomes x = 0 (default: the middle of the picture)
    Returns (mesh, origin) where mesh verts are in picture space (metres) and origin is not used for placement.
    """
    h, w = mask.shape
    s = max(1, int(np.ceil(h / float(rows))))
    ys, xs = np.where(region)
    if len(ys) == 0:
        return None
    thin = min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    s = int(max(1, min(s, thin // 6)))      # thin fragments (arms) need a finer grid
    px_m = w_m / float(w)
    x0_px = w / 2.0 if x0_px is None else float(x0_px)
    edt = ndi.distance_transform_edt(mask)
    ij = {}
    pts = []
    rr = list(range(0, h, s))
    cc = list(range(0, w, s))
    inside = np.zeros((len(rr), len(cc)), bool)
    for a, r in enumerate(rr):
        for b, c in enumerate(cc):
            inside[a, b] = bool(region[r, c])
    quads = []
    for a in range(len(rr) - 1):
        for b in range(len(cc) - 1):
            if inside[a, b] and inside[a, b + 1] and inside[a + 1, b + 1] and inside[a + 1, b]:
                quads.append((a, b))
    if not quads:
        return None
    verts, edge_flag = [], []
    front, back = {}, {}

    def vert(a, b):
        key = (a, b)
        if key in front:
            return
        r, c = rr[a], cc[b]
        d_m = float(edt[r, c]) * px_m
        shared = float(edt[r, c]) <= s * 1.0
        if shared:
            hh = 0.0
        else:
            hh = min(np.sqrt(max(2.0 * cap * d_m - d_m * d_m, 0.0)), d_m * 1.1, cap)
        x = (c - x0_px) * px_m
        z = (1.0 - r / float(h)) * h_m + z_shift
        front[key] = len(verts)
        verts.append([x, -hh, z])
        if shared or front_only:
            back[key] = front[key]
        else:
            back[key] = len(verts)
            verts.append([x, hh, z])
        edge_flag.append(shared)

    for a, b in quads:
        for da in (0, 1):
            for db in (0, 1):
                vert(a + da, b + db)
    faces = []
    count = {}
    for a, b in quads:
        A, B, C, D = (a, b), (a, b + 1), (a + 1, b + 1), (a + 1, b)
        # seen from the audience (-y) the picture reads left to right, top to bottom: counter-clockwise needs D, C, B, A
        f = [front[D], front[C], front[B], front[A]]
        faces.append(f)
        if not front_only:
            g = [back[A], back[B], back[C], back[D]]
            g2 = list(dict.fromkeys(g))
            if len(g2) >= 3 and set(g2) != set(f):
                faces.append(g2)
        for e in ((A, B), (B, C), (C, D), (D, A)):
            k = tuple(sorted(e))
            count[k] = count.get(k, 0) + 1
    if not front_only:
        # walls where a fragment ends but the body goes on (cut edges)
        for (p, q), n in count.items():
            if n != 1:
                continue
            if front[p] == back[p] and front[q] == back[q]:
                continue
            f = [front[p], front[q], back[q], back[p]]
            f = list(dict.fromkeys(f))
            if len(f) >= 3:
                faces.append(f)
    mesh = {"verts": [[round(float(c), 3) for c in v] for v in verts], "faces": faces, "fmat": [0] * len(faces),
            "mats": ["#d8d4cc"],
            # texture coordinates are computed from the vertex position: u = (x + ox) / w, v = (z + oz) / h
            "uvproj": [round(x0_px * px_m, 4), round(-z_shift, 4), round(w_m, 4), round(h_m, 4)]}
    return mesh


def translate(mesh, dx, dy, dz):
    out = dict(mesh)
    out["verts"] = [[round(v[0] + dx, 3), round(v[1] + dy, 3), round(v[2] + dz, 3)] for v in mesh["verts"]]
    if mesh.get("uvproj"):
        ox, oz, w, h = mesh["uvproj"]
        out["uvproj"] = [round(ox - dx, 4), round(oz - dz, 4), w, h]
    return out


def heightfield(grid, w_m, h_m, amp=0.8, mat="#d8d4cc"):
    """
    A sheet that bulges towards the audience where the depth map says "near".
    grid: rows x cols numbers, 1 = near and 0 = far (row 0 is the top of the picture). The picture is projected from the front.
    """
    g = np.asarray(grid, dtype=float)
    rws, cls = g.shape
    g = (g - g.min()) / max(float(g.max() - g.min()), 1e-6)
    verts = []
    for a in range(rws):
        for b in range(cls):
            verts.append([round((b / (cls - 1.0) - 0.5) * w_m, 3), round(-amp * g[a, b], 3), round((1.0 - a / (rws - 1.0)) * h_m, 3)])
    faces = []
    for a in range(rws - 1):
        for b in range(cls - 1):
            i = a * cls + b
            faces.append([i + cls, i + cls + 1, i + 1, i])
    return {"verts": verts, "faces": faces, "fmat": [0] * len(faces), "mats": [mat],
            "uvproj": [round(w_m / 2.0, 4), 0.0, round(w_m, 4), round(h_m, 4)]}
