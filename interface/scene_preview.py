"""
A quick 3D picture of the stage at time t (set pieces, mannequins in their pose, light pools, camera).
It uses the same spec and baked motion that go to Blender, so it shows what the geometry and the choreography are
without opening Blender. Matplotlib only.
"""
import math

import numpy as np

import scene_spec as ss

HIPS_Z = 0.9


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _polys(mesh, R, off):
    v = np.array(mesh["verts"]) @ R.T + off
    return [(v[f], mesh["mats"][mi]) for f, mi in zip(mesh["faces"], mesh["fmat"])]


def _tex_hex(tex, uv):
    h, w = tex.shape[:2]
    u = sum(p[0] for p in uv) / len(uv)
    v = sum(p[1] for p in uv) / len(uv)
    r, g, b = tex[min(h - 1, max(0, int((1 - v) * (h - 1)))), min(w - 1, max(0, int(u * (w - 1))))][:3]
    return "#%02x%02x%02x" % (int(r), int(g), int(b))


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rig_polys(fig, motion, i, tex=None):
    x, y, z = motion["x"][i], motion["y"][i], motion["z"][i]
    Rr = _rz(motion["yaw"][i])
    root = np.array([x, y, z])
    rig = motion.get("rig") or {}
    world = {"root": (np.eye(3), np.zeros(3))}
    out = []
    for p in fig["parts"]:
        PR, PO = world[p["parent"]]
        piv = np.array(p["pivot"], float)
        origin = PO + PR @ piv
        a = rig.get(p["name"])
        R = PR @ ((_ry(a["y"][i]) @ _rx(a["x"][i])) if a else np.eye(3))
        world[p["name"]] = (R, origin)
        verts = (np.array(p["mesh"]["verts"], float) @ R.T + origin) @ Rr.T + root
        for f, mi in zip(p["mesh"]["faces"], p["mesh"]["fmat"]):
            out.append((verts[f], p["mesh"]["mats"][mi]))
    return out


def figure_polys(fig, motion, i, tex=None):
    if fig.get("rig") and motion.get("rig"):
        return _rig_polys(fig, motion, i, tex)
    x, y, z = motion["x"][i], motion["y"][i], motion["z"][i]
    Rr = _rz(motion["yaw"][i])
    root = np.array([x, y, z])
    out = []
    for p in fig["parts"]:
        piv = np.array(p["pivot"], float)
        R = np.eye(3)
        if p["name"] in ("legL", "legR", "armL", "armR"):
            R = _rx(motion[p["name"]][i])
        local_off = piv + (np.array([0, 0, HIPS_Z]) if p["parent"] == "hips" else 0)
        verts = np.array(p["mesh"]["verts"]) @ R.T + local_off
        world = verts @ Rr.T + root
        uvs = p["mesh"].get("uv") if tex is not None else None
        up = p["mesh"].get("uvproj") if tex is not None else None
        mv = np.array(p["mesh"]["verts"], float)
        for k, (f, mi) in enumerate(zip(p["mesh"]["faces"], p["mesh"]["fmat"])):
            if up and not uvs:
                ox, oz, uw, uh = up
                uvk = [[(mv[i][0] + ox) / uw, (mv[i][2] + oz) / uh] for i in f]
                out.append((world[f], _tex_hex(tex, uvk)))
            else:
                out.append((world[f], _tex_hex(tex, uvs[k]) if uvs else p["mesh"]["mats"][mi]))
    return out


def _shade(hex_colour, normal, light=(0.35, -0.55, 0.75)):
    c = np.array([int(hex_colour[k:k + 2], 16) for k in (1, 3, 5)]) / 255.0
    n = np.linalg.norm(normal)
    lam = 0.45 + 0.55 * max(0.0, float(np.dot(normal / n, light / np.linalg.norm(light)))) if n > 1e-9 else 0.7
    return tuple(np.clip(c * lam, 0, 1))


def preview_png(spec, t, path, elev=24, azim=-62, size=(8.6, 6.2), dpi=110, focus=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    stage = spec["stage"]
    W, D, H = stage["width"], stage["depth"], stage["height"]
    fig = plt.figure(figsize=size)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#10131a")
    fig.patch.set_facecolor("#10131a")
    polys, cols = [], []

    def add(poly, hex_colour):
        e1, e2 = poly[1] - poly[0], poly[2] - poly[0]
        polys.append(poly)
        cols.append(_shade(hex_colour, np.cross(e1, e2)))

    floor = np.array([[-W / 2, 0, 0], [W / 2, 0, 0], [W / 2, D, 0], [-W / 2, D, 0]])
    polys.append(floor); cols.append((0.09, 0.1, 0.12))
    cur_scene = ss.scene_index_at(spec, t)
    for f in spec.get("set", []):
        if f.get("scene", 0) != cur_scene:
            continue
        if f.get("mesh"):
            for poly, hx in _polys(f["mesh"], np.eye(3), np.array([f["x"], f["y"], f["z"]])):
                add(poly, hx)
        else:
            x0, x1 = f["x"] - f["w"] / 2, f["x"] + f["w"] / 2
            z0, z1 = f["z"], f["z"] + f["h"]
            polys.append(np.array([[x0, f["y"], z0], [x1, f["y"], z0], [x1, f["y"], z1], [x0, f["y"], z1]]))
            cols.append(_shade(f["color"], np.array([0, -1, 0.2])))
    mo = spec.get("motion")
    if mo:
        i = int(min(max(round(t * mo["hz"]), 0), mo["n"] - 1))
        for c, mc in zip(spec.get("costumes", []), mo["chars"]):
            tex = None
            if c["figure"].get("texture"):
                try:
                    from PIL import Image
                    tex = np.asarray(Image.open(c["figure"]["texture"]).convert("RGB"))
                except Exception:
                    tex = None
            for poly, hx in figure_polys(c["figure"], mc, i, tex):
                add(poly, hx)
    # painter's order: far polygons first (view direction from azim/elev)
    az, el = math.radians(azim), math.radians(elev)
    view = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    order = np.argsort([float(np.mean(p, axis=0) @ view) for p in polys])
    coll = Poly3DCollection([polys[k] for k in order], facecolors=[cols[k] for k in order], edgecolors=(0, 0, 0, 0.25), linewidths=0.2)
    ax.add_collection3d(coll)
    states = ss.state_at(spec, t)
    for s in states:
        if s["on"] and s["power"] > 0.05:
            a = np.linspace(0, 2 * np.pi, 40)
            r = s["pool"]
            ax.plot(s["target"][0] + r * np.cos(a), s["target"][1] + r * np.sin(a), np.full(40, 0.02), color=s["color"], lw=1.4)
    if mo:
        i = int(min(max(round(t * mo["hz"]), 0), mo["n"] - 1))
        cp, ct = mo["camera"]["pos"][i], mo["camera"]["target"][i]
        ax.plot([cp[0], ct[0]], [cp[1], ct[1]], [cp[2], ct[2]], color="#ffd24d", lw=1.2)
        ax.scatter([cp[0]], [cp[1]], [cp[2]], color="#ffd24d", s=26)
    ax.set_xlim(-W / 2 - 1, W / 2 + 1); ax.set_ylim(-3, D + 0.5); ax.set_zlim(0, min(H, 5.0))
    ax.set_box_aspect((W + 2, D + 3.5, min(H, 5.0)))
    if focus:
        fx, fy, span = focus
        ax.set_xlim(fx - span, fx + span); ax.set_ylim(fy - span, fy + span); ax.set_zlim(0, span * 2)
        ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_position([-0.12, -0.12, 1.24, 1.24])
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return path


def audience_png(spec, t, path, size=(1000, 625), focus_cam=True):
    """
    The stage as the audience (the camera) sees it, with the pictures of the set: every fragment is its own textured plane at its
    own depth, the dancers are drawn in between. A painter's algorithm in plain PIL, so it needs no Blender and no matplotlib.
    """
    from PIL import Image, ImageDraw
    W, H = size
    cam = spec["camera"]
    mo = spec.get("motion")
    pos, tgt = np.array(cam["position"], float), np.array(cam["target"], float)
    if mo and focus_cam:
        i = int(min(max(round(t * mo["hz"]), 0), mo["n"] - 1))
        pos, tgt = np.array(mo["camera"]["pos"][i], float), np.array(mo["camera"]["target"][i], float)
    fwd = tgt - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= max(np.linalg.norm(right), 1e-9)
    up = np.cross(right, fwd)
    F = float(cam.get("lens", 32.0)) / 36.0 * W

    def proj(p):
        v = np.asarray(p, float) - pos
        z = max(float(v @ fwd), 0.05)
        return (W / 2 + F * float(v @ right) / z, H / 2 - F * float(v @ up) / z), z

    canvas = Image.new("RGBA", (W, H), (16, 19, 26, 255))
    d0 = ImageDraw.Draw(canvas)
    stage = spec["stage"]
    fl = [proj(p)[0] for p in ([-stage["width"] / 2, 0, 0], [stage["width"] / 2, 0, 0], [stage["width"] / 2, stage["depth"], 0], [-stage["width"] / 2, stage["depth"], 0])]
    d0.polygon(fl, fill=(26, 29, 36, 255))
    items = []
    cur_scene = ss.scene_index_at(spec, t)
    for f in spec.get("set", []):
        if f.get("scene", 0) == cur_scene:
            items.append((f["y"], "set", f))
    if mo:
        i = int(min(max(round(t * mo["hz"]), 0), mo["n"] - 1))
        for c, mc in zip(spec.get("costumes", []), mo["chars"]):
            items.append((mc["y"][i], "dancer", (c, mc, i)))
    items.sort(key=lambda it: -it[0])
    for _, kind, obj in items:
        if kind == "set":
            f = obj
            try:
                tex = Image.open(f["texture"]).convert("RGBA")
            except Exception:
                tex = Image.new("RGBA", (8, 8), tuple(int(f["color"].lstrip("#")[k:k + 2], 16) for k in (0, 2, 4)) + (255,))
            x0, x1, z0, z1, y = f["x"] - f["w"] / 2, f["x"] + f["w"] / 2, f["z"], f["z"] + f["h"], f["y"]
            q = [proj((x0, y, z1))[0], proj((x1, y, z1))[0], proj((x1, y, z0))[0], proj((x0, y, z0))[0]]
            bx0, by0 = int(math.floor(min(p[0] for p in q))), int(math.floor(min(p[1] for p in q)))
            bx1, by1 = int(math.ceil(max(p[0] for p in q))), int(math.ceil(max(p[1] for p in q)))
            if bx1 <= 0 or by1 <= 0 or bx0 >= W or by0 >= H or bx1 - bx0 < 1 or by1 - by0 < 1 or (bx1 - bx0) * (by1 - by0) > 4 * W * H:
                continue
            qo = [(p[0] - bx0, p[1] - by0) for p in q]
            tw, th = tex.size
            qi = [(0, 0), (tw, 0), (tw, th), (0, th)]
            A, bvec = [], []
            for (xo, yo), (xi, yi) in zip(qo, qi):
                A.append([xo, yo, 1, 0, 0, 0, -xi * xo, -xi * yo]); bvec.append(xi)
                A.append([0, 0, 0, xo, yo, 1, -yi * xo, -yi * yo]); bvec.append(yi)
            try:
                co = np.linalg.solve(np.array(A, float), np.array(bvec, float))
            except np.linalg.LinAlgError:
                continue
            warped = tex.transform((bx1 - bx0, by1 - by0), Image.PERSPECTIVE, tuple(co), Image.BILINEAR)
            canvas.alpha_composite(warped, (bx0, by0)) if (bx0 >= 0 and by0 >= 0 and bx1 <= W and by1 <= H) else canvas.paste(warped, (bx0, by0), warped)
        else:
            c, mc, i = obj
            polys = []
            for poly, hx in figure_polys(c["figure"], mc, i, None):
                col = _shade(hx, np.cross(poly[1] - poly[0], poly[2] - poly[0]))
                pts = [proj(p) for p in poly]
                polys.append((float(np.mean([z for _, z in pts])), [p for p, _ in pts], col))
            dr = ImageDraw.Draw(canvas)
            for _, pts, col in sorted(polys, key=lambda a: -a[0]):
                dr.polygon(pts, fill=tuple(int(255 * v) for v in col[:3]) + (255,))
    canvas.convert("RGB").save(path)
    return path
