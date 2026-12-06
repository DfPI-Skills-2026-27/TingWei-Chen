"""
Translation method: pictures (lighting reads) + a sound  ->  a lighting score for a virtual stage.

Reading rule
  A picture is read as a stage seen from the audience. Each bright source found in the
  picture becomes a pool of light on the stage floor:
    picture x      -> stage x (left / right)
    picture height -> stage depth (bottom of the picture = downstage, top = upstage)
    source colour  -> gel colour,  source size -> pool size / beam angle,  source power -> intensity
  Eight fixed instruments hang on three bars (front of house, mid, back). Each picture is a cue:
  the instruments re-aim, re-colour and re-dim to the new picture over the fade time.
  The sound then plays the lights: loudness dims them up and down, onsets add flashes,
  a bright spectrum cools the colour of the key lights a little.

Coordinates (Blender convention): x = right, y = away from the audience, z = up. Metres.
"""
import math

import numpy as np

import geometry as geo
import mannequin

DEFAULT_STAGE = {"width": 12.0, "depth": 8.0, "height": 7.0, "rig_height": 6.5}
BARS = {"foh": -2.5, "mid": 3.0, "back": 6.8}
INSTRUMENTS = [("foh", -4.5), ("foh", -1.5), ("foh", 1.5), ("foh", 4.5),
               ("mid", -3.0), ("mid", 3.0), ("back", -2.5), ("back", 2.5)]
DEFAULT_OPTIONS = {"seconds": 30.0, "fps": 24, "reactivity": 0.8, "haze": 0.35,
                   "include_set": True, "max_power_w": 2500.0, "tint_with_sound": True,
                   "dance": True, "wrap_texture": True, "solid_set": False, "fill_wall": True, "cloth": False, "path": None, "paths": None, "followspot": True, "use_3d": True, "dancers_front": True, "curtain": True, "intro": 4.0, "outro": 6.0, "camera_mode": "wide", "camera_subject": 0, "follow_light": True}


def _lerp(a, b, t):
    return a + (b - a) * t


def _lerp_list(a, b, t):
    return [_lerp(x, y, t) for x, y in zip(a, b)]


def hex_to_rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def instrument_positions(stage):
    rig = stage["rig_height"]
    return [{"index": i, "bar": bar, "position": [x, BARS[bar], rig]} for i, (bar, x) in enumerate(INSTRUMENTS)]


def _preferred_bar(direction):
    if direction in ("top", "upper-left", "upper-right"):
        return "back"
    if direction in ("bottom", "lower-left", "lower-right"):
        return "foh"
    return "mid"


def lights_for_item(item):
    """Detected sources, or one soft wash in the dominant colour when the picture has none."""
    lighting = item.get("lighting") or {}
    lights = list(lighting.get("lights") or [])
    if lights:
        return lights, False
    pal = lighting.get("palette") or ["#BFC3B8"]
    colour = hex_to_rgb(pal[0])
    m = max(colour) or 1.0
    colour = [c / m for c in colour]
    power = float(min(1.0, max(0.25, lighting.get("brightness", 0.4))))
    return [{"x": 0.5, "y": 0.55, "r": 0.2, "color": colour, "power": power}], True


def _state_for_light(light, inst, stage):
    x = (light["x"] - 0.5) * stage["width"]
    y = stage["depth"] * (1.0 - light["y"])
    pool = float(np.clip(light["r"] * stage["width"] * 2.2, 0.7, 3.0))
    px, py, pz = inst["position"]
    dist = math.sqrt((px - x) ** 2 + (py - y) ** 2 + pz ** 2)
    beam = float(np.clip(math.degrees(2 * math.atan(pool / max(dist, 0.5))), 8.0, 70.0))
    return {"on": True, "target": [x, y, 0.0], "color": [float(c) for c in light["color"]],
            "power": float(np.clip(light["power"], 0.0, 1.0)), "pool": pool, "beam_deg": beam}


def assign_lights(lights, direction, stage, previous=None):
    """Greedy match of sources to instruments: nearest in x, favouring the bar that fits the picture."""
    insts = instrument_positions(stage)
    pref = _preferred_bar(direction)
    free = set(range(len(insts)))
    chosen = {}
    for light in sorted(lights, key=lambda l: -l["power"]):
        if not free:
            break
        tx = (light["x"] - 0.5) * stage["width"]
        best = min(free, key=lambda i: abs(insts[i]["position"][0] - tx) + (0.0 if insts[i]["bar"] == pref else 2.5))
        free.discard(best)
        chosen[best] = _state_for_light(light, insts[best], stage)
    states = []
    for i, inst in enumerate(insts):
        if i in chosen:
            states.append(chosen[i])
        else:   # unused instrument: keep its last aim and colour, switch it off
            base = previous[i] if previous else {"target": [inst["position"][0], 3.5, 0.0],
                                                 "color": [1.0, 0.9, 0.75], "pool": 1.2, "beam_deg": 30.0}
            states.append({"on": False, "target": list(base["target"]), "color": list(base["color"]),
                           "power": 0.0, "pool": base["pool"], "beam_deg": base["beam_deg"]})
    return states


def timeline(seconds, opt):
    """
    The show: the curtain stays shut for a second, opens (the music starts with it) and the dancers begin when it is open.
    At the end the music fades out and then the curtain closes. Returns None when the curtain is switched off.
    """
    if not opt.get("curtain", True) or str(opt.get("dressing", "none")) == "none":      # no theatre, no curtain: nothing opens, the show starts at once
        return None
    T = float(seconds)
    intro = float(np.clip(opt.get("intro", 4.0), 2.0, max(2.0, 0.35 * T)))
    outro = float(np.clip(opt.get("outro", 6.0), 3.0, max(3.0, 0.4 * T)))
    fade_end = T - outro + 3.0 if outro >= 4.0 else T - 1.0
    fade_end = float(min(max(fade_end, intro + 2.0), T - 0.8))
    fade_start = float(max(intro, T - outro))
    return {"open_start": 1.0, "open_end": intro, "music_start": 1.0, "fade_start": fade_start, "fade_end": fade_end,
            "close_start": fade_end, "close_end": float(T - 0.3), "motion_start": intro, "motion_end": fade_end}


def sound_block(sound_item, curve, seconds, tl=None):
    if sound_item and curve and tl:
        off = tl["music_start"]
        hz = float(curve.get("hz", 4))
        k = int(round(off * hz))
        n = int(min(len(curve["rms"]), max(0.0, (seconds - off)) * hz + 1))
        fa, fb = tl["fade_start"], tl["fade_end"]
        gain = lambda i: 1.0 if (i / hz + off) <= fa else float(np.clip(1.0 - ((i / hz + off) - fa) / max(fb - fa, 1e-6), 0.0, 1.0))
        rms = [0.0] * k + [float(v) * gain(i) for i, v in enumerate(curve["rms"][:n])]
        cen = [0.5] * k + [float(v) for v in curve.get("centroid", [0.5] * n)[:n]]
        return {"uid": sound_item["uid"], "title": sound_item.get("title", ""), "hz": hz, "duration": float(curve.get("duration", n / hz)),
                "rms": rms, "centroid": cen, "onsets": [float(t) + off for t in curve.get("onsets", []) if t + off <= seconds], "offset": float(off)}
    return _sound_block_plain(sound_item, curve, seconds)


FADE_OUT = 3.0                                          # seconds: the music fades out over the last seconds of the piece


def _sound_block_plain(sound_item, curve, seconds):
    if not sound_item or not curve:
        return None
    hz = float(curve.get("hz", 4))
    n = int(min(len(curve["rms"]), seconds * hz + 1))
    fa = max(float(seconds) - FADE_OUT, 0.0)
    gain = lambda i: 1.0 if i / hz <= fa else float(np.clip(1.0 - (i / hz - fa) / FADE_OUT, 0.0, 1.0))
    return {"uid": sound_item["uid"], "title": sound_item.get("title", ""), "hz": hz,
            "duration": float(curve.get("duration", n / hz)), "fade_out": {"start": fa, "end": float(seconds)},
            "rms": [float(v) * gain(i) for i, v in enumerate(curve["rms"][:n])],
            "centroid": [float(v) for v in curve.get("centroid", [0.5] * n)[:n]],
            "onsets": [float(t) for t in curve.get("onsets", []) if t <= seconds - 0.5]}


def build_scene(items, cues, sound_item=None, curve=None, options=None, pieces=None, title="Stage score",
                set_item=None, costumes=None, extra_scenes=None):
    """
    items:  dict uid -> atlas item (images with a 'lighting' block)
    cues:   list of {"uid", "time", "fade"} in seconds
    pieces: optional list of set pieces cut from a hand-drawn design (set_extract.build_set)
    set_item: the atlas item the pieces came from (its colours and brightness tint the light)
    costumes: optional list of costume cut-outs with "side" and "depth" (design_tools.costume_cutout)
    """
    opt = {**DEFAULT_OPTIONS, **(options or {})}
    stage = {**DEFAULT_STAGE, **(opt.get("stage") or {})}
    cues = sorted(cues, key=lambda c: float(c.get("time", 0)))
    if not cues:
        raise ValueError("Add at least one picture as a cue.")
    last_end = max(float(c.get("time", 0)) + float(c.get("fade", 2)) for c in cues) + 2.0
    seconds = float(max(opt["seconds"], last_end))
    if sound_item and curve:
        seconds = float(max(min(seconds, float(curve.get("duration", seconds))), last_end))

    out, previous = [], None
    for c in cues:
        item = items[c["uid"]]
        lights, fallback = lights_for_item(item)
        direction = (item.get("lighting") or {}).get("direction", "centre")
        states = assign_lights(lights, direction, stage, previous)
        previous = states
        out.append({"uid": item["uid"], "label": item.get("title", item["uid"]), "time": float(c.get("time", 0)),
                    "fade": float(max(c.get("fade", 2), 0.0)), "fallback_wash": fallback, "instruments": states})

    ambient = 0.012 + 0.05 * float((items[cues[0]["uid"]].get("lighting") or {}).get("brightness", 0.2))
    spec = {"version": 1, "title": title, "stage": stage,
            "instruments": instrument_positions(stage), "cues": out,
            "world": {"ambient": float(min(ambient, 0.05)), "haze": float(opt["haze"]), "look": str(opt.get("look", "cinematic")), "dressing": str(opt.get("dressing", "none")), "human_model": str((opt.get("human_models") or [opt.get("human_model") or ""])[0] or "")},
            "animation": {"fps": int(opt["fps"]), "seconds": seconds, "reactivity": float(opt["reactivity"]),
                          "max_power_w": float(opt["max_power_w"]), "tint_with_sound": bool(opt["tint_with_sound"])},
            "camera": {"position": [0.0, -9.5, 1.7], "target": [0.0, 3.5, 2.4], "lens": 32.0},
            "sound": None, "set": []}
    spec["timeline"] = timeline(seconds, opt)
    spec["cloth"] = bool(opt.get("cloth", False))
    spec["followspot"] = bool(opt.get("followspot", True))
    spec["sound"] = sound_block(sound_item, curve, seconds, spec["timeline"])
    spec["set"] = set_from_drawing(pieces, stage, bool(opt.get("solid_set", False)), bool(opt.get("fill_wall", True))) if (opt["include_set"] and pieces) else []
    spec["path_info"] = None
    plist = [p_ for p_ in (opt.get("paths") if opt.get("paths") is not None else [opt.get("path")]) if p_ and len(p_) >= 2]
    if plist and spec["set"]:
        n_mv = n_dr = 0
        for p_ in plist:                                        # the set keeps clear of every path
            spec["set"], a_, b_ = clear_path(spec["set"], p_, stage)
            n_mv, n_dr = n_mv + a_, n_dr + b_
        spec["path_info"] = {"points": sum(len(p_) for p_ in plist), "paths": len(plist), "moved": n_mv, "dropped": n_dr}
    for f in spec["set"]:
        f["scene"] = 0
    if extra_scenes and opt["include_set"]:
        spec["scenes"] = [{"start": 0.0}]
        for k, sc in enumerate(extra_scenes, 1):
            flats = set_from_drawing(sc["pieces"], stage, bool(opt.get("solid_set", False)), bool(opt.get("fill_wall", True)))
            for p_ in plist:
                flats = clear_path(flats, p_, stage)[0]
            for f in flats:
                f["id"], f["scene"] = f"s{k}_{f['id']}", k
            spec["set"] += flats
            spec["scenes"].append({"start": float(min(max(sc["start"], 1.0), seconds - 1.0)), "uid": sc.get("uid")})
    spec["costumes"] = place_costumes(costumes or [], stage, bool(opt.get("wrap_texture", True)), opt.get("video_paths") or [], bool(opt.get("dancer", True)), list(opt.get("human_models") or ([opt["human_model"]] if opt.get("human_model") else [])))
    spec["context"] = apply_context(spec, set_item)
    spec["animation"]["follow_light"] = bool(opt.get("follow_light", True))
    import choreo
    spec["motion"] = choreo.bake(spec, opt)
    spec["camera_mode"] = opt.get("camera_mode", "wide") if spec["costumes"] else "wide"
    if opt.get("camera_mode", "wide") != "wide" and not spec["costumes"]:
        spec["context"]["camera_note"] = "Camera follow and first-person need at least one costume on stage; the wide shot is used."
    return spec


# ----- set and costumes -----
def _mix(a, b, t):
    return [float(x + (y - x) * t) for x, y in zip(a, b)]


def _norm_colour(hex_colour):
    c = hex_to_rgb(hex_colour)
    m = max(c) or 1.0
    return [v / m for v in c]


def _profile_rings(profile, height, width, depth_ratio=0.9):
    """Rings for a lathe from a drawing profile [[t, width_fraction, hex], ...] (t=0 bottom)."""
    mats, rings = [], []
    for t, wf, hx in profile:
        if hx not in mats:
            mats.append(hx)
        rx = float(max(wf * width / 2.0, 0.04))
        rings.append((float(t * height), rx, rx * depth_ratio, mats.index(hx)))
    return rings, mats


def _fragments(pieces, stage, cam=(0.0, -9.5, 1.7), layers=7, fill=True, geo=False):
    """
    The design is cut into fragments and each fragment is a flat picture of its own piece. No 3D shapes are made.
    Fragments are sorted by how far they are (depth map, or lower in the picture = nearer) and stand on `layers` planes between the
    front of the stage and the backdrop. A fragment on a nearer plane is made smaller by the same ratio as the distance to the
    camera, so from the audience the design looks exactly like the drawing, while the dancers can walk between the planes.
    """
    Hs, Ws = stage["height"] * 0.93, stage["width"] * 0.99
    if not fill:                                        # keep the proportions of the drawing (then it may not reach the side walls)
        asp = float(pieces[0].get("img_aspect", Ws / Hs)) if pieces else 1.0
        if asp * Hs > Ws:
            Hs = Ws / asp
        else:
            Ws = asp * Hs
    back_y = stage["depth"] - 0.3
    front_y, last_y = 2.5, back_y - 0.8
    cam_y, cam_z = cam[1], cam[2]
    ref = back_y - cam_y
    items = []
    for p in pieces:
        x0, y0, x1, y1 = p["bbox"]
        items.append((p, x0, y0, x1, y1))
    flats = []
    body = [it for it in items if it[0]["role"] != "backdrop"]
    # far-ness: depth map value (1 = far) with the position in the picture as the tie-break
    order = sorted(range(len(body)), key=lambda i: (-(float(body[i][0].get("depth", 0.5)) * 0.65 + (1.0 - body[i][4]) * 0.35), -(1.0 - body[i][4])))
    layer_of = {}
    for rank, i in enumerate(order):
        layer_of[i] = int(rank * layers / max(len(body), 1))         # 0 = farthest
    for p, x0, y0, x1, y1 in items:
        role = p["role"]
        if role == "backdrop":
            bx0, by0, bx1, by1 = p["bbox"]
            bw, bxc = float(max((bx1 - bx0) * Ws, 0.5)), float(((bx0 + bx1) / 2.0 - 0.5) * Ws)
            bz, bh = float((1.0 - by1) * Hs), float(max((by1 - by0) * Hs, 0.5))
            if fill:                                                            # the back picture covers the whole back wall: both side walls, the floor and the top
                bw, bxc, bz, bh = float(stage["width"]) + 0.16, 0.0, 0.0, float(stage["height"])
            ucrop = None
            if fill:                                                            # keep the proportions: the picture is scaled until it covers the wall, what sticks out is cut off
                asp = float(p.get("aspect") or ((bx1 - bx0) / max(by1 - by0, 1e-6) * float(p.get("img_aspect", 1.0))))
                wall_asp = bw / max(bh, 1e-6)
                if asp > wall_asp:                                              # picture is wider than the wall: cut the sides
                    k_ = wall_asp / asp
                    ucrop = [0.5 - k_ / 2.0, 0.0, 0.5 + k_ / 2.0, 1.0]
                else:                                                           # picture is taller than the wall: cut the top and the bottom
                    k_ = asp / wall_asp
                    ucrop = [0.0, 0.5 - k_ / 2.0, 1.0, 0.5 + k_ / 2.0]
            flats.append({"id": p["id"], "role": role, "x": bxc, "y": back_y, "z": bz, "uvcrop": ucrop,
                          "w": bw, "h": bh,
                          "thick": 0.02, "color": p["color"], "texture": p.get("texture"), "layer": 0})
            continue
    seen = {}
    for i, (p, x0, y0, x1, y1) in enumerate(body):
        lay = layer_of[i]
        k = seen.get(lay, 0)
        seen[lay] = k + 1
        frac = lay / float(max(layers - 1, 1))                                  # 0 far .. 1 near
        y = last_y - (last_y - front_y) * frac + 0.035 * k                       # small steps inside one plane, no z-fighting
        s = (y - cam_y) / ref
        # place on the drawing's plane (the backdrop), then bring it to its own plane along the line to the camera
        cx_ref = ((x0 + x1) / 2.0 - 0.5) * Ws
        w_ref = (x1 - x0) * Ws
        h_ref = (y1 - y0) * Hs
        top_ref = (1.0 - y0) * Hs
        bot_ref = (1.0 - y1) * Hs
        top = cam_z + (top_ref - cam_z) * s
        bot = cam_z + (bot_ref - cam_z) * s                                         # exact projection: the drawing is kept from the audience
        h = max(top - bot, 0.15)
        wd = float(max(w_ref * s, 0.08))
        zb, hh = float(bot), float(h)
        if p["role"] not in ("hanging", "scenery") and bot > 0.06 and h >= 1.5 * wd:
            # a tall narrow piece (a column) stands on the floor: its own picture is stretched down to the floor, no extra shapes are added
            zb, hh = 0.0, float(bot + h)
        flat = {"id": p["id"], "role": p["role"], "x": float(cx_ref * s), "y": float(y), "z": zb, "w": wd,
                "h": hh, "thick": 0.02, "color": p["color"], "texture": p.get("texture"), "layer": int(lay)}
        if geo and p["role"] in ("sculpture", "column", "platform", "stairs"):
            # 3D mode: the shape in the preview becomes a solid form (an ellipsoid, a box, steps) in the colour of the piece
            role = p["role"]
            if role in ("platform", "stairs") and bot > 0.06:
                flat["z"], flat["h"] = 0.0, float(bot + h)                       # a platform or a stair stands on the floor
            if role == "sculpture":
                flat["geo"] = {"kind": "ellipsoid", "d": float(np.clip(min(wd, hh) * 0.9, 0.3, 1.6))}
            elif role == "column":
                flat["geo"] = {"kind": "box", "d": float(np.clip(wd, 0.2, 0.7))}
            elif role == "platform":
                flat["geo"] = {"kind": "box", "d": float(np.clip(wd * 0.6, 0.4, 1.5))}
            else:
                n_st = int(np.clip(p.get("steps") or 5, 2, 10))
                flat["geo"] = {"kind": "steps", "n": n_st, "d": 0.4}
            flat["texture"] = None
        flats.append(flat)
    return flats


def footprint(f):
    """The floor area a set piece takes: (x0, x1, y0, y1) in metres."""
    g = f.get("geo")
    x0, x1 = f["x"] - f["w"] / 2.0, f["x"] + f["w"] / 2.0
    if not g:
        return x0, x1, f["y"] - 0.1, f["y"] + 0.1
    if g["kind"] == "steps":
        return x0, x1, f["y"] - (g["n"] - 1) * g["d"], f["y"] + g["d"]
    return x0, x1, f["y"], f["y"] + g["d"]


def clear_path(flats, path, stage, clearance=0.9):
    """Set pieces that stand on the dancers' path are slid sideways until the path is free (dropped when there is no room).
    Returns (flats, moved, dropped)."""
    pts = []
    raw = [(float(q[0]), float(q[1])) for q in (path or []) if len(q) >= 2]
    for a, b in zip(raw[:-1], raw[1:]):
        n = max(int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1), 1)
        pts += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
    if not pts:
        return flats, 0, 0
    P = np.array(pts)

    def dist(x0, x1, y0, y1):
        dx = np.maximum(np.maximum(x0 - P[:, 0], 0.0), P[:, 0] - x1)
        dy = np.maximum(np.maximum(y0 - P[:, 1], 0.0), P[:, 1] - y1)
        return float(np.sqrt(dx * dx + dy * dy).min())

    half = stage["width"] / 2.0
    out, moved, dropped = [], 0, 0
    for f in flats:
        if f["role"] == "backdrop" or f["z"] > 2.3:                 # the back wall and things hanging above the heads are not in the way
            out.append(f)
            continue
        x0, x1, y0, y1 = footprint(f)
        if dist(x0, x1, y0, y1) >= clearance:
            out.append(f)
            continue
        found = None
        for j in range(1, 80):
            for sgn in (1, -1):
                dxs = sgn * 0.2 * j
                if x0 + dxs >= -half and x1 + dxs <= half and dist(x0 + dxs, x1 + dxs, y0, y1) >= clearance:
                    found = dxs
                    break
            if found is not None:
                break
        if found is None:
            dropped += 1
            continue
        out.append(dict(f, x=f["x"] + found))
        moved += 1
    return out, moved, dropped


def set_from_drawing(pieces, stage, solid=True, fill=True):
    """
    Pieces read from a hand-drawn design become 3D. Stairs are stacked boxes, platforms are boxes, columns and
    sculptures are revolved from the silhouette profile. Wings, backdrop, hanging and scenery stay textured
    cut-outs standing at their estimated depth.
    """
    return _fragments(pieces, stage, fill=fill, geo=solid)
    Hs, Ws = stage["height"] * 0.9, stage["width"] * 0.95
    back_y, front_y = stage["depth"] - 0.3, 1.6
    flats = []
    for p in pieces:
        x0, y0, x1, y1 = p["bbox"]
        w, h = (x1 - x0) * Ws, (y1 - y0) * Hs
        cx = ((x0 + x1) / 2.0 - 0.5) * Ws
        z0 = 0.0 if y1 > 0.8 else max(0.0, (1.0 - y1) * Hs)
        role = p["role"]
        y = _lerp(back_y - 0.8, front_y, float(np.clip(p.get("depth", 0.5), 0, 1)))
        thick, mesh = 0.12, None
        col = p["color"]
        if role == "backdrop":
            cx, y, w, h, z0, thick = 0.0, back_y, stage["width"], Hs, 0.0, 0.05
        elif role == "platform":
            h, z0, thick = float(np.clip(h, 0.3, 1.2)), 0.0, float(max(0.8, w * 0.12))
            w = float(max(w, 0.6))
            mesh = geo.box(w, thick, h, col, geo.lighten(col, 0.25))
        elif role == "stairs":
            n = int(np.clip(p.get("steps") or 5, 3, 12))
            w = float(np.clip(w, 1.0, stage["width"] * 0.8))
            h = float(np.clip(h, 0.6, 2.4))
            thick = float(np.clip(n * 0.32, 1.0, 3.4))
            z0 = 0.0
            y = float(min(max(y, thick / 2 + 0.6), back_y - thick / 2 - 0.1))
            mesh = geo.stairs(w, thick, h, n, col, geo.lighten(col, 0.25))
        elif role in ("column", "sculpture"):
            prof = p.get("profile")
            if role == "column":
                h = float(np.clip(h, 1.0, stage["height"] * 0.85))
                w = float(np.clip(w, 0.25, 1.1))
                z0 = 0.0
                thick = w
                prof = prof or [[0, 1.0, col], [1, 1.0, col]]
            else:
                h = float(np.clip(h, 0.5, 3.5))
                z0 = 0.0 if y1 > 0.6 else z0
                w = float(np.clip(w, 0.4, 2.5))
                thick = float(np.clip(w * 0.9, 0.3, 1.8))
                prof = prof or [[0, 1.0, col], [0.6, 0.7, col], [1, 0.3, col]]
            rings, mats = _profile_rings(prof, h, w, 0.9)
            if role == "column" and len(rings) >= 4:       # plinth and capital make it read as a column
                rings[0] = (rings[0][0], rings[0][1] * 1.25, rings[0][2] * 1.25, rings[0][3])
                rings[-1] = (rings[-1][0], rings[-1][1] * 1.2, rings[-1][2] * 1.2, rings[-1][3])
            mesh = geo.lathe(rings, 20, True, mats)
        elif role == "wing":
            thick = 0.12
        elif role == "hanging":
            thick = 0.08
        else:
            thick = 0.15
        f = {"id": p["id"], "role": role, "x": float(cx), "y": float(y), "z": float(z0), "w": float(max(w, 0.2)),
             "h": float(max(h, 0.2)), "thick": float(thick), "color": col, "texture": p.get("texture")}
        if mesh is None and solid:
            mesh = _solid_flat(p, role, f, thick)
            if mesh is not None:
                f["solid"] = True
        if mesh is not None:
            f["mesh"] = mesh
            f["steps"] = int(p.get("steps") or 0)
        flats.append(f)
    return flats


def _solid_flat(p, role, f, thick):
    """
    A flat cut-out (backdrop, wing, hanging piece, scenery) becomes a solid: a slab that follows the drawn outline, or
    for the backdrop a sheet bent by the depth map. Returns None when the picture cannot be read (a plain plane is used).
    """
    import relief
    w_m, h_m = f["w"], f["h"]
    try:
        if role == "backdrop":
            grid = p.get("relief_grid")
            if not grid:
                return None
            return relief.heightfield(grid, w_m, h_m, amp=min(1.2, 0.12 * w_m), mat=f["color"])
        from PIL import Image
        with Image.open(p["texture"]) as im:
            alpha = np.asarray(im.convert("RGBA"))[..., 3] > 128
        if alpha.sum() < 200:
            return None
        cap = float(np.clip(0.18 * min(w_m, h_m), 0.04, 0.25))
        mesh = relief.slab(alpha, alpha, w_m, h_m, rows=22, cap=cap)
        if mesh is not None:
            mesh["mats"] = [f["color"]]
        return mesh
    except Exception:
        return None


SIDE_X = {"left": -3.6, "centre": 0.0, "right": 3.6}
DEPTH_Y = {"front": 2.2, "mid": 4.0, "back": 5.8}


def place_costumes(costumes, stage, wrap=True, video_paths=(), dancer=True, human=()):
    human = list(human or [])
    used = {}
    out = []
    for ci, c in enumerate(costumes):
        side, depth = c.get("side", "centre"), c.get("depth", "mid")
        vp = video_paths[ci] if ci < len(video_paths) else None
        k = used.get((side, depth), 0)
        used[(side, depth)] = k + 1
        h = 1.8
        w = float(np.clip(h * c.get("aspect", 0.45), 0.4, 1.8))
        model = c.get("model")
        human_one = human[ci % len(human)] if human else ""
        out.append({"uid": c["uid"], "title": c.get("title", ""), "model": model, "figure": mannequin.dancer_figure(model),
                    "x": float(SIDE_X.get(side, 0.0) + 1.1 * k),
                    "y": float(DEPTH_Y.get(depth, 4.0)), "h": h, "w": w, "texture": c.get("texture"), "aspect": float(c.get("aspect", 0.45)),
                    "color": c.get("color", "#888888"), "palette": c.get("palette", []), "human_model": human_one,
                    "luminance": float(c.get("luminance", 0.4)), "side": side, "depth": depth})
    return out


def apply_context(spec, set_item):
    """The chosen set and costumes change the light (rules are listed in the README and in the interface)."""
    stage = spec["stage"]
    ctx = {"set_tint": None, "back_wash": False, "costume_keys": []}
    lt = (set_item or {}).get("lighting") if set_item else None
    set_col, set_b = None, 0.4
    if lt and spec["set"]:
        pal = lt.get("palette") or []
        if pal:
            set_col = _norm_colour(pal[0])
            wash_col = _norm_colour(pal[1]) if len(pal) > 1 else set_col
        set_b = float(lt.get("brightness", 0.4))
        ctx["set_tint"] = pal[0] if pal else None
    elif spec["set"]:
        set_b = 0.4
    costumes = spec["costumes"]
    for cue in spec["cues"]:
        insts = cue["instruments"]
        live = any(s["on"] and s["power"] > 0.02 for s in insts)
        if set_col is not None:
            scale = float(np.clip(1.15 - 0.4 * set_b, 0.75, 1.2))
            for s in insts:
                if s["on"]:
                    s["color"] = _mix(s["color"], set_col, 0.18)
                    s["power"] = float(min(1.0, s["power"] * scale))
        if spec["set"] and live:
            back_y = stage["depth"] - 0.5
            for i in (6, 7):
                if not insts[i]["on"]:
                    x = spec["instruments"][i]["position"][0] * 0.6
                    col = wash_col if set_col is not None else [1.0, 0.9, 0.75]
                    insts[i] = {"on": True, "target": [x, back_y, stage["height"] * 0.45], "color": [float(c) for c in col],
                                "power": float(0.25 + 0.5 * (1.0 - set_b)), "pool": 2.8, "beam_deg": 45.0}
                    ctx["back_wash"] = True
        if costumes and live:
            foh = [i for i in range(4)]
            for ci, c in enumerate(costumes[:3]):
                best = min(foh, key=lambda i: abs(spec["instruments"][i]["position"][0] - c["x"]))
                foh.remove(best)
                col = _mix([1.0, 0.93, 0.82], _norm_colour(c["color"]), 0.25)
                insts[best] = {"on": True, "target": [c["x"], c["y"], 1.1], "color": col,
                               "power": float(0.45 + 0.45 * (1.0 - c["luminance"])), "pool": 0.9, "beam_deg": 14.0}
                if {"costume": c["uid"], "instrument": best} not in ctx["costume_keys"]:
                    ctx["costume_keys"].append({"costume": c["uid"], "instrument": best})
    if set_col is not None:
        ambient = spec["world"]["ambient"]
        spec["world"]["ambient_color"] = [float(v) for v in set_col]
        spec["world"]["ambient"] = float(min(0.06, ambient * (1.0 + 0.6 * (1.0 - set_b))))
    return ctx


def set_from_pieces(pieces, stage, item):
    """Segments of the first picture become flats: x from the picture, depth from the depth estimate."""
    flats = []
    for i, p in enumerate(pieces):
        cx = (p["bbox"][0] + p["bbox"][2]) / 2.0
        w = (p["bbox"][2] - p["bbox"][0]) * stage["width"]
        h = (p["bbox"][3] - p["bbox"][1]) * stage["height"] * 1.2
        if p.get("kind") == "backdrop":
            flats.append({"id": f"S{i + 1}", "kind": "backdrop", "x": 0.0, "y": stage["depth"] - 0.3,
                          "w": stage["width"], "h": stage["height"] * 0.85, "d": 0.1, "color": p["color"],
                          "image": item.get("file")})
            continue
        depth = float(np.clip(p.get("depth", 0.5), 0.0, 1.0))
        flats.append({"id": f"S{i + 1}", "kind": "flat", "x": float((cx - 0.5) * stage["width"]),
                      "y": float(1.2 + depth * (stage["depth"] - 2.4)), "w": float(max(w, 0.4)),
                      "h": float(np.clip(h, 0.5, stage["height"] * 0.9)), "d": 0.12, "color": p["color"]})
    return flats


# ----- evaluation at a time t (same maths as the browser preview) -----
def state_at(spec, t):
    states = _state_raw(spec, t)
    mo = spec.get("motion")
    if mo and spec["animation"].get("follow_light"):
        i = int(min(max(round(t * mo["hz"]), 0), mo["n"] - 1))
        uids = [c["uid"] for c in mo["chars"]]
        for k in spec["context"].get("costume_keys", []):
            if k["costume"] in uids and states[k["instrument"]]["on"]:
                c = mo["chars"][uids.index(k["costume"])]
                states[k["instrument"]]["target"] = [c["x"][i], c["y"][i], 1.1]
    return states


def _state_raw(spec, t):
    cues = spec["cues"]
    idx = 0
    for i, c in enumerate(cues):
        if c["time"] <= t:
            idx = i
    cur = cues[idx]
    if idx == 0:
        return [dict(s) for s in cur["instruments"]]
    prev = cues[idx - 1]
    a = float(np.clip((t - cur["time"]) / max(cur["fade"], 1e-6), 0.0, 1.0))
    out = []
    for p, q in zip(prev["instruments"], cur["instruments"]):
        out.append({"on": q["on"] or p["on"], "target": _lerp_list(p["target"], q["target"], a),
                    "color": _lerp_list(p["color"], q["color"], a), "power": _lerp(p["power"], q["power"], a),
                    "pool": _lerp(p["pool"], q["pool"], a), "beam_deg": _lerp(p["beam_deg"], q["beam_deg"], a)})
    return out


def sound_gain(spec, t):
    """Intensity multiplier and a 0..1 tint value (1 = bright / cool spectrum) at time t."""
    snd, anim = spec.get("sound"), spec["animation"]
    a = anim["reactivity"]
    if not snd:
        return 1.0, 0.5
    i = int(min(max(t * snd["hz"], 0), len(snd["rms"]) - 1))
    env = snd["rms"][i]
    gain = (1.0 - a) + a * (0.15 + 0.85 * env)
    for o in snd["onsets"]:
        if 0.0 <= t - o < 0.12:
            gain *= 1.0 + 0.6 * a * (1.0 - (t - o) / 0.12)
    tint = snd["centroid"][min(i, len(snd["centroid"]) - 1)] if snd["centroid"] else 0.5
    return float(gain), float(tint)


def plan_png(spec, t, path, size=(7.2, 5.4)):
    """Top-down light plot as a PNG (used by the notebook; the web app draws the same plan in SVG)."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    stage = spec["stage"]
    states = state_at(spec, t)
    gain, tint = sound_gain(spec, t)
    fig, ax = plt.subplots(figsize=size)
    ax.add_patch(Rectangle((-stage["width"] / 2, 0), stage["width"], stage["depth"], fill=False, lw=1.6, ec="#1C2230"))
    for f in spec.get("set", []):
        ax.add_patch(Rectangle((f["x"] - f["w"] / 2, f["y"] - 0.1), f["w"], 0.2, fc=f["color"], ec="#4C5568", alpha=0.8))
    for inst, st in zip(spec["instruments"], states):
        px, py, _ = inst["position"]
        tx, ty, _ = st["target"]
        col = st["color"]
        alpha = float(np.clip(st["power"] * gain, 0, 1))
        if alpha > 0.02:
            ax.add_patch(Circle((tx, ty), st["pool"], fc=col, ec=col, alpha=0.15 + 0.55 * alpha))
            ax.plot([px, tx], [py, ty], color=col, lw=0.8, alpha=0.2 + 0.6 * alpha)
        ax.add_patch(Circle((px, py), 0.22, fc="#1C2230" if alpha > 0.02 else "#9AA093"))
    ax.set_aspect("equal")
    ax.set_xlim(-stage["width"] / 2 - 1, stage["width"] / 2 + 1)
    ax.set_ylim(-3.5, stage["depth"] + 0.8)
    ax.set_title(f"Light plot at {t:.1f} s (audience at the bottom)")
    ax.axis("off")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="#E6E8E1")
    plt.close(fig)
    return path


def scene_index_at(spec, t):
    """Which set (0 = first drawing) is on stage at time t."""
    k = 0
    for i, sc in enumerate(spec.get("scenes") or []):
        if t >= sc["start"] - 1e-6:
            k = i
    return k
