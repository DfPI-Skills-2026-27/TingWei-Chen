"""
Choreography and camera, baked in Python so the web preview and Blender play exactly the same motion.

Characters (the costumed mannequins) walk to the pools of light, speed follows the loudness of the sound,
hop and raise their arms on onsets. The camera can show the whole stage, follow one character, look from a
character's eyes, or cycle through all of them cue by cue.
"""
import math

import numpy as np

import scene_spec as ss

HZ = 10
WIDE = {"pos": [0.0, -9.5, 1.7], "target": [0.0, 3.5, 2.4], "lens": 32.0}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _filter_onsets(onsets, gap=0.6):
    out = []
    for o in sorted(onsets):
        if not out or o - out[-1] >= gap:
            out.append(o)
    return out


def _loudness(spec, t):
    snd = spec.get("sound")
    if not snd:
        return 0.35 + 0.1 * math.sin(t * 1.3)
    i = int(min(max(t * snd["hz"], 0), len(snd["rms"]) - 1))
    return float(np.clip(snd["rms"][i], 0.0, 1.0))


def _pools(spec, t, skip):
    states = ss.state_at(spec, t)
    pools = []
    for i, s in enumerate(states):
        if i in skip or not s["on"] or s["power"] < 0.08:
            continue
        pools.append((s["power"], s["target"][0], s["target"][1], s["pool"], i))
    pools.sort(key=lambda p: (-round(p[0], 1), p[4]))
    return pools


def shots_for(spec, mode, subject, n_chars):
    """List of (time, kind, character_index) shot changes."""
    if n_chars == 0 or mode == "wide":
        return [(0.0, "wide", -1)]
    subject = int(np.clip(subject, 0, n_chars - 1))
    if mode in ("follow", "pov"):
        return [(0.0, mode, subject)]
    seq = [("wide", -1)]
    for k in range(n_chars):
        seq += [("follow", k), ("pov", k)]
    out = []
    for ci, cue in enumerate(spec["cues"]):
        kind, who = seq[ci % len(seq)]
        out.append((0.0 if ci == 0 else float(cue["time"]), kind, who))
    return out


G = 9.81


def ballistic(z, hz, thresh=0.02, min_peak=0.06):
    """
    Height of a dancer's root above the floor. A jump is an episode where the measured height rises; it is replaced by a free
    flight under gravity: a parabola with the measured height H and the flight time D = sqrt(8 H / g). Everything else is on the floor (0),
    so a dancer is never left hanging in the air.
    """
    z = np.asarray(z, float)
    out = np.zeros_like(z)
    n = len(z)
    i = 0
    while i < n:
        if z[i] > thresh:
            j = i
            while j < n and z[j] > thresh:
                j += 1
            pk = float(z[i:j].max())
            if pk >= min_peak and j - i >= 2:
                H = min(pk, 0.9)                                  # the height is measured; gravity decides how long the flight lasts
                D = math.sqrt(8.0 * H / G)
                m = max(int(round(D * hz)), 2)
                a = int(i + np.argmax(z[i:j])) - m // 2
                for q in range(m):
                    u = (q + 0.5) / m
                    k = a + q
                    if 0 <= k < n:
                        out[k] = 4.0 * H * u * (1.0 - u)
            i = j
        else:
            i += 1
    return [round(float(v), 3) for v in out]


def _path_points(raw, stage):
    """The path the user drew: a list of [x, y] in metres, cleaned (inside the stage, no duplicate points). Returns (points, cumulative length) or None."""
    pts = []
    for q in raw or []:
        try:
            x = float(np.clip(float(q[0]), -stage["width"] / 2 + 0.4, stage["width"] / 2 - 0.4))
            y = float(np.clip(float(q[1]), 0.4, stage["depth"] - 0.4))
        except (TypeError, ValueError, IndexError):
            continue
        if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) > 0.05:
            pts.append((x, y))
    if len(pts) < 2:
        return None
    seg = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
    cum = [0.0]
    for d in seg:
        cum.append(cum[-1] + d)
    return pts, cum


def _on_path(path, dist):
    """Position and walking direction after `dist` metres along the path; it walks back and forth when the distance is longer than the path."""
    pts, cum = path
    L = cum[-1]
    d = dist % (2.0 * L)
    back = d > L
    d = 2.0 * L - d if back else d
    j = int(np.searchsorted(cum, d, side="right")) - 1
    j = min(max(j, 0), len(pts) - 2)
    u = (d - cum[j]) / max(cum[j + 1] - cum[j], 1e-9)
    x = pts[j][0] + (pts[j + 1][0] - pts[j][0]) * u
    y = pts[j][1] + (pts[j + 1][1] - pts[j][1]) * u
    dx, dy = pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1]
    if back:
        dx, dy = -dx, -dy
    n = math.hypot(dx, dy) or 1.0
    return x, y, dx / n, dy / n


def bake(spec, options=None):
    opt = options or {}
    dance = bool(opt.get("dance", True))
    mode = opt.get("camera_mode", "wide")
    subject = int(opt.get("camera_subject", 0))
    stage = spec["stage"]
    chars = spec.get("costumes") or []
    n_c = len(chars)
    seconds = float(spec["animation"]["seconds"])
    n = int(round(seconds * HZ)) + 1
    dt = 1.0 / HZ
    skip = {k["instrument"] for k in (spec.get("context") or {}).get("costume_keys", [])}
    xmax, ymin, ymax = stage["width"] / 2 - 0.9, 1.0, stage["depth"] - 0.9
    front = bool(opt.get("dancers_front", True))
    use3d = bool(opt.get("use_3d", True))
    y_full = (ymin, ymax)
    if front:                                           # the dancers stay on the front strip of the stage, in front of every set piece
        ymin, ymax = 0.7, 1.9
    video_paths = opt.get("video_paths") or []
    raw_paths = opt.get("paths")
    shared_path = False
    if raw_paths is None and opt.get("path"):                   # one path for everybody: the dancers follow each other along it
        raw_paths, shared_path = [opt["path"]], True
    dpaths = []
    for k_ in range(len(chars)):
        rp = raw_paths[k_] if (raw_paths and k_ < len(raw_paths)) else (raw_paths[0] if (shared_path and raw_paths) else None)
        dpaths.append(_path_points(rp, stage) if rp and len(rp) >= 2 else None)
    tl_ = spec.get("timeline")
    active_s = float(tl_["motion_end"] - tl_["motion_start"]) if tl_ else seconds
    path_vs = [float(np.clip(p_[1][-1] / max(active_s, 1.0), 0.45, 1.6)) if p_ else 0.0 for p_ in dpaths]   # one walk along the path in the time the dancers move, but not faster than a walk
    # the fragments of the set: the dancers walk in front of and behind them, and through the gaps between the planes
    anchors = [(f["x"], f["y"], f["w"]) for f in spec.get("set", []) if f.get("role") != "backdrop" and f.get("scene", 0) == 0
               and f["h"] > 1.2 and ymin + 0.3 < f["y"] < ymax] if not front else []
    onsets = _filter_onsets((spec.get("sound") or {}).get("onsets", []))

    st = [{"x": c["x"], "y": c["y"], "speed": 0.0, "yaw": 0.0, "phase": 0.7 * k, "orbit": 0.4, "gx": 0.0, "gy": 1.0,
           "home": (c["x"], c["y"]), "rng": np.random.default_rng(100 + k), "wp": None, "t_wp": 0.0, "cnt": 0} for k, c in enumerate(chars)]
    roam = bool(opt.get("roam", True))
    leg_amp = {}
    rec = [{k: [] for k in ("x", "y", "z", "yaw", "legL", "legR", "armL", "armR", "gx", "gy", "d3")} for _ in chars]
    for k_, r_ in enumerate(rec):
        vp_ = video_paths[k_] if k_ < len(video_paths) else None
        if True:                                      # every dancer is the articulated figure (or a Mixamo model)
            r_["rig"] = {name: {"x": [], "y": []} for name in ("chest", "armL", "foreL", "armR", "foreR", "legL", "shinL", "legR", "shinR")}
    for i in range(n):
        t = i * dt
        loud = _loudness(spec, t)
        pools = _pools(spec, t, skip) if dance else []
        interest = (pools[0][1], pools[0][2]) if pools else (0.0, stage["depth"] * 0.7)
        for k, s in enumerate(st):
            vp = video_paths[k] if k < len(video_paths) else None
            if vp is not None:
                j = min(i, len(vp["x"]) - 1)
                nx = float(np.clip(vp["x"][j], -xmax, xmax))
                ny = float(np.clip(vp["y"][j], ymin, ymax))
                if front:                                       # keep the depth movement of the video, squeezed into the front strip
                    ny = ymin + (float(np.clip(vp["y"][j], y_full[0], y_full[1])) - y_full[0]) / max(y_full[1] - y_full[0], 1e-6) * (ymax - ymin)
                dx, dy = nx - s["x"], ny - s["y"]
                d = math.hypot(dx, dy)
                s["speed"] = min(2.6, d / dt) if i > 0 else 0.0
                moving = s["speed"] > 0.25
                if moving:
                    s["gx"], s["gy"] = dx / d, dy / d
                s["x"], s["y"] = nx, ny
                video_up = float(vp["arms_up"][j])
                vj = {k: float(vp[k][min(j, len(vp[k]) - 1)]) for k in ("armL", "armR", "legL", "legR") if vp.get(k)}
                rig = vp.get("rig")
                d3_i = vp["d3"][min(j, len(vp["d3"]) - 1)] if (vp.get("d3") and use3d) else None
            else:
                video_up = None
                vj = {}
                rig = None
                d3_i = None
            if vp is None:
                if roam and dance:
                    # walk across the whole stage: the next waypoint is a lit pool or any place on the stage
                    s["t_wp"] -= dt
                    if s["wp"] is None or s["t_wp"] <= 0.0 or math.hypot(s["wp"][0] - s["x"], s["wp"][1] - s["y"]) < 0.45:
                        rng = s["rng"]
                        s["cnt"] += 1
                        for _try in range(8):
                            if anchors and rng.random() < 0.4:
                                ax, ay, aw = anchors[int(rng.integers(len(anchors)))]
                                cand = (ax + rng.uniform(-0.5, 0.5) * max(aw, 0.6), ay + float(rng.choice([-0.7, 0.7])))
                            elif pools and rng.random() < 0.5:
                                pw, px, py, pr, _ = pools[(k + s["cnt"]) % len(pools)]
                                cand = (px + rng.uniform(-0.6, 0.6) * max(pr, 0.8), py + rng.uniform(-0.6, 0.6) * max(pr, 0.8))
                            else:
                                cand = (rng.uniform(-xmax, xmax), rng.uniform(ymin, ymax))
                            cand = (float(np.clip(cand[0], -xmax, xmax)), float(np.clip(cand[1], ymin, ymax)))
                            if math.hypot(cand[0] - s["x"], cand[1] - s["y"]) > 2.5:
                                break
                        s["wp"] = cand
                        s["t_wp"] = float(rng.uniform(5.0, 9.0))
                    goal = s["wp"]
                elif pools:
                    pw, px, py, pr, _ = pools[k % len(pools)]
                    s["orbit"] += dt * (0.25 + 0.9 * loud)
                    ang = 2.3 * k + s["orbit"]
                    rad = float(np.clip(pr * 0.6, 0.5, 1.4))
                    goal = (px + rad * math.cos(ang), py + rad * math.sin(ang))
                else:
                    goal = s["home"]
                dx, dy = goal[0] - s["x"], goal[1] - s["y"]
                dist = math.hypot(dx, dy)
                vmax = ((0.9 + 1.4 * loud) if roam else (0.5 + 1.5 * loud)) if dance else 0.0
                want = min(vmax, dist * 1.6)
                s["speed"] += float(np.clip(want - s["speed"], -3.0 * dt, 2.2 * dt))
                if dist > 1e-4 and s["speed"] > 0.01:
                    s["x"] += dx / dist * s["speed"] * dt
                    s["y"] += dy / dist * s["speed"] * dt
                moving = s["speed"] > 0.25 and dist > 0.12
                if moving:
                    s["gx"], s["gy"] = dx / dist, dy / dist
                # keep apart
                for j, o in enumerate(st):
                    if j != k:
                        ex, ey = s["x"] - o["x"], s["y"] - o["y"]
                        d = math.hypot(ex, ey)
                        if 1e-4 < d < 1.0:
                            push = 0.5 * (1.0 - d)
                            s["x"] += ex / d * push * 0.5
                            s["y"] += ey / d * push * 0.5
                s["x"] = float(np.clip(s["x"], -xmax, xmax))
                s["y"] = float(np.clip(s["y"], ymin, ymax))
            path = dpaths[k]
            if path:                                            # the dancer follows the path the user drew
                path_v = path_vs[k]
                px_, py_, hx_, hy_ = _on_path(path, path_v * t + (1.2 * k if shared_path else 0.0))
                s["x"], s["y"] = px_, py_
                s["gx"], s["gy"] = hx_, hy_
                s["speed"] = path_v
                moving = True
            target_yaw = math.atan2(s["gx"], -s["gy"]) if moving else 0.0
            s["yaw"] += float(np.clip(_wrap(target_yaw - s["yaw"]), -5.0 * dt, 5.0 * dt))
            sp = s["speed"] if moving else 0.0
            if sp > 0.05:
                s["phase"] += 2 * math.pi * (1.0 + 0.9 * min(sp, 2.0)) * dt
            swing = 0.65 * min(1.0, sp / 1.6) * math.sin(s["phase"])
            idle = 0.05 * math.sin(2 * math.pi * 0.35 * t + k)
            bob = 0.035 * abs(math.sin(s["phase"])) * min(1.0, sp / 1.2) + (0.015 * loud * (1 + math.sin(2 * math.pi * 1.9 * t + k)) if dance else 0.0)
            arm_l, arm_r = 0.8 * swing + idle, -0.8 * swing - idle
            hop = 0.0
            if dance:
                for o in onsets:
                    u = (t - o) / 0.35
                    if 0.0 <= u < 1.0:
                        hop = 0.14 * math.sin(math.pi * u)
                        up = -1.5 * math.sin(math.pi * min(u * 1.2, 1.0))
                        arm_l = up
                        arm_r = up if k % 2 == 0 else arm_r
                        break
            leg_l, leg_r = -swing, swing
            if len(vj) == 4:                                   # full skeleton from the video drives all four limbs
                arm_l, arm_r, leg_l, leg_r = vj["armL"], vj["armR"], vj["legL"], vj["legR"]
            elif video_up is not None and video_up > 0.5:
                arm_l = arm_r = -1.5 * min(1.0, video_up)
            r = rec[k]
            if rig is None and "rig" in r:                    # no video skeleton: swing the limbs of the walk and dance
                for name, vx in (("armL", arm_l), ("armR", arm_r), ("legL", leg_l), ("legR", leg_r)):
                    r["rig"][name]["x"].append(round(float(vx), 3)); r["rig"][name]["y"].append(0.0)
                for name in ("chest", "foreL", "foreR"):
                    r["rig"][name]["x"].append(0.0); r["rig"][name]["y"].append(0.0)
                for name, ph0 in (("shinL", 0.0), ("shinR", math.pi)):        # knees bend with every step and with the beat
                    kb = 0.5 * min(1.0, sp / 1.6) * max(0.0, math.sin(s["phase"] + ph0)) + (0.1 * (0.35 + 0.9 * loud) * (1 + math.sin(2 * math.pi * 2.2 * t + k + ph0)) / 2 if dance else 0.0)
                    r["rig"][name]["x"].append(round(kb, 3)); r["rig"][name]["y"].append(0.0)
            if rig is not None and "rig" in r:                 # articulated dancer: every joint comes from the video
                jj = min(i, len(rig["yaw"]) - 1)
                if k not in leg_amp:                        # how much do the legs move in this video? a still pair of legs gets a step and a bounce added
                    sd = float(np.std(rig["legL"]["x"])) + float(np.std(rig["legR"]["x"])) if rig.get("legL") else 0.0
                    leg_amp[k] = float(np.clip(1.0 - sd / 0.5, 0.3, 1.0))
                la = leg_amp[k]
                beat = 0.6 + 0.9 * loud
                for name, ax in r["rig"].items():
                    vx = float(rig[name]["x"][min(i, len(rig[name]["x"]) - 1)])
                    vy = float(rig[name]["y"][min(i, len(rig[name]["y"]) - 1)])
                    if name == "legL":
                        vx += la * (-swing + 0.22 * beat * math.sin(2 * math.pi * 1.1 * t + k))
                    elif name == "legR":
                        vx += la * (swing - 0.22 * beat * math.sin(2 * math.pi * 1.1 * t + k))
                    elif name in ("shinL", "shinR"):                       # the knees bend and stretch with the beat and with every step
                        ph = math.sin(2 * math.pi * 2.2 * t + k + (0.0 if name == "shinL" else math.pi))
                        vx += la * (0.24 * beat * (1.0 + ph) / 2.0 + 0.5 * min(1.0, sp / 1.6) * max(0.0, math.sin(s["phase"] + (0.0 if name == "shinL" else math.pi))))
                    ax["x"].append(round(vx, 3))
                    ax["y"].append(round(vy, 3))
                s["yaw"] = float(rig["yaw"][jj]) + (math.atan2(s["gx"], -s["gy"]) if path else 0.0)
                bob_extra = float(rig["z"][min(i, len(rig["z"]) - 1)])
                bob, hop = bob_extra, 0.0
                arm_l, arm_r = r["rig"]["armL"]["x"][-1], r["rig"]["armR"]["x"][-1]
                leg_l, leg_r = r["rig"]["legL"]["x"][-1], r["rig"]["legR"]["x"][-1]
            r["x"].append(round(s["x"], 3)); r["y"].append(round(s["y"], 3)); r["z"].append(round(bob + hop, 3))
            r["yaw"].append(round(s["yaw"], 3))
            r["d3"].append(d3_i)
            r["legL"].append(round(leg_l, 3)); r["legR"].append(round(leg_r, 3))
            r["armL"].append(round(arm_l, 3)); r["armR"].append(round(arm_r, 3))
            # gaze for the first person camera: walking direction mixed with the brightest interest point
            ix, iy = interest[0] - s["x"], interest[1] - s["y"]
            il = math.hypot(ix, iy) or 1.0
            sweep = 0.35 * math.sin(0.5 * t + k)
            base = (ix / il, iy / il)
            gx = (0.5 * s["gx"] + 0.5 * base[0]) if moving else base[0]
            gy = (0.5 * s["gy"] + 0.5 * base[1]) if moving else base[1]
            # the first person camera looks the way the body faces (the figure faces -y when yaw is 0)
            r["gx"].append(round(math.sin(s["yaw"]), 3)); r["gy"].append(round(-math.cos(s["yaw"]), 3))
    for r in rec:
        r["z"] = ballistic(r["z"], HZ)
    tl = spec.get("timeline")
    if tl:
        # the dancers wait behind the curtain, start when it is open and stop when the music has faded
        off = int(round(tl["motion_start"] * HZ))
        m = max(2, int(round((tl["motion_end"] - tl["motion_start"]) * HZ)))
        idx = [min(max(i - off, 0), m - 1, n - 1) for i in range(n)]
        for r in rec:
            for key, ser in list(r.items()):
                if key == "rig":
                    for ax in ser.values():
                        for kk in ("x", "y"):
                            ax[kk] = [ax[kk][j] for j in idx]
                elif isinstance(ser, list) and len(ser) == n:
                    r[key] = [ser[j] for j in idx]
    for r in rec:
        if not any(v is not None for v in r["d3"]):
            del r["d3"]                                      # no 3D pose for this dancer
        else:
            last = next(v for v in r["d3"] if v is not None)
            for q, v in enumerate(r["d3"]):                  # a gap keeps the last pose
                if v is None:
                    r["d3"][q] = last
                last = r["d3"][q]
    motion = {"hz": HZ, "n": n, "chars": [{"uid": c["uid"], **rec[k]} for k, c in enumerate(chars)]}
    motion["camera"], motion["shots"] = bake_camera(spec, motion, mode, subject)
    return motion


def _target_for(kind, who, motion, i):
    if kind == "wide" or who < 0 or who >= len(motion["chars"]):
        return WIDE["pos"], WIDE["target"], WIDE["lens"]
    c = motion["chars"][who]
    x, y = c["x"][i], c["y"][i]
    if kind == "follow":
        return [0.5 * x, min(y - 4.0, -1.0), 1.9], [x, y, 1.25], 38.0
    gx, gy = c["gx"][i], c["gy"][i]
    head = [x + gx * 0.18, y + gy * 0.18, 1.62]
    return head, [head[0] + gx * 8.0, head[1] + gy * 8.0, 1.5], 22.0


def bake_camera(spec, motion, mode, subject):
    n, hz = motion["n"], motion["hz"]
    shots = shots_for(spec, mode, subject, len(motion["chars"]))
    pos, tgt, lens = [], [], []
    cur = None
    for i in range(n):
        t = i / hz
        kind, who = shots[0][1], shots[0][2]
        for st_t, k_, w_ in shots:
            if st_t <= t + 1e-6:
                kind, who = k_, w_
        p, g_, l = _target_for(kind, who, motion, i)
        if cur is None:
            cur = [list(p), list(g_), float(l)]
        else:
            ap = 1 - math.exp(-1.0 / hz / (0.12 if kind == "pov" else 0.35))
            at = 1 - math.exp(-1.0 / hz / 0.3)
            al = 1 - math.exp(-1.0 / hz / 0.5)
            cur[0] = [a + (b - a) * ap for a, b in zip(cur[0], p)]
            cur[1] = [a + (b - a) * at for a, b in zip(cur[1], g_)]
            cur[2] = cur[2] + (l - cur[2]) * al
        pos.append([round(v, 3) for v in cur[0]]); tgt.append([round(v, 3) for v in cur[1]]); lens.append(round(cur[2], 2))
    return {"pos": pos, "target": tgt, "lens": lens}, [{"time": s[0], "kind": s[1], "who": s[2]} for s in shots]
