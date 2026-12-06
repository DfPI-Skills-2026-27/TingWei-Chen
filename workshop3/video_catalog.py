"""
Third dataset: stage videos.

1. download_videos()  collects stage videos with a licence that allows study use from Internet Archive and Wikimedia Commons
                      (public APIs, no login) into <project>/raw/videos.
2. build_videos()     reads every video: key frames (light), people tracks with YOLO pose (motion paths), a CLIP vector
                      per video (text search), auto tags. Results go to <project>/atlas/videos.json and atlas/motion/*.json.

A video item looks like a picture or a sound item, so the interface can search it with words. Its motion tracks can drive
the mannequins on the stage, and its key frames can become lighting cues.
"""
import json
import math
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

import stage_features as sf

UA = "StageAtlasStudentProject/1.0 (course project; contact: none)"
VIDEO_EXT = (".mp4", ".webm", ".ogv", ".mov", ".m4v", ".mkv")
HZ = 5
ZERO_SHOT_KINDS = ["a dance performance on a stage", "a theatre play on a stage", "an opera on a stage", "a concert with stage lights",
                   "a circus or acrobatic show", "a rehearsal in an empty theatre", "a stage set being built", "a puppet or shadow theatre"]


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _strip_html(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()


# ------------------------------------------------------------------ 1. download
def search_archive(query, rows=12, max_mb=60):
    """Internet Archive movies. Picks the smallest mp4/webm of every item that is under max_mb."""
    q = urllib.parse.quote(f"({query}) AND mediatype:movies")
    fl = "&".join("fl[]=" + k for k in ("identifier", "title", "description", "subject", "licenseurl"))
    data = _get_json(f"https://archive.org/advancedsearch.php?q={q}&{fl}&rows={rows}&output=json")
    out = []
    for d in data.get("response", {}).get("docs", []):
        ident = d["identifier"]
        try:
            meta = _get_json(f"https://archive.org/metadata/{ident}")
        except Exception as exc:
            _log(f"  skip {ident}: {type(exc).__name__}")
            continue
        files = [f for f in meta.get("files", []) if f.get("name", "").lower().endswith(VIDEO_EXT) and f.get("size", "0").isdigit()]
        files = [f for f in files if int(f["size"]) <= max_mb * 1e6]
        if not files:
            continue
        f = min(files, key=lambda x: int(x["size"]))
        subj = d.get("subject", [])
        subj = [subj] if isinstance(subj, str) else subj
        desc = d.get("description", "")
        desc = " ".join(desc) if isinstance(desc, list) else desc
        out.append({"source": "Internet Archive", "title": d.get("title", ident), "description": _strip_html(desc)[:600],
                    "tags": [str(s).lower() for s in subj][:12], "page_url": f"https://archive.org/details/{ident}",
                    "url": f"https://archive.org/download/{ident}/{urllib.parse.quote(f['name'])}", "ext": Path(f["name"]).suffix.lower(),
                    "license": d.get("licenseurl", "")})
    return out


def search_commons(query, rows=12, max_mb=60):
    """Wikimedia Commons video files (File: namespace)."""
    params = {"action": "query", "generator": "search", "gsrsearch": f"{query} filetype:video", "gsrnamespace": "6", "gsrlimit": str(rows),
              "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "format": "json"}
    data = _get_json("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params))
    out = []
    for p in (data.get("query", {}).get("pages", {}) or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        if not ii.get("url") or ii.get("size", 0) > max_mb * 1e6:
            continue
        ext = Path(ii["url"]).suffix.lower()
        if ext not in VIDEO_EXT:
            continue
        em = ii.get("extmetadata", {})
        out.append({"source": "Wikimedia Commons", "title": re.sub(r"^File:|\.\w+$", "", p.get("title", "")),
                    "description": _strip_html(em.get("ImageDescription", {}).get("value", ""))[:600],
                    "tags": [t.strip().lower() for t in _strip_html(em.get("Categories", {}).get("value", "")).split("|") if t.strip()][:12],
                    "page_url": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(p.get("title", "")), "url": ii["url"], "ext": ext,
                    "license": _strip_html(em.get("LicenseShortName", {}).get("value", ""))})
    return out


def _download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def download_videos(project, queries, per_query=6, max_mb=60, sources=("archive", "commons"), log=_log):
    """Download stage videos into <project>/raw/videos and write raw/videos/index.json. Existing files are kept."""
    project = Path(project)
    folder = project / "raw" / "videos"
    folder.mkdir(parents=True, exist_ok=True)
    index_file = folder / "index.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else []
    known = {r["url"] for r in index}
    for q in queries:
        found = []
        for name, fn in (("archive", search_archive), ("commons", search_commons)):
            if name not in sources:
                continue
            try:
                found += fn(q, per_query, max_mb)
            except Exception as exc:
                log(f"  {name} search '{q}' failed: {type(exc).__name__}: {str(exc)[:80]}")
        log(f"'{q}': {len(found)} candidate video(s)")
        for r in found:
            if r["url"] in known:
                continue
            fname = f"vid_{len(index) + 1:04d}{r['ext']}"
            try:
                log(f"  downloading {r['title'][:50]} ...")
                _download(r["url"], folder / fname)
            except Exception as exc:
                log(f"  failed: {type(exc).__name__}: {str(exc)[:80]}")
                continue
            r.update({"file": f"raw/videos/{fname}", "query": q})
            index.append(r)
            known.add(r["url"])
            index_file.write_text(json.dumps(index, indent=1))
    log(f"{len(index)} video(s) in {folder}")
    return index


def index_local_folder(project):
    """
    Videos that you put into raw/videos by hand (no index.json entry) are listed too.
    A sub-folder name is the choreographer (the "database" of one agent): raw/videos/Pina Bausch/cafe_muller.mp4
    """
    folder = Path(project) / "raw" / "videos"
    index_file = folder / "index.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else []
    index = [r for r in index if (Path(project) / r["file"]).exists()]     # files you deleted by hand are forgotten
    have = {r["file"] for r in index}
    for f in sorted(folder.rglob("*")):
        if not f.is_file():
            continue
        rel_path = f.relative_to(folder)
        rel = "raw/videos/" + rel_path.as_posix()
        if f.suffix.lower() in VIDEO_EXT and rel not in have:
            who = rel_path.parts[0].replace("_", " ") if len(rel_path.parts) > 1 else ""
            index.append({"source": "My videos", "title": f.stem.replace("_", " "), "description": "", "tags": [who] if who else [], "page_url": "",
                          "url": str(f), "ext": f.suffix.lower(), "license": "", "file": rel, "choreographer": who})
    return index


def fetch_choreographer_info(project, names, log=_log):
    """Writes raw/agents/<name>.txt from the English Wikipedia summary (edit the text file by hand to make the agent know more)."""
    out = Path(project) / "raw" / "agents"
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        f = out / f"{name}.txt"
        if f.exists():
            log(f"{name}: {f.name} exists, kept")
            continue
        try:
            d = _get_json("https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(name.replace(" ", "_")))
            text = (d.get("extract") or "").strip()
        except Exception as exc:
            text = ""
            log(f"{name}: no summary ({type(exc).__name__})")
        if text:
            f.write_text(text, encoding="utf-8")
            log(f"{name}: saved {f.name}")


def choreographer_info(project, name):
    for ext in (".txt", ".md"):
        f = Path(project) / "raw" / "agents" / f"{name}{ext}"
        if f.exists():
            return f.read_text(encoding="utf-8", errors="ignore").strip()[:1500]
    return ""


# ------------------------------------------------------------------ 2. analysis
def yolo_pose_detector(ckpts=("yolo26n-pose.pt", "yolo11n-pose.pt")):
    """Returns detect(frame_bgr) -> [{'id', 'box':(x0,y0,x1,y1) in pixels, 'arms_up': 0/1}] using YOLO pose tracking."""
    from ultralytics import YOLO
    model, last = None, None
    for c in ckpts:
        try:
            model = YOLO(c)
            _log("pose model: " + c)
            break
        except Exception as exc:
            last = exc
    if model is None:
        raise RuntimeError(f"No YOLO pose checkpoint could be loaded ({last}).")

    def detect(frame):
        res = model.track(frame, persist=True, verbose=False, conf=0.3, tracker="bytetrack.yaml")[0]
        out = []
        if res.boxes is None or res.boxes.id is None:
            return out
        ids = res.boxes.id.int().cpu().tolist()
        boxes = res.boxes.xyxy.cpu().numpy()
        kp = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
        kc = res.keypoints.conf.cpu().numpy() if (res.keypoints is not None and res.keypoints.conf is not None) else None
        for i, tid in enumerate(ids):
            up = 0
            if kp is not None and len(kp[i]) >= 11:
                sh, wr = kp[i][5:7], kp[i][9:11]
                up = int(any(w[1] > 0 and s[1] > 0 and w[1] < s[1] for w, s in zip(wr, sh)))
            joints = None
            if kp is not None and len(kp[i]) >= 17:
                conf = kc[i] if kc is not None else np.ones(17)
                joints = [[float(kp[i][j][0]), float(kp[i][j][1]), float(conf[j])] for j in range(17)]
            out.append({"id": int(tid), "box": [float(v) for v in boxes[i]], "arms_up": up, "kp": joints})
        return out
    return detect


def _smooth(a, k=3):
    a = np.asarray(a, float)
    if len(a) < k:
        return a
    pad = np.pad(a, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


COCO_KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                  "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
# bones drawn in the interface / notebook
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def _joint_angles(kp):
    """kp: (n, 17, 3) smoothed keypoints. Returns dict of per-frame figure angles armL, armR, legL, legR, lean."""
    n = len(kp)
    out = {k: np.zeros(n) for k in ("armL", "armR", "legL", "legR", "lean")}
    for i in range(n):
        k = kp[i]
        for name, a, b, is_arm, sign in (("armL", 5, 9, True, 1), ("armR", 6, 10, True, -1), ("legL", 11, 15, False, 1), ("legR", 12, 16, False, -1)):
            if k[a][2] < 0.2 or k[b][2] < 0.2:
                continue
            dx, dy = k[b][0] - k[a][0], k[b][1] - k[a][1]
            ang = math.atan2(abs(dx), dy) if dy >= 0 else math.pi - math.atan2(abs(dx), -dy)   # 0 down ... pi up
            ang = float(np.clip(ang, 0.0, math.pi))
            if is_arm:
                out[name][i] = -min(ang, 2.6)                    # arms lift forward (negative)
            else:
                swing = math.copysign(min(ang, 1.0), dx * sign if abs(dx) > 1e-6 else 1.0)
                out[name][i] = -swing                            # legs: sideways step becomes forward/back swing
        if k[5][2] > 0.2 and k[6][2] > 0.2 and k[11][2] > 0.2 and k[12][2] > 0.2:
            sx, sy = (k[5][0] + k[6][0]) / 2, (k[5][1] + k[6][1]) / 2
            hx, hy = (k[11][0] + k[12][0]) / 2, (k[11][1] + k[12][1]) / 2
            out["lean"][i] = math.atan2(sx - hx, hy - sy + 1e-6)
    return out


RIG_PARTS = ["chest", "armL", "foreL", "armR", "foreR", "legL", "shinL", "legR", "shinR"]


def _hold(a, ok):
    """Forward-fill values where ok is False (low confidence)."""
    a = np.array(a, float)
    last = 0.0
    for i in range(len(a)):
        if ok[i]:
            last = a[i]
        else:
            a[i] = last
    return a


POSE_VIEW = "auto"            # "auto", "side" (dancer seen from the side) or "front"


def rig_angles(kp, view=None):
    """
    Full-body joint angles for the articulated dancer figure.
    kp: (n, 17, 3) smoothed keypoints, x right and y down in picture units, confidence last.
    view: "auto" (side/front is read from the shoulder width), "side" or "front".
    Returns {part: {"x": [...], "y": [...]}, "yaw": [...], "z": [...]}.
    x = swing about the figure's own x axis (forward is negative), y = lift to the side. Child bones (forearm, shin) are relative to their parent.
    """
    view = view or POSE_VIEW
    kp = np.asarray(kp, float)
    n = len(kp)
    P = lambda i, j: kp[i, j, :2]
    C = lambda i, j: kp[i, j, 2]
    # torso length and shoulder width -> view weights
    ws, face = np.zeros(n), np.ones(n)
    f_prev = 1.0
    for i in range(n):
        sh_mid, hp_mid = (P(i, 5) + P(i, 6)) / 2, (P(i, 11) + P(i, 12)) / 2
        torso = max(np.hypot(*(sh_mid - hp_mid)), 1e-3)
        r = abs(P(i, 5)[0] - P(i, 6)[0]) / torso if (C(i, 5) > 0.2 and C(i, 6) > 0.2) else 0.2
        if view == "side":
            ws[i] = 1.0
        elif view == "front":
            ws[i] = 0.0
        else:
            ws[i] = 1.0 - float(np.clip((r - 0.25) / 0.35, 0.0, 1.0))
        if C(i, 0) > 0.3:
            d = P(i, 0)[0] - sh_mid[0]
            if abs(d) > 0.15 * torso:
                f_prev = 1.0 if d > 0 else -1.0
        face[i] = f_prev
    ws = _smooth(ws, 5)
    face = _smooth(face, 7)
    fsign = np.where(face >= 0, 1.0, -1.0)
    wf = 1.0 - ws

    def vec(i, a, b):
        return P(i, b) - P(i, a)

    def ang(v, f):                       # 0 = pointing down, + = toward the front (sagittal, f = facing sign) or to the picture's right
        return math.atan2(v[0] * f, v[1])

    out = {}
    # kp left -> mannequin R and the other way round (the figure is seen from the front or turned to the side)
    chains = {"armR": (5, 7, 9), "armL": (6, 8, 10), "legR": (11, 13, 15), "legL": (12, 14, 16)}
    for up, (a, b, c) in chains.items():
        fore = {"armR": "foreR", "armL": "foreL", "legR": "shinR", "legL": "shinL"}[up]
        ok1 = np.array([C(i, a) > 0.2 and C(i, b) > 0.2 for i in range(n)])
        ok2 = np.array([C(i, b) > 0.2 and C(i, c) > 0.2 for i in range(n)])
        a1s = _hold([ang(vec(i, a, b), fsign[i]) for i in range(n)], ok1)
        a1f = _hold([ang(vec(i, a, b), 1.0) for i in range(n)], ok1)
        a2s = _hold([ang(vec(i, b, c), fsign[i]) for i in range(n)], ok2)
        a2f = _hold([ang(vec(i, b, c), 1.0) for i in range(n)], ok2)
        is_arm = up.startswith("arm")
        x1, y1 = -a1s * ws, -a1f * wf
        x2, y2 = -(a2s - a1s) * ws, -(a2f - a1f) * wf
        if is_arm:
            x2 = np.clip(x2, -2.6, 0.15)               # elbows bend forward
        else:
            x2 = np.clip(x2, -0.1, 2.5)                # knees bend backward
        out[up] = {"x": x1, "y": y1}
        out[fore] = {"x": x2, "y": y2}
    # chest lean
    lean_s, lean_f = np.zeros(n), np.zeros(n)
    for i in range(n):
        if min(C(i, 5), C(i, 6), C(i, 11), C(i, 12)) > 0.2:
            v = (P(i, 5) + P(i, 6)) / 2 - (P(i, 11) + P(i, 12)) / 2
            lean_s[i] = math.atan2(v[0] * fsign[i], -v[1])
            lean_f[i] = math.atan2(v[0], -v[1])
    out["chest"] = {"x": -np.clip(lean_s, -0.9, 0.9) * ws, "y": -np.clip(lean_f, -0.9, 0.9) * wf}
    # figure turns to the side when the video shows the dancer from the side
    out["yaw"] = (math.pi / 2) * fsign * ws
    # jumps: both feet rise above their usual level
    low = np.array([max(P(i, 15)[1] if C(i, 15) > 0.2 else 0.0, P(i, 16)[1] if C(i, 16) > 0.2 else 0.0) for i in range(n)])
    body = np.array([max(abs(P(i, 15)[1] - P(i, 0)[1]) if C(i, 15) > 0.2 else 0.0, 1e-3) for i in range(n)])
    h_px = float(np.median(body[body > 1e-2])) if np.any(body > 1e-2) else 1.0
    base = float(np.percentile(low[low > 0], 85)) if np.any(low > 0) else 0.0
    out["z"] = np.clip((base - low) / max(h_px, 1e-3) * 1.7, 0.0, 0.9) * (low > 0)
    res = {}
    for k, v in out.items():
        if isinstance(v, dict):
            res[k] = {ax: [round(float(t), 3) for t in _smooth(arr, 3)] for ax, arr in v.items()}
        else:
            res[k] = [round(float(t), 3) for t in _smooth(v, 3)]
    return res



def _clean_tracks(raw, min_len=8, keep=4):
    """raw: {id: [(t, x, y, up, kp17 or None), ...]} -> up to `keep` longest tracks, gaps filled, smoothed.
    Each track also carries the whole skeleton ('kp': per frame 17 x [x, y, conf], picture units 0..1) and figure angles ('joints')."""
    tracks = []
    for tid, pts in raw.items():
        if len(pts) < min_len:
            continue
        pts = sorted(pts, key=lambda p: p[0])
        t = np.array([p[0] for p in pts])
        grid = np.arange(t[0], t[-1] + 1e-6, 1.0 / HZ)
        x = _smooth(np.interp(grid, t, [p[1] for p in pts]))
        y = _smooth(np.interp(grid, t, [p[2] for p in pts]))
        up = _smooth(np.interp(grid, t, [p[3] for p in pts]))
        tr = {"id": tid, "t0": float(grid[0]), "t": [round(float(v), 2) for v in grid], "x": [round(float(v), 4) for v in x],
              "y": [round(float(v), 4) for v in y], "arms_up": [round(float(v), 3) for v in up]}
        have = [(p[0], p[4]) for p in pts if len(p) > 4 and p[4] is not None]
        if len(have) >= min_len:
            ht = np.array([h[0] for h in have])
            arr = np.array([h[1] for h in have], float)             # (m, 17, 3)
            kp = np.zeros((len(grid), 17, 3))
            for j in range(17):
                kp[:, j, 0] = _smooth(np.interp(grid, ht, arr[:, j, 0]))
                kp[:, j, 1] = _smooth(np.interp(grid, ht, arr[:, j, 1]))
                kp[:, j, 2] = np.interp(grid, ht, arr[:, j, 2])
            tr["kp"] = [[[round(float(a), 4), round(float(b), 4), round(float(c), 2)] for a, b, c in fr] for fr in kp]
            tr["rig"] = rig_angles(kp)
            ang = _joint_angles(kp)
            tr["joints"] = {k: [round(float(_smooth(v, 3)[i]), 3) for i in range(len(v))] for k, v in ang.items()}
        tracks.append(tr)
    tracks.sort(key=lambda r: -len(r["t"]))
    return tracks[:keep]


def export_pose_csv(motion, path):
    """Same table as the workshop notebook (frame, time_seconds, person, keypoint_id, keypoint, x, y, confidence); x, y are 0..1 of the picture."""
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_seconds", "person", "keypoint_id", "keypoint", "x", "y", "confidence"])
        for pi, tr in enumerate(motion.get("tracks", [])):
            for fi, fr in enumerate(tr.get("kp", [])):
                for j, (x, y, c) in enumerate(fr):
                    w.writerow([fi, tr["t"][fi], pi, j, COCO_KEYPOINTS[j], x, y, c])
    return path


def analyse_video(path, uid, out_dir, detector=None, max_seconds=90, n_key=6, log=_log):
    """
    One video -> {'video': summary, 'motion': tracks + energy + brightness, 'keyframes': [{'time','thumb','lighting'}]}.
    detector(frame_bgr) -> people (see yolo_pose_detector). Without a detector only light and activity are read.
    """
    import cv2
    out_dir = Path(out_dir)
    (out_dir / "video_frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = n_total / fps if n_total else 0.0
    span = min(duration or max_seconds, max_seconds)
    step = max(1, int(round(fps / HZ)))
    times, bright, energy, raw, prev = [], [], [], {}, None
    frames_for_key = {}
    key_times = [span * (k + 0.5) / n_key for k in range(n_key)]
    key_done = set()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if t > span:
            break
        if idx % step == 0:
            h0, w0 = frame.shape[:2]
            sc = 640.0 / max(w0, 1)
            small = cv2.resize(frame, (640, max(1, int(h0 * sc)))) if sc < 1 else frame
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype("float32") / 255.0
            times.append(t)
            bright.append(float(grey.mean()))
            energy.append(float(np.abs(grey - prev).mean()) if prev is not None and prev.shape == grey.shape else 0.0)
            prev = grey
            if detector is not None:
                H, W = small.shape[:2]
                for p in detector(small):
                    x0, y0, x1, y1 = p["box"]
                    kpn = [[j[0] / W, j[1] / H, j[2]] for j in p["kp"]] if p.get("kp") else None
                    raw.setdefault(p["id"], []).append((t, (x0 + x1) / 2 / W, y1 / H, p["arms_up"], kpn))
            for ki, kt in enumerate(key_times):
                if ki not in key_done and t >= kt:
                    key_done.add(ki)
                    frames_for_key[ki] = (t, small.copy())
        idx += 1
    cap.release()
    if len(times) < 3:
        raise RuntimeError("video too short or unreadable")
    keyframes = []
    for ki in sorted(frames_for_key):
        t, fr = frames_for_key[ki]
        thumb = out_dir / "video_frames" / f"{uid}_k{ki}.jpg"
        cv2.imwrite(str(thumb), fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        try:
            lighting = sf.analyse_image(thumb)
            lighting = lighting.get("lighting", lighting)
        except Exception as exc:
            log(f"  light read failed for {thumb.name}: {type(exc).__name__}")
            lighting = None
        keyframes.append({"time": round(t, 2), "thumb": f"atlas/video_frames/{uid}_k{ki}.jpg", "lighting": lighting})
    tracks = _clean_tracks(raw)
    en = np.array(energy)
    en = en / (np.percentile(en, 95) + 1e-6) if len(en) else en
    mean_energy = float(np.clip(en.mean(), 0, 1)) if len(en) else 0.0
    people = len(tracks)
    summary = {"duration": round(duration, 1), "analysed_seconds": round(span, 1), "fps": round(fps, 1), "people": people,
               "pose_used": detector is not None, "activity": round(mean_energy, 3), "brightness": round(float(np.mean(bright)), 3),
               "activity_label": "still" if mean_energy < 0.25 else "slow" if mean_energy < 0.5 else "lively" if mean_energy < 0.75 else "frantic",
               "brightness_label": "dark" if np.mean(bright) < 0.25 else "mid" if np.mean(bright) < 0.5 else "bright"}
    motion = {"hz": HZ, "duration": round(span, 2), "tracks": tracks, "energy": [round(float(v), 3) for v in en],
              "brightness": [round(float(v), 3) for v in bright]}
    return {"video": summary, "motion": motion, "keyframes": keyframes}


def skeleton_overlay(video_path, motion, out_path, max_seconds=30):
    """Draws the saved skeleton (5 Hz, from analyse_video) on the source video and writes an mp4 (mp4v, plays in VLC / Windows Media Player)."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    colours = [(0, 255, 255), (255, 160, 0), (0, 200, 0), (200, 0, 200)]
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok or idx / fps > max_seconds:
            break
        t = idx / fps
        for ti, tr in enumerate(motion.get("tracks", [])):
            if "kp" not in tr or t < tr["t"][0] or t > tr["t"][-1]:
                continue
            j = min(len(tr["kp"]) - 1, int(round((t - tr["t"][0]) * motion["hz"])))
            kp, col = tr["kp"][j], colours[ti % 4]
            for a, b in BONES:
                if kp[a][2] > 0.2 and kp[b][2] > 0.2:
                    cv2.line(fr, (int(kp[a][0] * W), int(kp[a][1] * H)), (int(kp[b][0] * W), int(kp[b][1] * H)), col, 3, cv2.LINE_AA)
            for x, y, c in kp:
                if c > 0.2:
                    cv2.circle(fr, (int(x * W), int(y * H)), 4, (255, 255, 255), -1, cv2.LINE_AA)
        wr.write(fr)
        idx += 1
    cap.release()
    wr.release()
    return Path(out_path)


def auto_tags(summary, extra=()):
    tags = [summary["activity_label"], summary["brightness_label"]]
    n = summary["people"]
    if summary["pose_used"]:
        tags.append("no people found" if n == 0 else "solo" if n == 1 else "duet" if n == 2 else "ensemble")
    tags += [e for e in extra if e]
    return tags


def clip_for_videos(project, items, log=_log):
    """Mean CLIP image vector of the key frames per video + zero-shot kind of show. Same CLIP as the pictures so one text query fits all."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    project = Path(project)
    data = json.loads((project / "atlas" / "items.json").read_text())
    name = data.get("models", {}).get("clip")
    if not name:
        log("No CLIP model in the picture catalogue; videos will be searched by words only.")
        return None, None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, proc = CLIPModel.from_pretrained(name).to(dev).eval(), CLIPProcessor.from_pretrained(name)
    vecs, kinds = [], []
    with torch.no_grad():
        t = model.get_text_features(**proc(text=ZERO_SHOT_KINDS, return_tensors="pt", padding=True).to(dev))
        t = t if torch.is_tensor(t) else t.pooler_output
        t = torch.nn.functional.normalize(t, dim=-1)
        for it in items:
            ims = [Image.open(project / k["thumb"]).convert("RGB") for k in it["keyframes"]]
            e = model.get_image_features(**proc(images=ims, return_tensors="pt").to(dev))
            e = e if torch.is_tensor(e) else e.pooler_output
            e = torch.nn.functional.normalize(e, dim=-1)
            m = torch.nn.functional.normalize(e.mean(dim=0, keepdim=True), dim=-1)
            vecs.append(m[0].cpu().numpy())
            z = (100.0 * m @ t.T).softmax(dim=-1)[0]
            kinds.append([ZERO_SHOT_KINDS[i] for i in z.topk(2).indices.tolist() if z[i] > 0.2])
    return name, (np.array(vecs, dtype="float32"), kinds)


def build_videos(project, use_pose=True, use_clip=True, max_videos=200, log=_log, detector=None):
    """Analyse every video in raw/videos and write atlas/videos.json, atlas/motion/<uid>.json, atlas/emb_clipvid.npy."""
    project = Path(project)
    index = index_local_folder(project)[:max_videos]
    if not index:
        raise RuntimeError("No videos found. Run download_videos() or put some into raw/videos.")
    atlas = project / "atlas"
    (atlas / "motion").mkdir(parents=True, exist_ok=True)
    if detector is None and use_pose:
        try:
            detector = yolo_pose_detector()
        except Exception as exc:
            log(f"Pose analysis skipped ({type(exc).__name__}: {str(exc)[:100]}). Only light and activity are read.")
    items = []
    for k, rec in enumerate(index):
        uid = f"v{k + 1:04d}"
        log(f"[{k + 1}/{len(index)}] {rec['title'][:60]}")
        if detector is not None and hasattr(detector, "reset"):
            detector.reset()
        try:
            res = analyse_video(project / rec["file"], uid, atlas, detector=detector, log=log)
        except Exception as exc:
            log(f"  skipped: {type(exc).__name__}: {str(exc)[:100]}")
            continue
        (atlas / "motion" / f"{uid}.json").write_text(json.dumps(res["motion"]))
        if any("kp" in tr for tr in res["motion"]["tracks"]):
            export_pose_csv(res["motion"], atlas / "motion" / f"{uid}_pose.csv")
        v = res["video"]
        items.append({"uid": uid, "medium": "video", "title": rec["title"], "description": rec.get("description", ""),
                      "tags": list(dict.fromkeys(list(rec.get("tags", [])) + auto_tags(v))), "source": rec.get("source", ""),
                      "page_url": rec.get("page_url", ""), "file": rec["file"], "license": rec.get("license", ""),
                      "video": v, "keyframes": res["keyframes"], "motion_file": f"atlas/motion/{uid}.json", "choreographer": rec.get("choreographer", ""),
                      "info": f"{v['activity_label']}, {v['brightness_label']}, {v['people']} person track(s), {v['duration']:.0f} s"})
    emb = None
    if use_clip and items:
        try:
            name, pack = clip_for_videos(project, items, log)
            if pack:
                emb, kinds = pack
                for it, kk in zip(items, kinds):
                    it["tags"] = list(dict.fromkeys(it["tags"] + kk))
                np.save(atlas / "emb_clipvid.npy", emb)
                log("CLIP vectors saved for the videos.")
        except Exception as exc:
            log(f"CLIP for videos skipped ({type(exc).__name__}: {str(exc)[:100]})")
    if emb is None and (atlas / "emb_clipvid.npy").exists():
        (atlas / "emb_clipvid.npy").unlink()
    (atlas / "videos.json").write_text(json.dumps({"items": items}))
    log(f"{len(items)} video(s) in the catalogue.")
    return items


# ------------------------------------------------------------------ 3. motion -> stage
def stage_path(track, stage, seconds, stage_coords=False, start=None):
    """Resample a video track to the length of the scene and map it onto the stage floor (metres)."""
    t = np.array(track["t"], float)
    if len(t) < 2:
        return None
    if start is not None:                                  # a real-time excerpt of the video instead of squeezing the whole video
        grid = np.linspace(start, start + seconds, int(round(seconds * 10)) + 1)
    else:
        grid = np.linspace(t[0], t[-1], int(round(seconds * 10)) + 1)
    x = np.interp(grid, t, track["x"])
    y = np.interp(grid, t, track["y"])
    up = np.interp(grid, t, track["arms_up"])
    limbs = {}
    for k, v in (track.get("joints") or {}).items():
        limbs[k] = np.interp(grid, t, v).tolist()
    rg = track.get("rig")
    if rg:
        rs = {k: {ax: np.interp(grid, t, v).tolist() for ax, v in rg[k].items()} for k in RIG_PARTS}
        rs["yaw"] = np.interp(grid, t, rg["yaw"]).tolist()
        rs["z"] = np.interp(grid, t, rg["z"]).tolist()
        limbs["rig"] = rs
    if track.get("pose3d"):                                # 3D joints from MotionBERT (pose3d.py): the direction of every bone of the figure
        import human_rig
        import pose3d
        d, ok = pose3d.dirs_from_3d(np.array(track["pose3d"], float), human_rig.BONES)
        di = np.stack([[np.interp(grid, t, d[:, b, c]) for c in range(3)] for b in range(d.shape[1])]).transpose(2, 0, 1)   # (grid, bones, 3)
        di = di / np.maximum(np.linalg.norm(di, axis=-1, keepdims=True), 1e-6)
        limbs["d3"] = [[[round(float(v), 4) for v in di[g, b]] if ok[b] else None for b in range(di.shape[1])] for g in range(di.shape[0])]
    if stage_coords:                                       # saved choreography: already in metres
        return {"x": x.tolist(), "y": y.tolist(), "arms_up": up.tolist(), **limbs}
    xs = (x - 0.5) * stage["width"] * 0.85
    yn = np.clip((y - 0.4) / 0.6, 0.0, 1.0)             # feet low in the picture = near the audience
    ys = 1.0 + (1.0 - yn) * (stage["depth"] - 2.0)
    return {"x": xs.tolist(), "y": ys.tolist(), "arms_up": up.tolist(), **limbs}


def pick_window(track, seconds, mood="varied"):
    """Start time (s) of an excerpt of `seconds` taken from a long track: the most energetic, a calm one (not the stillest), or a middle one."""
    t = np.array(track["t"], float)
    if len(t) < 2 or t[-1] - t[0] <= seconds * 1.1:
        return None
    if track.get("kp"):
        kp = np.array(track["kp"], float)[:, :, :2]
        act = np.r_[0.0, np.abs(np.diff(kp, axis=0)).mean(axis=(1, 2))]
    else:
        act = np.r_[0.0, np.hypot(np.diff(track["x"]), np.diff(track["y"]))]
    n = max(2, int(round(seconds * HZ)))
    if len(act) <= n:
        return None
    cs = np.r_[0.0, np.cumsum(act)]
    score = (cs[n:] - cs[:-n]) / n                           # mean activity of every window
    if mood == "energetic":
        k = int(np.argmax(score))
    elif mood == "calm":
        k = int(np.argsort(score)[int(len(score) * 0.3)])        # a quiet part, but not the one where the dancer stands still
    else:
        k = int(np.argsort(score)[len(score) // 2])
    return float(t[k])
