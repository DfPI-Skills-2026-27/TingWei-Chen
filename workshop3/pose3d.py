"""
3D pose from the YOLO 2D skeleton, with MotionBERT (a transformer that lifts a 2D skeleton sequence to 3D).

The YOLO step (video_catalog.py) saves, for every person, the 17 COCO keypoints per time step (track["kp"], x and y are 0..1 of the picture).
This module takes those 2D keypoints, converts them to the Human3.6M joint order, lets MotionBERT estimate the depth of every joint and
stores the result in the same motion file as track["pose3d"] (17 x 3 numbers per time step: x right, y down, z away from the camera).

From the 3D joints we get the DIRECTION of every bone of the figure (dirs_from_3d). The stage uses these directions for the Mixamo model
instead of angles guessed from the flat picture, so arms and legs can point to or away from the audience.

Nothing here runs unless you call add_pose3d (notebook section 6f). The rest of the project works without it.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO_ZIP = "https://github.com/Walter0807/MotionBERT/archive/refs/heads/main.zip"
CONFIG = "configs/pose3d/MB_ft_h36m_global_lite.yaml"
CKPT_REL = "checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin"
HF_REPO = "walterzhu/MotionBERT"

# COCO order: 0 nose, 1 l.eye, 2 r.eye, 3 l.ear, 4 r.ear, 5 l.shoulder, 6 r.shoulder, 7 l.elbow, 8 r.elbow, 9 l.wrist, 10 r.wrist,
#             11 l.hip, 12 r.hip, 13 l.knee, 14 r.knee, 15 l.ankle, 16 r.ankle
# H36M order: 0 pelvis, 1 r.hip, 2 r.knee, 3 r.ankle, 4 l.hip, 5 l.knee, 6 l.ankle, 7 spine, 8 thorax, 9 neck/nose, 10 head,
#             11 l.shoulder, 12 l.elbow, 13 l.wrist, 14 r.shoulder, 15 r.elbow, 16 r.wrist


def coco_to_h36m(kp):
    """kp: (T, 17, 3) COCO keypoints (x, y, confidence) -> (T, 17, 3) in the Human3.6M order."""
    kp = np.asarray(kp, float)
    out = np.zeros_like(kp)
    out[:, 0] = (kp[:, 11] + kp[:, 12]) / 2.0                   # pelvis
    out[:, 1], out[:, 2], out[:, 3] = kp[:, 12], kp[:, 14], kp[:, 16]
    out[:, 4], out[:, 5], out[:, 6] = kp[:, 11], kp[:, 13], kp[:, 15]
    out[:, 8] = (kp[:, 5] + kp[:, 6]) / 2.0                     # thorax
    out[:, 7] = (out[:, 0] + out[:, 8]) / 2.0                   # spine
    out[:, 9] = kp[:, 0]                                        # nose
    out[:, 10] = (kp[:, 1] + kp[:, 2]) / 2.0                    # head (between the eyes)
    out[:, 11], out[:, 12], out[:, 13] = kp[:, 5], kp[:, 7], kp[:, 9]
    out[:, 14], out[:, 15], out[:, 16] = kp[:, 6], kp[:, 8], kp[:, 10]
    out[:, :, 2] = np.minimum(out[:, :, 2], 1.0)
    return out


def crop_scale(h36, aspect):
    """The same normalisation as the MotionBERT demo: the skeleton box of the whole clip is scaled to -1..1. aspect = picture width / height."""
    p = np.array(h36, float)
    p[:, :, 0] *= float(aspect)                                 # x and y of the picture are fractions, make them the same unit
    valid = p[p[:, :, 2] > 0.05][:, :2]
    if len(valid) == 0:
        return p
    x0, y0 = valid.min(axis=0)
    x1, y1 = valid.max(axis=0)
    scale = max(x1 - x0, y1 - y0, 1e-6)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    p[:, :, 0] = (p[:, :, 0] - cx) / scale * 2.0
    p[:, :, 1] = (p[:, :, 1] - cy) / scale * 2.0
    return p


def upsample(kp, t, target_hz=30.0):
    """MotionBERT was trained on fast video; the saved keypoints are few per second, so they are interpolated first."""
    t = np.asarray(t, float)
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / target_hz)
    out = np.zeros((len(grid),) + kp.shape[1:])
    for j in range(kp.shape[1]):
        for c in range(kp.shape[2]):
            out[:, j, c] = np.interp(grid, t, kp[:, j, c])
    return out, grid


# ---------------------------------------------------------------- the model
def ensure_repo(base):
    """Downloads the MotionBERT code (a zip from GitHub, no git needed) into base/MotionBERT and returns that folder."""
    base = Path(base)
    repo = base / "MotionBERT"
    if (repo / "lib" / "model" / "DSTformer.py").exists():
        return repo
    import urllib.request
    base.mkdir(parents=True, exist_ok=True)
    z = base / "MotionBERT-main.zip"
    print("Downloading the MotionBERT code ...")
    urllib.request.urlretrieve(REPO_ZIP, str(z))
    with zipfile.ZipFile(z) as f:
        f.extractall(base)
    src = base / "MotionBERT-main"
    if src.exists():
        src.rename(repo)
    z.unlink()
    return repo


def ensure_checkpoint(repo, ckpt=None):
    """The weights of the lite model (a few hundred MB). If the automatic download fails, download best_epoch.bin by hand and give its path."""
    if ckpt and Path(ckpt).exists():
        return Path(ckpt)
    target = Path(repo) / CKPT_REL
    if target.exists():
        return target
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=HF_REPO, filename=CKPT_REL, local_dir=str(repo))
        return Path(p)
    except Exception as exc:
        raise FileNotFoundError(
            "The MotionBERT weights could not be downloaded automatically (%s: %s).\n"
            "Download the file 'FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin' (see the MotionBERT page on GitHub, section pose3d), "
            "put it in %s and run this cell again, or pass ckpt=<path of the file>." % (type(exc).__name__, str(exc)[:80], target.parent))


class MotionBertLifter:
    def __init__(self, base_dir, ckpt=None, device="cpu"):
        import torch
        self.torch = torch
        repo = ensure_repo(base_dir)
        sys.path.insert(0, str(repo))
        try:
            from lib.utils.tools import get_config
            from lib.utils.learning import load_backbone
        except ImportError as exc:
            raise ImportError("MotionBERT needs more packages: run  pip install timm easydict pyyaml  (%s)" % exc)
        args = get_config(str(repo / CONFIG))
        model = load_backbone(args)
        ck = torch.load(str(ensure_checkpoint(repo, ckpt)), map_location="cpu")
        sd = ck.get("model_pos", ck)
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
        self.model = model.to(device).eval()
        self.device = device

    def __call__(self, x, window=243):
        """x: (T, 17, 3) normalised H36M keypoints -> (T, 17, 3) 3D joints (root relative)."""
        torch = self.torch
        T = len(x)
        out = np.zeros((T, 17, 3))
        cnt = np.zeros(T)
        step = max(window // 2, 1)
        starts = list(range(0, max(T - window, 0) + 1, step))
        if starts[-1] + window < T:
            starts.append(T - window)
        with torch.no_grad():
            for s0 in starts:
                seg = x[s0:s0 + window]
                y = self.model(torch.from_numpy(seg[None].astype(np.float32)).to(self.device))[0].cpu().numpy()
                y = y - y[:, :1]                                      # root relative
                w = np.ones(len(seg))
                out[s0:s0 + len(seg)] += y * w[:, None, None]
                cnt[s0:s0 + len(seg)] += w
        return out / np.maximum(cnt, 1)[:, None, None]


# ---------------------------------------------------------------- 3D joints -> bone directions of the figure
def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-6)


# bone: (from joint, to joint) in the H36M order; the feet keep the rest direction (flat on the floor)
BONE_JOINTS = {
    "Spine": (0, 7), "Spine1": (0, 8), "Spine2": (7, 8),
    "LeftArm": (11, 12), "LeftForeArm": (12, 13), "RightArm": (14, 15), "RightForeArm": (15, 16),
    "LeftUpLeg": (4, 5), "LeftLeg": (5, 6), "LeftFoot": None, "RightUpLeg": (1, 2), "RightLeg": (2, 3), "RightFoot": None,
}


def dirs_from_3d(p3, bones):
    """p3: (T, 17, 3) with x right, y down, z away from the camera. Returns (T, len(bones), 3) directions in the figure space
    (x right, y away from the audience, z up) and a mask with False for bones that keep their rest direction."""
    p = np.asarray(p3, float)
    f = np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)
    T = len(f)
    d = np.zeros((T, len(bones), 3))
    ok = np.zeros(len(bones), bool)
    for bi, b in enumerate(bones):
        jj = BONE_JOINTS.get(b)
        if jj is None:
            continue
        d[:, bi] = _unit(f[:, jj[1]] - f[:, jj[0]])
        ok[bi] = True
    for k in range(1, 3):                                       # light smoothing
        d[1:-1] = (d[:-2] + 2 * d[1:-1] + d[2:]) / 4.0 if len(d) > 2 else d[1:-1]
    for bi in range(len(bones)):
        if ok[bi]:
            d[:, bi] = _unit(d[:, bi])
    return d, ok


def lift_track(lifter, track, aspect=16 / 9.0, target_hz=30.0):
    """Returns the 3D joints (T, 17, 3) of one track on the time steps of the track."""
    kp = np.array(track["kp"], float)
    t = np.array(track["t"], float)
    up, grid = upsample(kp, t, target_hz)
    x = crop_scale(coco_to_h36m(up), aspect)
    y3 = lifter(x)
    out = np.zeros((len(t), 17, 3))
    for j in range(17):
        for c in range(3):
            out[:, j, c] = np.interp(t, grid, y3[:, j, c])
    return out


def add_pose3d(project, lifter, log=print, redo=False, min_conf=0.0):
    """Adds track['pose3d'] to every saved motion file of the project (atlas/motion/*.json). Returns how many tracks were lifted."""
    import cv2
    project = Path(project)
    done = 0
    vids = project / "atlas" / "videos.json"
    items = json.loads(vids.read_text())["items"] if vids.exists() else []
    for it in items:
        mf = it.get("motion_file")
        if not mf:
            continue
        path = project / mf
        mo = json.loads(path.read_text())
        aspect = 16 / 9.0
        cap = cv2.VideoCapture(str(project / it["file"]))
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        if w and h:
            aspect = float(w) / float(h)
        changed = False
        for ti, tr in enumerate(mo.get("tracks", [])):
            if not tr.get("kp") or (tr.get("pose3d") and not redo):
                continue
            try:
                p3 = lift_track(lifter, tr, aspect)
            except Exception as exc:
                log("  %s track %d skipped: %s: %s" % (it["title"][:30], ti, type(exc).__name__, str(exc)[:80]))
                continue
            tr["pose3d"] = [[[round(float(a), 3) for a in j] for j in fr] for fr in p3]
            changed = True
            done += 1
            log("  %s track %d: %d steps lifted to 3D" % (it["title"][:30], ti, len(p3)))
        if changed:
            path.write_text(json.dumps(mo))
    return done
