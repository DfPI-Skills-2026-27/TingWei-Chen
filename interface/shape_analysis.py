"""
Finer reading of a drawing: stairs (count the steps), columns, a revolve profile for sculptures,
and a costume model (silhouette bands + colours) for the mannequin.

Everything is plain numpy / scipy / Pillow, so it also runs where SAM and CLIP are not installed.
These are heuristics on drawings. They can be wrong, so the interface lets you overrule a role and the step count.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import stage_features as sf

LUMA = np.array([0.2126, 0.7152, 0.0722])


def _hex(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in c)


def _crop(rgb, mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return rgb, mask
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def row_stats(rgb, mask, n=24):
    """Width fraction and median colour for n horizontal slices of a cropped mask (top to bottom)."""
    h, w = mask.shape
    out = []
    edges = np.linspace(0, h, n + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        b = max(b, a + 1)
        m = mask[a:b]
        cols = m.any(axis=0)
        width = float(cols.sum()) / max(w, 1)
        if m.sum() > 0:
            col = np.median(rgb[a:b][m], axis=0)
        else:
            col = np.array([0.5, 0.5, 0.5])
        out.append((width, col))
    return out


def profile(rgb, mask, n=14):
    """Revolve profile for sculptures: [[t, width_fraction, hex], ...], t=0 at the bottom, 1 at the top."""
    c_rgb, c_mask = _crop(rgb, mask)
    st = row_stats(c_rgb, c_mask, n)[::-1]
    return [[round(i / max(n - 1, 1), 3), round(w, 3), _hex(c)] for i, (w, c) in enumerate(st)]


def detect_steps(rgb, mask):
    """
    Count the steps of a stair drawing. Each tread/riser change makes a horizontal edge, so the strength of
    horizontal edges per row has regular peaks. Returns 0 when the pattern is not regular enough.
    """
    c_rgb, c_mask = _crop(rgb, mask)
    h, w = c_mask.shape
    if h < 24 or w < 24:
        return 0
    gray = c_rgb.mean(axis=2)
    gy = np.abs(np.diff(gray, axis=0))
    inside = c_mask[1:] & c_mask[:-1]
    num = (gy * inside).sum(axis=1)
    den = np.maximum(inside.sum(axis=1), 1)
    e = ndi.gaussian_filter1d(num / den, max(1.0, h / 90.0))
    # shape signal: width of the silhouette also steps up on a staircase
    widths = c_mask.sum(axis=1)[1:] / max(w, 1)
    sig = e / (e.max() + 1e-6)
    min_dist = max(3, int(h / 16))
    thr = sig.mean() + 0.35 * sig.std()
    peaks = [i for i in range(1, len(sig) - 1) if sig[i] >= sig[i - 1] and sig[i] > sig[i + 1] and sig[i] > thr]
    keep = []
    for i in sorted(peaks, key=lambda k: -sig[k]):
        if all(abs(i - j) >= min_dist for j in keep):
            keep.append(i)
    keep.sort()
    if len(keep) < 3:
        return 0
    gaps = np.diff(keep)
    cv = float(gaps.std() / max(gaps.mean(), 1e-6))
    if cv > 0.45:
        return 0
    n = int(np.clip(len(keep), 3, 12))
    return n


def row_width_profile(mask):
    c_mask = mask[np.ix_(mask.any(axis=1), mask.any(axis=0))]
    if c_mask.size == 0:
        return np.ones(2)
    return c_mask.sum(axis=1) / max(c_mask.shape[1], 1)


def refine_role(role, bbox, mask, rgb, img_aspect=1.0):
    """Return (role, steps). Stairs and columns are found among the pieces that look like platforms or scenery."""
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    steps = 0
    px_ratio = (h / max(w, 1e-6)) / max(img_aspect, 1e-6)   # height over width in pixels
    if role in ("backdrop", "hanging"):
        return role, 0
    if role in ("platform", "scenery", "sculpture") and y1 > 0.45 and w > 0.12:
        steps = detect_steps(rgb, mask)
        if steps >= 3:
            return "stairs", steps
    wp = row_width_profile(mask)
    if px_ratio > 3.0 and 0.1 < (x0 + x1) / 2 < 0.9:
        mid = wp[len(wp) // 8: len(wp) - len(wp) // 8] if len(wp) > 16 else wp
        if mid.size and mid.std() / max(mid.mean(), 1e-6) < 0.3:
            return "column", 0
    return role, 0


# ---------------------------------------------------------------- costume model
def _skin_like(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    return (r > g) & (g > b * 0.9) & (sat > 0.15) & (sat < 0.62) & (mx > 0.45) & ((r - b) > 0.12)


def _runs(row):
    d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
    return int((d == 1).sum())


def costume_model(rgb, mask, height=1.75, raw=None):
    """
    Read a costume drawing as a body with a garment. All sizes are in metres for a 1.75 m figure.
    Returns bands (fractions from the top), colours and a garment profile (rings) for the mannequin.
    """
    c_rgb, c_mask = _crop(rgb, mask)
    h, w = c_mask.shape
    widths = c_mask.sum(axis=1).astype(float)
    wf = ndi.gaussian_filter1d(widths / max(h, 1), max(1.0, h / 80.0))   # width in figure heights, per row
    t = np.arange(h) / max(h - 1, 1)

    def pick(lo, hi, fn):
        a, b = int(lo * h), max(int(hi * h), int(lo * h) + 2)
        seg = wf[a:b]
        return a + int(fn(seg)) if seg.size else a

    neck_row = pick(0.07, 0.26, np.argmin)
    neck_t = float(np.clip(neck_row / h, 0.1, 0.24))
    sh_row = pick(neck_t, min(neck_t + 0.14, 0.45), np.argmax)
    sh_t = float(np.clip(sh_row / h, neck_t + 0.03, 0.42))
    waist_row = pick(sh_t + 0.08, 0.62, np.argmin)
    waist_t = float(np.clip(waist_row / h, sh_t + 0.1, 0.62))

    # legs: two separate runs near the bottom means trousers, one block means a skirt or a robe
    lo, hi = int(0.72 * h), int(0.96 * h)
    leg_src = c_mask
    if raw is not None:
        _, leg_src = _crop(rgb, mask)
        ys, xs = np.where(mask)
        leg_src = (raw & mask)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    two = [(_runs(ndi.binary_opening(leg_src[r:r + 1], np.ones((1, 3), bool))[0]) >= 2) for r in range(lo, max(hi, lo + 1))]
    legs = bool(np.mean(two) > 0.55) if two else False

    def band_colour(t0, t1, centre=0.6, mask_extra=None):
        a, b = int(t0 * h), max(int(t1 * h), int(t0 * h) + 1)
        m = c_mask[a:b].copy()
        if centre < 1.0:
            cut = np.zeros_like(m)
            for r in range(m.shape[0]):
                xs = np.where(m[r])[0]
                if len(xs):
                    mid, half = (xs.min() + xs.max()) / 2.0, (xs.max() - xs.min()) / 2.0 * centre
                    cut[r, int(max(0, mid - half)): int(mid + half) + 1] = True
            m &= cut
        if mask_extra is not None:
            m &= mask_extra[a:b]
        if m.sum() < 12:
            return None
        return np.median(c_rgb[a:b][m], axis=0)

    skin_mask = _skin_like(c_rgb) & c_mask
    head_a, head_b = 0, int(neck_t * h)
    head_skin = skin_mask[head_a:head_b]
    skin = np.median(c_rgb[head_a:head_b][head_skin], axis=0) if head_skin.sum() > 25 else None
    if skin is None and skin_mask.sum() > 60:
        skin = np.median(c_rgb[skin_mask], axis=0)
    if skin is None:
        skin = np.array([0.85, 0.72, 0.6])
    top = c_rgb[: max(int(neck_t * h * 0.45), 2)][c_mask[: max(int(neck_t * h * 0.45), 2)]]
    hair = np.median(top, axis=0) if len(top) > 20 else np.array([0.2, 0.15, 0.12])
    if np.linalg.norm(hair - skin) < 0.12:
        hair = np.clip(skin * 0.55, 0, 1)

    torso = band_colour(sh_t + 0.02, waist_t, 0.5) if True else None
    torso = torso if torso is not None else np.array([0.5, 0.5, 0.55])
    lower = band_colour(waist_t + 0.05, 0.9, 0.7)
    lower = lower if lower is not None else torso
    hem = band_colour(0.84, 0.97, 0.8)
    hem = hem if hem is not None else lower
    shoe = band_colour(0.95, 1.0, 1.0)
    shoe = shoe if shoe is not None else np.array([0.15, 0.13, 0.12])
    # sleeves: pixels left and right of the torso in the shoulder band
    sleeve_mask = np.zeros_like(c_mask)
    for r in range(int(sh_t * h), int(waist_t * h)):
        xs = np.where(c_mask[r])[0]
        if len(xs) > 10:
            mid, half = (xs.min() + xs.max()) / 2.0, (xs.max() - xs.min()) / 2.0
            sleeve_mask[r, xs[(abs(xs - mid) > half * 0.78)]] = True
    sleeve = band_colour(sh_t, waist_t, 1.0, sleeve_mask)
    sleeve = sleeve if sleeve is not None else torso
    leg = band_colour(0.66, 0.92, 0.7) if legs else None
    leg = leg if leg is not None else lower

    # garment rings from the width of the silhouette (in metres), colour from the same row
    px_to_m = height / max(h, 1)
    shoulder_r = float(np.clip(wf[sh_row] * h * px_to_m / 2.0 * 0.62, 0.17, 0.26))
    waist_r = float(np.clip(wf[waist_row] * h * px_to_m / 2.0 * 0.62, 0.12, 0.22))
    rings, mats = [], []

    def mat_index(col):
        hx = _hex(col)
        if hx not in mats:
            mats.append(hx)
        return mats.index(hx)

    top_t = sh_t - 0.02
    z_top = height * (1.0 - top_t)
    z_waist = height * (1.0 - waist_t)
    hem_t = 0.97 if not legs else 0.5
    n_skirt = 7
    rings.append((z_top, shoulder_r * 0.9, shoulder_r * 0.55, mat_index(torso)))
    rings.append((height * (1.0 - (sh_t + waist_t) / 2.0), (shoulder_r + waist_r) / 2.0, (shoulder_r + waist_r) / 2.0 * 0.62, mat_index(torso)))
    rings.append((z_waist, waist_r, waist_r * 0.65, mat_index(torso)))
    lower_end = hem_t if not legs else min(waist_t + 0.1, 0.62)
    for k in range(1, n_skirt + 1):
        tt = waist_t + (lower_end - waist_t) * k / n_skirt
        row = int(np.clip(tt * h, 0, h - 1))
        wm = float(np.clip(wf[row] * h * px_to_m / 2.0 * 0.85, waist_r, 0.95))
        a, b = max(0, row - max(1, h // 40)), min(h, row + max(2, h // 40))
        cols = np.where(c_mask[a:b].any(axis=0))[0]
        if len(cols) > 0:
            col = band_colour(max(0, tt - 0.02), min(1, tt + 0.02), 0.6)
        else:
            col = None
        col = col if col is not None else lower
        # drawn sleeves/arms near the skirt widen the row: keep the flare smooth and monotone
        prev = rings[-1][1]
        wm = float(np.clip(wm, prev * 0.8, prev * 1.6 + 0.03))
        rings.append((height * (1.0 - tt), wm, wm * 0.7, mat_index(col)))
    return {
        "height": height, "legs": legs,
        "bands": {"neck": round(neck_t, 3), "shoulder": round(sh_t, 3), "waist": round(waist_t, 3)},
        "skin": _hex(skin), "hair": _hex(hair), "torso": _hex(torso), "sleeve": _hex(sleeve),
        "lower": _hex(lower), "leg": _hex(leg), "hem": _hex(hem), "shoe": _hex(shoe),
        "shoulder_r": shoulder_r, "waist_r": waist_r,
        "garment": "trousers" if legs else ("robe" if rings[-1][1] > 0.55 else "dress"),
        "rings": [[round(float(z), 3), round(float(rx), 3), round(float(ry), 3), int(mi)] for z, rx, ry, mi in rings],
        "mats": mats,
    }


def costume_overlay(rgb, mask, model, path, size=420):
    """Picture of what was read: silhouette, the head/shoulder/waist lines and the colour swatches."""
    c_rgb, c_mask = _crop(rgb, mask)
    h, w = c_mask.shape
    im = Image.fromarray((np.clip(c_rgb, 0, 1) * 255).astype(np.uint8))
    shade = np.where(c_mask[..., None], 1.0, 0.35)
    im = Image.fromarray((np.asarray(im) * shade).astype(np.uint8))
    sc = size / float(max(h, 1))
    im = im.resize((max(1, int(w * sc)), size), Image.LANCZOS)
    pad = 120
    canvas = Image.new("RGB", (im.size[0] + pad, size), (20, 24, 32))
    canvas.paste(im, (0, 0))
    d = ImageDraw.Draw(canvas)
    for name, t, col in (("neck", model["bands"]["neck"], (255, 200, 80)), ("shoulder", model["bands"]["shoulder"], (90, 200, 255)),
                         ("waist", model["bands"]["waist"], (255, 110, 150))):
        y = int(t * size)
        d.line([(0, y), (im.size[0], y)], fill=col, width=2)
        d.text((im.size[0] + 6, max(0, y - 6)), name, fill=col)
    sw = [("skin", model["skin"]), ("hair", model["hair"]), ("torso", model["torso"]), ("sleeve", model["sleeve"]),
          ("lower", model["lower"]), ("hem", model["hem"]), ("shoe", model["shoe"])]
    for i, (name, hx) in enumerate(sw):
        y = 12 + 22 * i + int(size * 0.5)
        d.rectangle([im.size[0] + 6, y, im.size[0] + 28, y + 16], fill=hx)
        d.text((im.size[0] + 34, y + 2), name, fill=(220, 224, 232))
    d.text((im.size[0] + 6, size - 16), model["garment"] + (" + legs" if model["legs"] else ""), fill=(220, 224, 232))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return str(path)


def wrap_texture(rgb, mask, path):
    """
    Tight crop of the figure with the background replaced by the nearest figure colour, so the picture can be wrapped
    on the 3D mannequin without transparent holes at the edges. Returns {'path', 'aspect'} (aspect = width / height).
    """
    c_rgb, c_mask = _crop(rgb, mask)
    idx = ndi.distance_transform_edt(~c_mask, return_distances=False, return_indices=True)
    filled = c_rgb[idx[0], idx[1]]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(filled, 0, 1) * 255).astype(np.uint8)).save(path)
    h, w = c_mask.shape
    mpath = Path(str(path).replace(".png", "_mask.png"))
    Image.fromarray((c_mask * 255).astype(np.uint8)).save(mpath)
    return {"path": str(Path(path).resolve()), "aspect": float(w) / max(h, 1), "mask_path": str(mpath.resolve())}
