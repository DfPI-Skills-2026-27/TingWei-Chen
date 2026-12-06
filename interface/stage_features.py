"""
Lighting and set-design features for stage images.

Only numpy, scipy, matplotlib and Pillow are needed, so the same code
runs in the notebook, in the web app and in tests. Everything here is a transparent
heuristic: the numbers describe pixels, they do not "understand" a stage. Check them
against the pictures.
"""
import colorsys
import warnings

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _kmeans(x, n, iters=25, seed=0):
    """Small numpy k-means (no scikit-learn, which some Windows policies block)."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), size=n, replace=False)].copy()
    for _ in range(iters):
        d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        new = centers.copy()
        for i in range(n):
            m = labels == i
            if m.any():
                new[i] = x[m].mean(axis=0)
        if np.allclose(new, centers):
            break
        centers = new
    d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1), centers
from matplotlib.colors import rgb_to_hsv

MAX_SIDE = 512
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# Hue ranges in degrees, named like lighting gels.
HUE_NAMES = [(15, "red"), (38, "orange"), (55, "amber"), (70, "yellow"), (160, "green"),
             (200, "cyan"), (255, "blue"), (290, "violet"), (345, "magenta"), (361, "red")]

GEL_HEX = {"red": "#C9402F", "orange": "#D9702A", "amber": "#E59A2B", "yellow": "#D8C23A",
           "green": "#4E9A71", "cyan": "#3AA6B0", "blue": "#3F6FB5", "violet": "#7E6BB5",
           "magenta": "#C1346F", "white": "#BFC3B8"}


def hue_name(deg):
    deg = float(deg) % 360.0
    for limit, name in HUE_NAMES:
        if deg < limit:
            return name
    return "red"


def load_rgb(path, max_side=MAX_SIDE):
    """Return (float RGB array in 0..1, original width, original height)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w0, h0 = im.size
        scale = max_side / float(max(w0, h0))
        if scale < 1.0:
            im = im.resize((max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))), Image.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0, w0, h0


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb)


def palette(rgb, k=5):
    flat = rgb.reshape(-1, 3)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(flat), size=min(4000, len(flat)), replace=False)
    sample = flat[idx]
    unique = np.unique(np.round(sample, 3), axis=0)
    n = int(min(k, len(unique)))
    if n < 2:
        return [_hex(sample.mean(axis=0))]
    labels, centers = _kmeans(sample, n)
    order = np.argsort(-np.bincount(labels, minlength=n))
    return [_hex(centers[i]) for i in order]


def colorfulness(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def gel_colour(hsv):
    """Dominant saturated hue, the closest thing a photo gives to a gel colour."""
    sat, val = hsv[..., 1], hsv[..., 2]
    mask = (sat > 0.35) & (val > 0.35)
    share = float(mask.mean())
    out = {"gel_share": share, "gel_name": "white", "gel_secondary": "", "gel_hue": None}
    if share < 0.04:
        return out
    hue = hsv[..., 0][mask] * 360.0
    weight = (sat * val)[mask]
    hist, edges = np.histogram(hue, bins=36, range=(0, 360), weights=weight)
    order = np.argsort(-hist)
    top = order[0]
    centre = (edges[top] + edges[top + 1]) / 2.0
    out["gel_hue"] = float(centre)
    out["gel_name"] = hue_name(centre)
    for j in order[1:4]:
        c2 = (edges[j] + edges[j + 1]) / 2.0
        if hist[j] > 0.5 * hist[top] and hue_name(c2) != out["gel_name"]:
            out["gel_secondary"] = hue_name(c2)
            break
    return out


def detect_lights(rgb, lum, hsv, max_lights=8):
    """Bright blobs as light sources: position, size, gel colour and relative power."""
    h, w = lum.shape
    sm = ndi.gaussian_filter(lum, sigma=max(1.0, 0.004 * max(h, w)))
    p99 = float(np.percentile(sm, 99.3))
    p50 = float(np.percentile(sm, 50))
    thr = max(0.78, 0.95 * p99)
    if p99 < 0.78 and p99 > 0.45 and p50 < 0.2:
        thr = 0.8 * p99                       # dim photo: use a relative threshold
    mask = sm > thr
    if mask.mean() > 0.35:                    # paper, sky or overexposure, not light sources
        return []
    lab, n = ndi.label(mask)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    areas = ndi.sum(mask, lab, idx)
    lights = []
    for i, area in zip(idx, areas):
        frac = float(area) / (h * w)
        if frac < 0.0004 or frac > 0.10:
            continue
        comp = lab == i
        cy, cx = ndi.center_of_mass(sm, lab, i)
        r_px = float(np.sqrt(area / np.pi))
        core_rgb = rgb[comp].mean(axis=0)
        core_sat = float(hsv[..., 1][comp].mean())
        ring = ndi.binary_dilation(comp, iterations=max(2, int(r_px * 0.8))) & ~comp & (lum > 0.2)
        colour = core_rgb
        if ring.sum() > 12:
            ring_sat = float(hsv[..., 1][ring].mean())
            if ring_sat > core_sat + 0.05:
                colour = rgb[ring].mean(axis=0)
        colour = colour / max(float(colour.max()), 1e-6)
        raw = float(sm[comp].mean()) * float(np.sqrt(frac))
        lights.append({"x": float(cx / w), "y": float(cy / h), "r": float(r_px / max(h, w)),
                       "color": [float(c) for c in colour], "raw": raw})
    if not lights:
        return []
    lights.sort(key=lambda d: -d["raw"])
    lights = lights[:max_lights]
    top_raw = max(l["raw"] for l in lights)
    for l in lights:
        l["power"] = float(0.25 + 0.75 * l["raw"] / max(top_raw, 1e-9))
        l["hex"] = _hex(l["color"])
        del l["raw"]
    return lights


def direction_label(lum):
    h, w = lum.shape
    weight = np.clip(lum - np.percentile(lum, 70), 0, None) ** 2
    if weight.sum() < 1e-6:
        return "even", [0.5, 0.5], 0.0
    ys, xs = np.mgrid[0:h, 0:w]
    cx = float((weight * xs).sum() / weight.sum() / w)
    cy = float((weight * ys).sum() / weight.sum() / h)
    spread = float(np.sqrt((weight * ((xs / w - cx) ** 2 + (ys / h - cy) ** 2)).sum() / weight.sum()))
    horiz = "left" if cx < 0.4 else ("right" if cx > 0.6 else "")
    vert = "top" if cy < 0.4 else ("bottom" if cy > 0.6 else "")
    if horiz and vert:
        label = ("upper-" if vert == "top" else "lower-") + horiz
    elif horiz or vert:
        label = horiz or vert
    else:
        label = "centre"
    return label, [cx, cy], spread


def set_features(lum):
    g = ndi.gaussian_filter(lum, 1.0)
    gx = ndi.sobel(g, axis=1)
    gy = ndi.sobel(g, axis=0)
    mag = np.hypot(gx, gy)
    strong = mag > 0.6
    density = float(strong.mean())
    if strong.sum() > 20:
        ang = np.arctan2(gy[strong], gx[strong])
        vertical = float((np.abs(np.cos(ang)) > 0.9239).mean())     # vertical edge, horizontal gradient
        horizontal = float((np.abs(np.sin(ang)) > 0.9239).mean())
    else:
        vertical = horizontal = 0.0
    small = ndi.zoom(lum, (64.0 / lum.shape[0], 64.0 / lum.shape[1]), order=1)
    symmetry = float(1.0 - np.abs(small - small[:, ::-1]).mean())
    return {"edge_density": density, "vertical_ratio": vertical, "horizontal_ratio": horizontal,
            "diagonal_ratio": float(max(0.0, 1.0 - vertical - horizontal)), "symmetry": symmetry}


def analyse_image(path):
    """Full lighting and set read of one picture. Returns a plain dict (JSON friendly)."""
    rgb, w0, h0 = load_rgb(path)
    lum = rgb @ LUMA
    hsv = rgb_to_hsv(np.clip(rgb, 0, 1))
    brightness = float(lum.mean())
    contrast = float(lum.std())
    p5, p50, p95 = [float(v) for v in np.percentile(lum, [5, 50, 95])]
    dark_ratio = float((lum < 0.15).mean())
    bright_ratio = float((lum > 0.85).mean())

    lit = lum > 0.25
    if lit.sum() < 50:
        lit = lum >= np.percentile(lum, 50)
    r_mean = float(rgb[..., 0][lit].mean())
    b_mean = float(rgb[..., 2][lit].mean())
    warmth = (r_mean - b_mean) / (r_mean + b_mean + 1e-6)
    warmth_label = "warm" if warmth > 0.12 else ("cool" if warmth < -0.08 else "neutral")

    key = "low-key" if (brightness < 0.30 and dark_ratio > 0.45) else ("high-key" if brightness > 0.62 else "mid-key")
    colour = colorfulness(rgb)
    gel = gel_colour(hsv)
    lights = detect_lights(rgb, lum, hsv)
    direction, centroid, spread = direction_label(lum)

    # Small coloured sources (a blue spot in a dark picture) do not cover enough pixels
    # to count as a colour wash, so read the gel colour from the strongest coloured source.
    gel["gel_from_lights"] = False
    if gel["gel_name"] == "white" and lights:
        for l in lights:
            hh, ss, vv = colorsys.rgb_to_hsv(*l["color"])
            if ss > 0.35:
                gel["gel_name"] = hue_name(hh * 360.0)
                gel["gel_hue"] = float(hh * 360.0)
                gel["gel_from_lights"] = True
                break

    tags = [key, warmth_label]
    if (gel["gel_share"] >= 0.12 and colour > 0.12) or gel["gel_from_lights"]:
        tags.append("colour-gelled")
    if lights and dark_ratio > 0.30 and len(lights) <= 6:
        tags.append("spot-lit")
    if bright_ratio > 0.45 and colour < 0.15:
        tags.append("flat-bright")
    if brightness < 0.12:
        tags.append("very-dark")

    lighting = {"brightness": brightness, "contrast": contrast, "p5": p5, "p50": p50, "p95": p95,
                "dark_ratio": dark_ratio, "bright_ratio": bright_ratio, "key": key,
                "warmth": float(warmth), "warmth_label": warmth_label, "saturation": float(hsv[..., 1].mean()),
                "colorfulness": colour, **gel, "palette": palette(rgb), "n_lights": len(lights),
                "lights": lights, "direction": direction, "centroid": centroid, "spread": spread,
                "tags": tags}
    return {"width": int(w0), "height": int(h0), "lighting": lighting, "set": set_features(lum)}


def complexity_labels(values):
    """Terciles of edge density inside one dataset: sparse, moderate, busy."""
    v = np.asarray(values, dtype=float)
    if len(v) < 3:
        return ["moderate"] * len(v)
    lo, hi = np.percentile(v, [33.3, 66.7])
    return ["sparse" if x <= lo else ("busy" if x >= hi else "moderate") for x in v]


def make_info(medium, lighting, set_info, objects=None, complexity=None):
    """One plain sentence that summarises the read. Used for search and for the info card."""
    parts = []
    if medium:
        parts.append(medium[0].upper() + medium[1:] + ".")
    lt = [lighting["key"], lighting["warmth_label"] + " light"]
    if lighting.get("gel_name") and lighting["gel_name"] != "white":
        lt.append(lighting["gel_name"] + " gel tones")
    parts.append(", ".join(lt).capitalize() + ".")
    n = lighting.get("n_lights", 0)
    if n:
        parts.append(f"{n} bright source{'s' if n != 1 else ''}, mostly {lighting['direction']}.")
    elif lighting.get("direction") and lighting["direction"] != "even":
        parts.append(f"Light is concentrated {lighting['direction']}.")
    if complexity:
        parts.append(f"{complexity.capitalize()} edges, symmetry {set_info['symmetry']:.2f}.")
    if objects:
        parts.append("Contains " + ", ".join(objects[:5]) + ".")
    return " ".join(parts)
