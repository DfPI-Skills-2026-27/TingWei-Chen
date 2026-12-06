"""
Set pieces from one picture: SAM masks (best) or a plain region segmentation (fallback),
plus a depth estimate (Depth Anything) or a simple "lower in the frame = nearer" rule.
Pieces become flats on the virtual stage (see scene_spec.set_from_pieces).
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import stage_features as sf


def _masks_sam(path, rgb, checkpoint, device, log):
    from ultralytics import SAM
    model = SAM(checkpoint)
    res = model(str(path), imgsz=1024, device=device, verbose=False)[0]
    if res.masks is None:
        raise RuntimeError("SAM returned no masks")
    raw = res.masks.data.cpu().numpy() > 0.5
    h, w = rgb.shape[:2]
    out = []
    for m in raw:
        if m.shape != (h, w):
            m = ndi.zoom(m.astype(np.uint8), (h / m.shape[0], w / m.shape[1]), order=0) > 0
        out.append(m)
    return out


def _masks_fragments(rgb, k=10, min_frac=0.0015, work=520, paper_rgb=None, opening=1):
    """
    Cut a flat-colour design (a stage-design gouache, a poster) into its faces: every tone of every column, beam and flight of
    stairs becomes its own mask. Colour clusters first, then thin bridges are cut and each connected face is kept alone.
    Needs only numpy and scipy.
    """
    from scipy.cluster.vq import kmeans2
    h, w = rgb.shape[:2]
    sc = min(1.0, work / float(max(h, w)))
    small = np.asarray(Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((max(8, int(w * sc)), max(8, int(h * sc))), Image.BILINEAR), dtype=np.float32) / 255.0
    sm = np.stack([ndi.median_filter(small[..., c], size=3) for c in range(3)], axis=-1)
    hs, ws = sm.shape[:2]
    pix = sm.reshape(-1, 3)
    rng = np.random.default_rng(3)
    sample = pix[rng.choice(len(pix), size=min(len(pix), 12000), replace=False)]
    cent, _ = kmeans2(sample, k, minit="++", seed=3)
    d = ((pix[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
    lab = d.argmin(1).reshape(hs, ws)
    min_px = max(20, int(min_frac * hs * ws))
    sizes = np.bincount(lab.ravel(), minlength=k).astype(float)
    ground = set()
    if paper_rgb is not None:
        pr = np.asarray(paper_rgb, dtype=np.float32)
        ink = [c for c in range(k) if np.linalg.norm(cent[c] - pr) >= 0.13]
        if ink:
            big = max(ink, key=lambda c: sizes[c])
            if sizes[big] > 0.22 * sizes[ink].sum():      # the ground colour of the drawing (the tan behind the columns) is not a piece
                sat = lambda v: float((v.max() - v.min()) / max(float(v.max()), 1e-6))
                ground = {c for c in ink if np.linalg.norm(cent[c] - cent[big]) < 0.16 and abs(sat(cent[c]) - sat(cent[big])) < 0.12}
    out = []
    for c in range(k):
        m = lab == c
        if m.sum() < min_px or c in ground:
            continue
        if paper_rgb is not None and float(np.linalg.norm(cent[c] - np.asarray(paper_rgb, dtype=np.float32))) < 0.13:
            continue                                                               # the colour of the paper is not a piece
        m = ndi.binary_opening(m, structure=np.ones((3, 3)), iterations=opening)       # cut the thin bridges between faces
        comp, n = ndi.label(m)
        for i in range(1, n + 1):
            f = comp == i
            if f.sum() < min_px:
                continue
            f = ndi.binary_dilation(f, iterations=2) & (lab == c)                  # take the edge pixels back
            f = ndi.binary_fill_holes(f)
            if (h, w) != f.shape:
                f = ndi.zoom(f.astype(np.uint8), (h / f.shape[0], w / f.shape[1]), order=0) > 0
            out.append(f)
    return out


def _masks_regions(rgb, scale=250, min_frac=0.006):
    h, w = rgb.shape[:2]
    try:
        from skimage.segmentation import felzenszwalb
        seg = felzenszwalb(rgb, scale=scale, sigma=0.8, min_size=max(30, int(min_frac * h * w)))
        return [seg == i for i in np.unique(seg)]
    except ImportError:
        # scikit-image missing or blocked by a Windows policy: colour bins + connected components
        from scipy import ndimage as ndi
        arr = rgb.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        q = np.clip((arr * 5).astype(np.int32), 0, 4)
        key = q[..., 0] * 25 + q[..., 1] * 5 + q[..., 2]
        out, min_px = [], max(30, int(min_frac * h * w))
        for kval in np.unique(key):
            lab, n = ndi.label(key == kval)
            for i in range(1, n + 1):
                m = lab == i
                if m.sum() >= min_px:
                    out.append(m)
        return out


def _add_masks(masks, extra, limit=160):
    """Add the masks in `extra` that do not repeat one that is already there (mask overlap above 0.8)."""
    def box(m):
        ys, xs = np.where(m)
        return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None
    kept = [(m, box(m)) for m in masks]
    for m in sorted(extra, key=lambda a: -int(a.sum()))[:limit]:
        b = box(m)
        if b is None:
            continue
        dup = False
        for k, kb in kept:
            if kb is None or min(b[2], kb[2]) <= max(b[0], kb[0]) or min(b[3], kb[3]) <= max(b[1], kb[1]):
                continue
            inter = float((m & k).sum())
            if inter / max(float((m | k).sum()), 1.0) > 0.8:
                dup = True
                break
        if not dup:
            kept.append((m, b))
    return [k for k, _ in kept]


DETAIL = {"normal": {"min_area": 0.008, "max_pieces": 12, "frag_pieces": 28, "extra": ()},
          "high": {"min_area": 0.004, "max_pieces": 20, "frag_pieces": 44, "extra": ((400, 0.004), (150, 0.003))},
          "very high": {"min_area": 0.0015, "max_pieces": 32, "frag_pieces": 64, "extra": ((400, 0.002), (150, 0.0015), (60, 0.0012))}}


def _depth_map(path, rgb, model_id, device, log):
    """Normalised depth, 1 = near, 0 = far. Returns None if no depth model is available."""
    try:
        from transformers import pipeline
        pipe = pipeline("depth-estimation", model=model_id, device=0 if device == "cuda" else -1)
        with Image.open(path) as im:
            out = pipe(im.convert("RGB"))
        d = np.asarray(out["depth"], dtype=np.float32)
        d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
        h, w = rgb.shape[:2]
        if d.shape != (h, w):
            d = ndi.zoom(d, (h / d.shape[0], w / d.shape[1]), order=1)
        return d
    except Exception as exc:
        log(f"Depth model not available ({type(exc).__name__}); using the position in the frame instead.")
        return None


# ====================================================================== set design from a hand-drawn picture
import design_tools as dt
import shape_analysis as sa


def piece_role(bbox, area, edges):
    """Give a cut-out a stage role from its shape and place in the drawing (image coordinates, y down)."""
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2.0
    if area > 0.45 or (area > 0.3 and edges >= 3) or (area > 0.3 and w > 0.6):
        return "backdrop"
    if y1 > 0.7 and w / max(h, 1e-6) > 2.2 and h < 0.3:
        return "platform"
    if h / max(w, 1e-6) > 1.6 and h > 0.4 and (cx < 0.22 or cx > 0.78):
        return "wing"
    if y0 < 0.06 and y1 < 0.6:
        return "hanging"
    if area < 0.14 and y1 > 0.45 and 0.15 < cx < 0.85:
        return "sculpture"
    return "scenery"


def merge_stacks(cand, h, w):
    """
    Stairs are drawn as a stack of bands with the same width. A segmenter often returns every band as its own
    piece, so bands with the same left/right edges that touch vertically are merged into one piece.
    """
    items = [c for c in cand if c[0] < 0.3 and (c[2][2] - c[2][0]) > 0.15]
    rest = [c for c in cand if not (c[0] < 0.3 and (c[2][2] - c[2][0]) > 0.15)]
    items.sort(key=lambda c: c[2][1])
    groups = []
    for c in items:
        bb = c[2]
        for g in groups:
            ref = g["bbox"]
            if abs(bb[0] - ref[0]) < 0.05 and abs(bb[2] - ref[2]) < 0.05 and bb[1] <= ref[3] + 0.04:
                g["members"].append(c)
                g["bbox"] = [min(ref[0], bb[0]), min(ref[1], bb[1]), max(ref[2], bb[2]), max(ref[3], bb[3])]
                break
        else:
            groups.append({"bbox": list(bb), "members": [c]})
    out = list(rest)
    for g in groups:
        mem = g["members"]
        if len(mem) >= 3 and g["bbox"][3] > 0.45:
            m = np.zeros((h, w), bool)
            for c in mem:
                m |= c[1]
            area = float(m.mean())
            ys, xs = np.where(m)
            bbox = [float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)]
            out.append((area, m, bbox, max(c[3] for c in mem), len(mem)))
        else:
            out += mem
    return out


def build_set(project, row, out_dir, method="auto", sam_checkpoint="sam2.1_b.pt",
              depth_model="depth-anything/Depth-Anything-V2-Small-hf", device="cpu", max_pieces=None, log=print, detail="normal"):
    """
    Cut a (hand-drawn) stage design into textured pieces: backdrop, wings, platforms, hanging pieces,
    scenery flats and sculpture-like objects. Each piece is a PNG with transparency that Blender wraps on a plane.
    """
    path = Path(project) / row["file"]
    rgb, _, _ = sf.load_rgb(path, max_side=1024)
    h, w = rgb.shape[:2]
    info = {"method": "regions", "depth": "frame position"}
    masks = None
    bg0, _d0 = dt.paper_info(rgb)
    if method in ("auto", "fragments"):
        # a flat-colour design is cut along its faces: every column, beam and flight of stairs is a piece of its own
        frag = _masks_fragments(rgb, paper_rgb=bg0 if float(bg0.mean()) > 0.55 else None)
        if len(frag) >= 6 or method == "fragments":
            masks, info["method"] = frag, "fragments"
    if masks is None and method in ("auto", "sam", "fragments"):
        try:
            masks = _masks_sam(path, rgb, sam_checkpoint, device, log)
            info["method"] = "sam"
        except Exception as exc:
            if method == "sam":
                raise
            log(f"SAM not available ({type(exc).__name__}); using plain region segmentation.")
    if masks is None:
        masks = _masks_regions(rgb)
    lv = DETAIL.get(detail, DETAIL["normal"])
    frag_mode = info["method"] == "fragments"
    max_pieces = int(max_pieces or (lv["frag_pieces"] if frag_mode else lv["max_pieces"]))
    min_area = lv["min_area"] * (0.3 if frag_mode else 1.0)
    info["detail"] = detail if detail in DETAIL else "normal"
    if lv["extra"] and not frag_mode:
        # SAM keeps only masks it is very sure about, so a busy drawing loses many pieces: fill the gaps with region masks
        before = len(masks)
        for sc, mf in lv["extra"]:
            masks = _add_masks(masks, _masks_regions(rgb, sc, mf))
        log(f"detail '{detail}': {len(masks) - before} more region masks added to the {before} found first")
    depth = _depth_map(path, rgb, depth_model, device, log)
    if depth is not None:
        info["depth"] = "depth-anything"

    bg, dist = dt.paper_info(rgb)
    on_paper = float(bg.mean()) > 0.55
    paper = (dist < 0.08) if on_paper else np.zeros((h, w), bool)
    if on_paper:
        # only the paper around the drawing counts as paper. Pale colours inside the picture (sky, snow, walls) look like
        # paper too, and cutting them out would tear holes into every piece
        lab_p, n_p = ndi.label(paper)
        if n_p:
            border = set(np.unique(np.concatenate([lab_p[0], lab_p[-1], lab_p[:, 0], lab_p[:, -1]]))) - {0}
            paper = np.isin(lab_p, list(border))

    cand = []
    for m in masks:
        m2 = m & ~paper
        area = float(m2.mean())
        if area < min_area or (on_paper and m2.sum() < 0.35 * m.sum()):
            continue
        ys, xs = np.where(m2)
        bbox = [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]
        edges = int(bbox[0] < 0.01) + int(bbox[2] > 0.99) + int(bbox[1] < 0.01) + int(bbox[3] > 0.99)
        bbox = [float(v) for v in bbox]
        fill = area / max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1e-6)
        if fill < 0.12 and (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) > 0.4:
            continue   # thin outlines spread over the whole sheet, not a piece
        cand.append((area, m2, bbox, edges, 1))
    cand = merge_stacks(cand, h, w)
    if not any(c[0] > 0.5 for c in cand):
        # the drawing area itself is the backdrop (the other pieces stand in front of it)
        drawing = ndi.binary_fill_holes(ndi.binary_closing(~paper, iterations=3)) if on_paper else np.ones((h, w), bool)
        lab, n = ndi.label(drawing)
        if n > 1:
            sizes = ndi.sum(drawing, lab, range(1, n + 1))
            drawing = lab == (1 + int(np.argmax(sizes)))
        if drawing.mean() > 0.3:
            ys, xs = np.where(drawing)
            cand.append((float(drawing.mean()), drawing, [float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)], 0, 1))
    cand.sort(key=lambda c: -c[0])

    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def contained(a, b):
        """Share of box a that lies inside box b."""
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)

    pieces, has_back, masks_kept, next_id = [], False, [], 0
    out_dir = Path(out_dir) / row["uid"]
    for area, m2, bbox, edges, group_n in cand:
        if any(iou(bbox, p["bbox"]) > 0.85 for p in pieces):
            continue
        role = piece_role(bbox, area, edges)
        steps = 0
        try:
            role, steps = sa.refine_role(role, bbox, m2, rgb, w / float(h))
        except Exception as exc:
            log(f"shape analysis skipped for a piece ({type(exc).__name__})")
        if group_n >= 3 and role != "stairs" and role not in ("backdrop", "hanging"):
            role, steps = "stairs", int(min(group_n, 12))   # a stack of aligned bands: treated as steps
        if role == "backdrop":
            if has_back:
                role = "scenery"
            has_back = True
        if role in ("column", "wing") and not frag_mode:
            clash = [k for k, p in enumerate(pieces) if p["role"] == role and (contained(bbox, p["bbox"]) > 0.85 or contained(p["bbox"], bbox) > 0.85)]
            if clash:
                k = clash[0]
                ob = pieces[k]["bbox"]
                if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) <= (ob[2] - ob[0]) * (ob[3] - ob[1]):
                    continue
                del pieces[k]
                del masks_kept[k]
        next_id += 1
        pid = f"P{next_id}"
        crop = dt.save_cutout(rgb, m2, out_dir / f"{pid}.png", pad=0.0)
        near = float(1.0 - depth[m2].mean()) if depth is not None else float(1.0 - bbox[3])
        grid = None
        if depth is not None and role in ("backdrop", "scenery", "hanging"):
            y0i, y1i, x0i, x1i = int(bbox[1] * h), max(int(bbox[3] * h), int(bbox[1] * h) + 2), int(bbox[0] * w), max(int(bbox[2] * w), int(bbox[0] * w) + 2)
            crop_d = depth[y0i:y1i, x0i:x1i]
            if crop_d.size > 16:
                gr, gc = 30, int(np.clip(30 * (x1i - x0i) / float(max(y1i - y0i, 1)), 12, 56))
                grid = ndi.zoom(ndi.gaussian_filter(crop_d, 2.0), (gr / crop_d.shape[0], gc / crop_d.shape[1]), order=1)
                grid = [[round(float(v), 2) for v in row] for row in grid]
        pieces.append({"id": pid, "role": role, "bbox": bbox, "area": area, "relief_grid": grid,
                       "depth": float(np.clip(near, 0, 1)), "color": crop["color"], "palette": crop["palette"],
                       "texture": str((out_dir / f"{pid}.png").resolve()), "aspect": crop["aspect"],
                       "steps": int(steps), "profile": sa.profile(rgb, m2, 14) if role in ("sculpture", "column") else None})
        masks_kept.append(m2)
        if len(pieces) >= max_pieces:
            break
    if True:
        _clean_backdrop(rgb, pieces, masks_kept, out_dir, bg0 if on_paper else None)
    for p_ in pieces:
        p_["img_aspect"] = float(w) / float(h)
    info["overlay"] = str(overlay_png(rgb, masks_kept, pieces, out_dir / "overlay.png"))
    info["count"] = len(pieces)
    info["roles"] = {r: sum(1 for p in pieces if p["role"] == r) for r in sorted({p["role"] for p in pieces})}
    return pieces, info


def _clean_backdrop(rgb, pieces, masks, out_dir, paper_rgb=None):
    """The backdrop picture without the fragments: their places are filled with the nearest ground colour, so the fragments
    standing in front of it are not seen twice."""
    back = [k for k, p in enumerate(pieces) if p["role"] == "backdrop"]
    if not back:
        return
    k = back[0]
    cover = np.zeros(rgb.shape[:2], bool)
    for j, m in enumerate(masks):
        if j != k:
            cover |= m
    cover = ndi.binary_dilation(cover, iterations=3)
    inside = masks[k] & ~cover
    if inside.sum() < 50:
        return
    px = rgb[inside]
    gc = np.median(px, axis=0)                                                   # the ground colour of the drawing
    for _ in range(2):
        near = np.linalg.norm(px - gc, axis=1) < 0.16
        if near.sum() > 30:
            gc = np.median(px[near], axis=0)
    keep = inside & (np.linalg.norm(rgb - gc, axis=-1) < 0.14)
    if keep.sum() < 50:
        return
    idx = ndi.distance_transform_edt(~keep, return_distances=False, return_indices=True)
    filled = rgb[idx[0], idx[1]]
    filled = np.stack([ndi.gaussian_filter(filled[..., c], 7.0) for c in range(3)], axis=-1)
    out = np.where(cover[..., None], filled, rgb)
    paper = np.asarray(paper_rgb if paper_rgb is not None else [1.0, 1.0, 1.0], dtype=np.float32)   # the sheet around the drawing is not part of it
    solid = (masks[k] | cover) & (np.linalg.norm(rgb - paper, axis=-1) > 0.17)
    solid = ndi.binary_fill_holes(ndi.binary_closing(solid, structure=np.ones((3, 3)), iterations=3))
    alpha = solid.astype(np.uint8) * 255
    rgba = np.dstack([(np.clip(out, 0, 1) * 255).astype(np.uint8), alpha])
    path = Path(out_dir) / ("%s_clean.png" % pieces[k]["id"])
    Image.fromarray(rgba, "RGBA").save(path)
    pieces[k]["texture"] = str(path.resolve())
    pieces[k]["relief_grid"] = None


ROLE_COLOURS = {"backdrop": (120, 120, 140), "platform": (255, 170, 60), "stairs": (255, 90, 90), "column": (200, 120, 255),
                "wing": (70, 200, 140), "hanging": (80, 170, 255), "sculpture": (255, 90, 190), "scenery": (230, 230, 90)}


def overlay_png(rgb, masks, pieces, path, max_side=720):
    """The drawing with every piece tinted by its role and numbered, so the person can check what was read."""
    from PIL import Image, ImageDraw
    h, w = rgb.shape[:2]
    out = (rgb * 255).astype(np.uint8).copy()
    for m, p in zip(masks, pieces):
        col = np.array(ROLE_COLOURS.get(p["role"], (255, 255, 255)))
        out[m] = (0.55 * out[m] + 0.45 * col).astype(np.uint8)
    im = Image.fromarray(out)
    sc = max_side / float(max(h, w))
    if sc < 1:
        im = im.resize((int(w * sc), int(h * sc)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    try:
        from PIL import ImageFont
        d.font = ImageFont.load_default(size=15)
    except Exception:
        pass
    W, H = im.size
    for p in pieces:
        x0, y0, x1, y1 = p["bbox"]
        tag = p["id"] + " " + p["role"] + (f" x{p['steps']}" if p.get("steps") else "")
        d.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline=ROLE_COLOURS.get(p["role"], (255, 255, 255)), width=2)
        d.text((x0 * W + 4, y0 * H + 3), tag, fill=(10, 10, 10))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path
