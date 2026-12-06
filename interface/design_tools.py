"""
Categories (photo / hand-drawn design / costume) and cut-outs for the 3D stage.

Everything here works with numpy, scipy and Pillow. CLIP (zero-shot) is an optional extra that makes the
categories better; without it the keywords in the title/tags and simple paper/line statistics are used.
"""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import stage_features as sf

CATEGORIES = ["photo", "drawing", "costume"]
CATEGORY_LABELS = {"photo": "Lighting", "drawing": "Set design", "costume": "Costumes"}

COSTUME_WORDS = r"\b(costume|costumes|garment|gown|dress|robe|cloak|coat|jacket|tunic|bodice|corset|doublet|wardrobe|" \
                r"headdress|wig|mask|uniform|apparel|attire|clothing|fashion|kimono|skirt|trousers|hat|costumier)\b"
DRAWING_WORDS = r"\b(drawing|sketch|design for|watercolou?r|gouache|pencil|ink|pen and|rendering|illustration|" \
                r"painting|etching|print|lithograph|charcoal|pastel|crayon|elevation|plan for|maquette drawing)\b"

# CLIP zero-shot prompts, one group per category.
ZERO_SHOT = {
    "photo": ["a photograph of a theatre stage", "a photo of a stage with lights", "a photograph of a performance"],
    "drawing": ["a hand-drawn stage design", "a pencil or ink sketch of a theatre set", "a watercolour design for a stage set",
                "a painted scenic design drawing"],
    "costume": ["a costume design drawing of a person", "a drawing of a theatre costume", "a figure wearing a stage costume",
                "a fashion illustration of a garment"],
}


# ---------------------------------------------------------------- picture statistics
def paper_info(rgb):
    """Background colour from the border, and the distance of every pixel from it."""
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    d = np.linalg.norm(rgb - bg, axis=2)
    return bg, d


def drawing_score(rgb):
    """0..1: how much the picture looks like drawing on light paper (flat paper, flat colour, few photo gradients)."""
    bg, d = paper_info(rgb)
    if float(bg.mean()) < 0.55:
        return 0.0
    flat_bg = float((d < 0.10).mean())
    gray = rgb.mean(axis=2)
    g = np.abs(np.diff(gray, axis=1))[:-1] + np.abs(np.diff(gray, axis=0))[:, :-1]
    flat = float((g < 0.02).mean())
    return float(0.45 * np.clip(flat_bg / 0.45, 0, 1) + 0.55 * np.clip((flat - 0.35) / 0.45, 0, 1))


def keyword_flags(row):
    text = " ".join([row.get("title", ""), row.get("description", ""), " ".join(row.get("tags", []))]).lower()
    return {"costume_kw": len(re.findall(COSTUME_WORDS, text)), "drawing_kw": len(re.findall(DRAWING_WORDS, text))}


def decide(kw, score, zs=None):
    """Return (category, reason). zs = optional dict of zero-shot probabilities per category."""
    if zs:
        best = max(zs, key=zs.get)
        if zs[best] >= 0.55:
            if best == "costume" and (kw["costume_kw"] or zs["costume"] >= 0.7):
                return "costume", "clip %.2f" % zs[best]
            if best == "drawing" and (score > 0.2 or kw["drawing_kw"] or zs["drawing"] >= 0.7):
                return "drawing", "clip %.2f" % zs[best]
            if best == "photo" and not kw["costume_kw"]:
                return "photo", "clip %.2f" % zs[best]
    if kw["costume_kw"] >= 1 and (kw["drawing_kw"] or score > 0.3):
        return "costume", "keywords"
    if kw["costume_kw"] >= 2:
        return "costume", "keywords"
    if (kw["drawing_kw"] and score > 0.25) or score > 0.7:
        return "drawing", "keywords + paper %.2f" % score
    return "photo", "default"


def zero_shot_from_embeddings(emb, model_name, dev="cpu"):
    """Zero-shot probabilities per image from saved CLIP image embeddings (only the text side is run)."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    model, proc = CLIPModel.from_pretrained(model_name).to(dev).eval(), CLIPProcessor.from_pretrained(model_name)
    prompts, owner = [], []
    for cat, ps in ZERO_SHOT.items():
        for p in ps:
            prompts.append(p)
            owner.append(cat)
    with torch.no_grad():
        t = model.get_text_features(**proc(text=prompts, return_tensors="pt", padding=True).to(dev))
        t = t if torch.is_tensor(t) else t.pooler_output
        t = torch.nn.functional.normalize(t, dim=-1).cpu().numpy()
    logits = 100.0 * (emb @ t.T)
    cats = list(ZERO_SHOT)
    out = []
    for row in logits:
        per = np.array([row[[i for i, o in enumerate(owner) if o == c]].max() for c in cats])
        p = np.exp(per - per.max())
        p /= p.sum()
        out.append({c: float(v) for c, v in zip(cats, p)})
    return out


def categorize(project, rows, zs_list=None, log=print):
    """Add row['category'], row['category_reason'], row['drawing_score'] to every image row."""
    project = Path(project)
    imgs = [r for r in rows if r["medium"] == "image"]
    for k, r in enumerate(imgs):
        try:
            rgb, _, _ = sf.load_rgb(project / r["file"], max_side=256)
            score = drawing_score(rgb)
        except Exception:
            score = 0.0
        kw = keyword_flags(r)
        zs = zs_list[k] if zs_list else None
        r["drawing_score"] = round(score, 3)
        r["category"], r["category_reason"] = decide(kw, score, zs)
        if (k + 1) % 200 == 0:
            log(f"  categories {k + 1}/{len(imgs)}")
    counts = {c: sum(1 for r in imgs if r.get("category") == c) for c in CATEGORIES}
    log("Categories: " + ", ".join(f"{CATEGORY_LABELS[c]} {n}" for c, n in counts.items()))
    return rows


def recategorize(project, use_clip=True, log=print):
    """Re-sort an existing catalogue (no model run on the pictures): saved CLIP embeddings + keywords + paper statistics."""
    project = Path(project)
    f = project / "atlas" / "items.json"
    data = json.loads(f.read_text())
    rows = data["items"]
    zs_list = None
    emb_file = project / "atlas" / "emb_clip.npy"
    name = data.get("models", {}).get("clip")
    imgs = [r for r in rows if r["medium"] == "image"]
    if use_clip and name and emb_file.exists():
        try:
            emb = np.load(emb_file)
            if len(emb) == len(imgs):
                zs_list = zero_shot_from_embeddings(emb, name)
                log("Used CLIP zero-shot with " + name)
        except Exception as exc:
            log(f"CLIP zero-shot skipped ({type(exc).__name__}: {str(exc)[:80]})")
    categorize(project, rows, zs_list, log)
    apply_overrides(project, rows)
    f.write_text(json.dumps(data))
    return data


def apply_overrides(project, rows):
    f = Path(project) / "atlas" / "overrides.json"
    if not f.exists():
        return
    ov = json.loads(f.read_text())
    for r in rows:
        if r["uid"] in ov and ov[r["uid"]] in CATEGORIES:
            r["category"], r["category_reason"] = ov[r["uid"]], "set by you"


# ---------------------------------------------------------------- cut-outs
def _hex(c):
    return sf._hex(np.clip(c, 0, 1))


def figure_mask(rgb, thr=0.12):
    """Silhouette of the main figure on a plain background: border colour = background."""
    bg, d = paper_info(rgb)
    m = d > thr
    m = ndi.binary_opening(m, iterations=1)
    m = ndi.binary_closing(m, iterations=6)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n == 0:
        return np.ones(rgb.shape[:2], bool)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = 1 + int(np.argmax(sizes))
    return lab == keep


def save_cutout(rgb, mask, out_path, pad=0.03, max_side=640):
    """Save an RGBA PNG cropped to the mask. Returns the crop info (aspect, colours)."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        mask = np.ones(mask.shape, bool)
        ys, xs = np.where(mask)
    h, w = mask.shape
    px, py = int(pad * w), int(pad * h)
    x0, x1 = max(0, xs.min() - px), min(w, xs.max() + 1 + px)
    y0, y1 = max(0, ys.min() - py), min(h, ys.max() + 1 + py)
    a = ndi.gaussian_filter(mask[y0:y1, x0:x1].astype(np.float32), 0.8)
    a = np.clip((a - 0.2) / 0.6, 0, 1)
    rgba = np.dstack([rgb[y0:y1, x0:x1], a])
    im = Image.fromarray((rgba * 255).astype(np.uint8), "RGBA")
    scale = max_side / float(max(im.size))
    if scale < 1:
        im = im.resize((max(1, int(im.size[0] * scale)), max(1, int(im.size[1] * scale))), Image.LANCZOS)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    sel = mask[y0:y1, x0:x1]
    colour = rgb[y0:y1, x0:x1][sel].mean(axis=0) if sel.any() else rgb.mean(axis=(0, 1))
    pal = sf.palette(rgb[y0:y1, x0:x1][sel].reshape(-1, 1, 3), k=3) if sel.sum() > 50 else [_hex(colour)]
    lum = float((colour * sf.LUMA).sum())
    return {"bbox_px": [int(x0), int(y0), int(x1), int(y1)], "aspect": float((x1 - x0) / max(1, (y1 - y0))),
            "color": _hex(colour), "palette": pal, "luminance": lum}


def costume_cutout(project, row, out_dir):
    """
    Figure cut-out of one costume picture (PNG) plus the costume model read from the silhouette:
    head / shoulder / waist bands, colours of each body part and the garment profile for the mannequin.
    """
    import shape_analysis as sa
    rgb, _, _ = sf.load_rgb(Path(project) / row["file"], max_side=900)
    mask = figure_mask(rgb)
    info = save_cutout(rgb, mask, Path(out_dir) / f"{row['uid']}.png")
    bg, dist = paper_info(rgb)
    raw = dist > 0.12
    model = sa.costume_model(rgb, mask, raw=raw)
    info["model"] = model
    info["wrap"] = sa.wrap_texture(rgb, mask, Path(out_dir) / f"{row['uid']}_wrap.png")
    info["analysis"] = sa.costume_overlay(rgb, mask, model, Path(out_dir) / f"{row['uid']}_analysis.png")
    info.update({"uid": row["uid"], "title": row["title"], "texture": str((Path(out_dir) / f"{row['uid']}.png").resolve())})
    return info
