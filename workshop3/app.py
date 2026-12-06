import os
"""
Stage Atlas - local interface.  Run:  python app.py --project "C:\\path\\to\\HW2"   then open http://127.0.0.1:8770

Search the scraped images and sounds with words (CLIP / CLAP, or keywords when the models are not installed),
filter them by what the models measured (light colour, direction, key, set complexity, objects, tone, rhythm),
pick pictures as light cues, pick a sound to drive the intensity, and send the stage to Blender through MCP.
"""
import argparse
import base64
import io
import tempfile
import json
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory, abort

import blender_stage_builder as bsb
import design_tools as dt
import video_catalog as vc
import agent
import mcp_bridge
import scene_spec as ss

HERE = Path(__file__).parent
app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/static")

S = {"project": None, "items": [], "by_uid": {}, "models": {}, "emb": {}, "enc": {}, "server": None,
     "scenes": {}, "pieces": {}, "lock": threading.Lock(), "no_models": False}


# ------------------------------------------------------------------ loading
def load_catalogue(project, no_models=False):
    project = Path(project)
    data = json.loads((project / "atlas" / "items.json").read_text())
    S.update(project=project, items=data["items"], models=data.get("models", {}), no_models=no_models)
    S["by_uid"] = {r["uid"]: r for r in S["items"]}
    if any(r["medium"] == "image" and "category" not in r for r in S["items"]):
        print("Sorting pictures into photos / hand-drawn designs / costumes (keywords and paper statistics)...")
        dt.categorize(project, S["items"])
        dt.apply_overrides(project, S["items"])
        (project / "atlas" / "items.json").write_text(json.dumps({"models": S["models"], "items": S["items"]}))
    else:
        dt.apply_overrides(project, S["items"])
    load_extra(project)
    S["emb"] = {}
    for key in ("clip", "dino", "clap", "clipvid"):
        f = project / "atlas" / f"emb_{key}.npy"
        if f.exists():
            S["emb"][key] = np.load(f)
    S["idx"] = {m: [r["uid"] for r in S["items"] if r["medium"] == m] for m in ("image", "sound", "video", "motion")}
    cfg = project / "atlas" / "mcp_server.json"
    S["server"] = json.loads(cfg.read_text()) if cfg.exists() else {"command": "uvx", "args": ["blender-mcp"]}


def load_extra(project):
    """Videos (atlas/videos.json) and saved choreographies (atlas/generated.json) join the catalogue. They never change items.json."""
    for fn in ("videos.json", "generated.json"):
        f = Path(project) / "atlas" / fn
        if f.exists():
            S["items"] = S["items"] + json.loads(f.read_text()).get("items", [])
    S["by_uid"] = {r["uid"]: r for r in S["items"]}
    for r in S["items"]:
        for k, kf in enumerate(r.get("keyframes") or []):
            if kf.get("lighting"):
                kf["uid"] = f"{r['uid']}@k{k}"
                S["by_uid"][kf["uid"]] = {"uid": kf["uid"], "medium": "videokey", "title": f"{r['title'][:40]} @ {kf['time']:.0f}s",
                                          "file": kf["thumb"], "lighting": kf["lighting"], "set": None, "tags": [], "source": r.get("source", ""),
                                          "description": "", "info": "key frame of a video", "category": "photo"}


def text_encoder(kind):
    """Lazy-load the text side of CLIP / CLAP the first time it is needed."""
    if S["no_models"] or kind in S["enc"]:
        return S["enc"].get(kind)
    name = S["models"].get(kind)
    if not name or kind not in S["emb"]:
        S["enc"][kind] = None
        return None
    try:
        import torch
        if kind == "clip":
            from transformers import CLIPModel, CLIPProcessor
            m, p = CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name)
            def enc(text):
                with torch.no_grad():
                    e = m.get_text_features(**p(text=[text], return_tensors="pt", padding=True, truncation=True))
                    e = e if torch.is_tensor(e) else e.pooler_output
                    return torch.nn.functional.normalize(e, dim=-1).numpy()[0]
        else:
            from transformers import ClapModel, ClapProcessor
            m, p = ClapModel.from_pretrained(name).eval(), ClapProcessor.from_pretrained(name)
            def enc(text):
                with torch.no_grad():
                    e = m.get_text_features(**p(text=[text], return_tensors="pt", padding=True))
                    e = e if torch.is_tensor(e) else e.pooler_output
                    return torch.nn.functional.normalize(e, dim=-1).numpy()[0]
        S["enc"][kind] = enc
    except Exception as exc:
        print("text encoder", kind, "not available:", type(exc).__name__)
        S["enc"][kind] = None
    return S["enc"][kind]


# ------------------------------------------------------------------ search
def tokens(q):
    return [t for t in re.split(r"[^a-z0-9]+", (q or "").lower()) if len(t) > 1]


def haystack(r):
    parts = [r["title"], r["description"], " ".join(r["tags"]), r.get("info", ""), " ".join(r.get("objects") or [])]
    lt = r.get("lighting")
    if lt:
        parts += [lt["key"], lt["warmth_label"], lt.get("gel_name", ""), lt.get("direction", ""), " ".join(lt.get("tags", []))]
    if r.get("complexity"):
        parts.append(r["complexity"])
    return " ".join(parts).lower()


def keyword_score(r, toks):
    if not toks:
        return 0.0
    h = haystack(r)
    return sum(1 for t in toks if t in h) / len(toks)


def passes(r, f):
    lt, sn = r.get("lighting"), r.get("sound")
    def pick(key, val):
        return not f.get(key) or val in f[key]
    if r["medium"] in ("video", "motion"):
        v = r.get("video") or {}
        return pick("source", r.get("source")) and pick("activity", v.get("activity_label")) and pick("vbright", v.get("brightness_label")) \
            and (not f.get("people") or any(t in (r.get("tags") or []) for t in f["people"]))
    if r["medium"] == "image":
        if not lt:
            return False
        if not pick("gel", lt.get("gel_name")) or not pick("direction", lt.get("direction")):
            return False
        if not pick("key", lt.get("key")) or not pick("warmth", lt.get("warmth_label")):
            return False
        if not pick("complexity", r.get("complexity")) or not pick("source", r.get("source")):
            return False
        if not pick("category", r.get("category")):
            return False
        if lt["n_lights"] < int(f.get("min_lights", 0)):
            return False
        if f.get("objects") and not set(f["objects"]) & set(r.get("objects") or []):
            return False
        lo, hi = f.get("brightness", [0, 1])
        return lo <= lt["brightness"] <= hi
    if not sn:
        return False
    return pick("tone", sn.get("brightness_label")) and pick("dynamics", sn.get("dynamics_label")) \
        and pick("rhythm", sn.get("onsets_per_s_label")) and pick("source", r.get("source"))


def do_search(body):
    medium = body.get("medium", "image")
    q = (body.get("q") or "").strip()
    flt = body.get("filters") or {}
    limit = int(body.get("limit", 60))
    uids = S["idx"][medium]
    key = {"image": "clip", "sound": "clap", "video": "clipvid"}[medium]
    sem, mode = None, "keywords"
    if medium == "video":
        uids = S["idx"]["video"] + S["idx"]["motion"]
    if q and key in S["emb"]:
        enc = text_encoder("clap" if key == "clap" else "clip")
        if enc is not None:
            v = enc(q if key == "clap" else "a photo of " + q)
            e = S["emb"][key]
            if medium == "video":
                if len(e) == len(S["idx"]["video"]):
                    e = np.vstack([e, np.zeros((len(S["idx"]["motion"]), e.shape[1]), dtype=e.dtype)])
                else:
                    e = None
            if e is not None and len(e) == len(uids):
                sem, mode = e @ v, "meaning (%s)" % S["models"].get("clip" if key != "clap" else "clap", key)
    toks = tokens(q)
    out = []
    for i, uid in enumerate(uids):
        r = S["by_uid"][uid]
        if not passes(r, flt):
            continue
        kw = keyword_score(r, toks)
        if q and sem is None and kw == 0:
            continue
        score = (float(sem[i]) * 2.0 + kw * 0.3) if sem is not None else kw
        out.append((score, r))
    out.sort(key=lambda x: -x[0])
    return {"mode": mode, "total": len(out), "items": [card(r, s) for s, r in out[:limit]]}


def card(r, score=0.0):
    c = {k: r.get(k) for k in ("uid", "medium", "title", "tags", "source", "info", "complexity", "objects", "sound", "category", "page_url")}
    if r["medium"] == "video":
        c["video"] = r.get("video")
        c["keyframes"] = [{"uid": k["uid"], "time": k["time"]} for k in r.get("keyframes", []) if k.get("uid")]
    if r["medium"] == "motion":
        c["video"] = r.get("video")
    lt = r.get("lighting")
    if lt:
        c["lighting"] = {k: lt[k] for k in ("brightness", "key", "warmth_label", "gel_name", "direction", "n_lights", "palette", "lights")}
    c["score"] = round(float(score), 3)
    return c


def feature_matrix(medium):
    """Fallback 'looks / sounds alike' space built from the measured light and sound features (no model needed)."""
    if medium in S.setdefault("fm", {}):
        return S["fm"][medium]
    rows = []
    for uid in S["idx"][medium]:
        r = S["by_uid"][uid]
        lt, sn, st = r.get("lighting"), r.get("sound"), r.get("set")
        if medium == "image" and lt and st:
            rows.append([lt["brightness"], lt["contrast"], lt["saturation"], (lt["warmth"] + 1) / 2 if abs(lt["warmth"]) <= 1 else lt["warmth"],
                         lt["centroid"][0], lt["centroid"][1], lt["spread"], min(lt["n_lights"], 8) / 8.0, st["edge_density"], st["symmetry"]])
        elif medium == "sound" and sn:
            rows.append([sn["brightness"], sn["dynamics"], sn["onsets_per_s"], sn["loudness"]])
        else:
            rows.append(None)
    width = next((len(x) for x in rows if x), 1)
    m = np.array([x if x else [0.0] * width for x in rows], dtype="float32")
    sd = m.std(axis=0)
    m = (m - m.mean(axis=0)) / np.where(sd > 1e-6, sd, 1.0)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
    S["fm"][medium] = m
    return m


def similar(uid, k=18):
    r = S["by_uid"][uid]
    medium = r["medium"]
    uids = S["idx"][medium]
    key = next((c for c in (("dino", "clip") if medium == "image" else ("clap",)) if c in S["emb"] and len(S["emb"][c]) == len(uids)), None)
    e = S["emb"][key] if key else feature_matrix(medium)
    i = uids.index(uid)
    sims = e @ e[i]
    order = np.argsort(-sims)
    return {"basis": key or "measured light and sound features",
            "items": [card(S["by_uid"][uids[j]], sims[j]) for j in order if j != i][:k]}


def facets():
    imgs = [r for r in S["items"] if r["medium"] == "image" and r.get("lighting")]
    snds = [r for r in S["items"] if r["medium"] == "sound" and r.get("sound")]
    def count(vals):
        d = {}
        for v in vals:
            if v:
                d[v] = d.get(v, 0) + 1
        return sorted(d.items(), key=lambda kv: -kv[1])
    objs = count(o for r in imgs for o in (r.get("objects") or []))
    vids = [r for r in S["items"] if r["medium"] in ("video", "motion")]
    return {"counts": {"image": len(S["idx"]["image"]), "sound": len(S["idx"]["sound"]), "video": len(vids)},
            "vsource": count(r.get("source") for r in vids), "activity": count((r.get("video") or {}).get("activity_label") for r in vids),
            "vbright": count((r.get("video") or {}).get("brightness_label") for r in vids),
            "people": count(t for r in vids for t in (r.get("tags") or []) if t in ("solo", "duet", "ensemble", "no people found")),
            "gel": count(r["lighting"]["gel_name"] for r in imgs), "direction": count(r["lighting"]["direction"] for r in imgs),
            "key": count(r["lighting"]["key"] for r in imgs), "warmth": count(r["lighting"]["warmth_label"] for r in imgs),
            "complexity": count(r.get("complexity") for r in imgs),
            "category": [(c, sum(1 for r in imgs if r.get("category") == c)) for c in dt.CATEGORIES],
            "category_labels": dt.CATEGORY_LABELS, "source": count(r["source"] for r in S["items"] if r["medium"] in ("image", "sound")),
            "objects": objs[:30], "tone": count(r["sound"]["brightness_label"] for r in snds),
            "dynamics": count(r["sound"]["dynamics_label"] for r in snds), "rhythm": count(r["sound"]["onsets_per_s_label"] for r in snds)}


# ------------------------------------------------------------------ scene
def cutout_dir():
    d = S["project"] / "atlas" / "cutouts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def extract_pieces(uid, method="auto", detail="high"):
    import set_extract
    r = S["by_uid"][uid]
    models = S["models"]
    pieces, info = set_extract.build_set(S["project"], r, cutout_dir(), method=method,
                                         sam_checkpoint=models.get("sam", "sam2.1_b.pt"),
                                         depth_model=models.get("depth", "depth-anything/Depth-Anything-V2-Small-hf"),
                                         device="cpu", log=print, detail=detail)
    S["pieces"][uid] = (pieces, info)
    return S["pieces"][uid]


def _piece_context(items, cues, sound, title):
    bits = []
    if sound:
        sn = sound.get("sound") or {}
        bits.append(f'music "{sound["title"][:50]}" ({sn.get("brightness_label", "")} tone, {sn.get("dynamics_label", "")}, {sn.get("onsets_per_s_label", "")} rhythm)')
    for it in list(items.values())[:3]:
        lt = it.get("lighting") or {}
        bits.append(f'light "{it["title"][:40]}" ({lt.get("gel_name", "")}, {lt.get("warmth_label", "")})')
    return "A short stage piece with " + "; ".join(bits) + "." if bits else "A short stage piece."


def human_model_paths(given=None):
    """Downloaded Mixamo .fbx files for the dancers: the request, STAGE_ATLAS_HUMAN_MODEL (';' separated), or raw/models/*.fbx."""
    cands = list(given if isinstance(given, (list, tuple)) else [given])
    cands += [c for c in (os.environ.get("STAGE_ATLAS_HUMAN_MODEL") or "").split(";")]
    if S.get("project"):
        cands += [str(f) for f in sorted((Path(S["project"]) / "raw" / "models").glob("*.fbx"))]
        cands += [str(f) for f in sorted(Path(S["project"]).glob("*.fbx"))]
    out = []
    for c in cands:
        if c and os.path.isfile(str(c)):
            r = str(Path(c).resolve())
            if r not in out:
                out.append(r)
    return out


def models_for_dancers(models, agents):
    """One model per dancer: a file whose name contains the choreographer's name (pina_bausch.fbx) wins, otherwise the files take turns."""
    out, spare = [], 0
    for a in agents:
        key = re.sub(r"[^a-z0-9]", "", str((a or {}).get("choreographer", "")).lower())
        hit = next((m for m in models if key and key in re.sub(r"[^a-z0-9]", "", Path(m).stem.lower())), None)
        out.append(hit)
    free = [m for m in models if m not in out] or models
    for k, m in enumerate(out):
        if m is None:
            out[k] = free[spare % len(free)]
            spare += 1
    return out


def items_costumes_hint(S_, body):
    return body.get("costumes") or []


def _person(c):
    """The person (track number, 0 = the longest) a dancer should copy, or None = automatic."""
    try:
        v = c.get("person")
        return None if v in (None, "", "auto") else int(v)
    except (TypeError, ValueError):
        return None


def make_spec(body):
    cues = body.get("cues") or []
    if not cues:
        raise ValueError("Add at least one picture to the cue list. It gives the lighting.")
    items = {c["uid"]: S["by_uid"][c["uid"]] for c in cues}
    sound, curve = None, None
    if body.get("sound_uid"):
        sound = S["by_uid"][body["sound_uid"]]
        cf = S["project"] / "atlas" / "curves" / f"{sound['uid']}.json"
        curve = json.loads(cf.read_text()) if cf.exists() else None
    pieces, set_item = [], None
    if body.get("set_uid"):
        set_item = S["by_uid"][body["set_uid"]]
        pieces = (S["pieces"].get(set_item["uid"]) or extract_pieces(set_item["uid"], body.get("set_method", "auto")))[0]
        ov = body.get("set_overrides") or {}
        pieces = [{**p, **{k: v for k, v in (ov.get(p["id"]) or {}).items() if k in ("role", "steps")}} for p in pieces
                  if (ov.get(p["id"]) or {}).get("role") != "off"]
    costumes = []
    for c in body.get("costumes") or []:
        row = S["by_uid"][c["uid"]]
        key = ("costume", row["uid"])
        if key not in S["pieces"] or "mask_path" not in S["pieces"][key].get("wrap", {}):
            S["pieces"][key] = dt.costume_cutout(S["project"], row, cutout_dir() / "costumes")
        costumes.append({**S["pieces"][key], "side": c.get("side", "centre"), "depth": c.get("depth", "mid")})
    opts = dict(body.get("options") or {})
    seconds = float(opts.get("seconds", ss.DEFAULT_OPTIONS["seconds"]))
    if sound and curve:
        seconds = float(min(seconds, curve.get("duration", seconds)))
    n_c = max(len(costumes), 1)
    tl0 = ss.timeline(seconds, {**ss.DEFAULT_OPTIONS, **opts})
    active = float(tl0["motion_end"] - tl0["motion_start"]) if tl0 else seconds       # the dancers move only while the curtain is open
    paths = [None] * len(costumes)
    # one movement for everybody (the "use movement" button)
    if body.get("motion_uid") and body["motion_uid"] in S["by_uid"]:
        mrow = S["by_uid"][body["motion_uid"]]
        mo = json.loads((S["project"] / mrow["motion_file"]).read_text())
        tr_all = mo.get("tracks", [])
        asked = [_person(c) for c in (body.get("costumes") or [])]
        for k in range(len(costumes)):
            j = asked[k] if k < len(asked) and asked[k] is not None else k
            if not tr_all:
                break
            if 0 <= j < len(tr_all):
                paths[k] = vc.stage_path(tr_all[j], ss.DEFAULT_STAGE, active, mo.get("stage_coords", False))
            else:
                # fewer people in the video than dancers on the stage: every extra dancer dances the movement of a person of the video too,
                # a few seconds later and a little to the side, so that nobody stands still and nobody is an exact copy
                tr_k = tr_all[k % len(tr_all)]
                lag = 2.5 * (k // len(tr_all) + (1 if k < len(tr_all) else 0))
                tt = tr_k.get("t") or [0.0, 1.0]
                span = float(tt[-1]) - float(tt[0])
                st0 = None
                if span > active * 1.1 + lag:
                    st0 = float(tt[0]) + lag
                pth = vc.stage_path(tr_k, ss.DEFAULT_STAGE, active, mo.get("stage_coords", False), start=st0)
                if pth is not None:
                    side = (-1.0) ** k * (1.0 + k // 2) * 1.7
                    pth["x"] = [float(v) + side for v in pth["x"]]
                    if st0 is None and lag > 0:                      # a short video: the same movement, delayed by rolling the series
                        sh = int(round(lag * 10)) % max(len(pth["x"]), 1)
                        n0 = len(pth["x"])

                        def _roll(v):
                            if isinstance(v, list) and len(v) == n0:
                                return v[-sh:] + v[:-sh]
                            if isinstance(v, dict):
                                return {a: _roll(b) for a, b in v.items()}
                            return v
                        pth = {key: _roll(v) for key, v in pth.items()}
                paths[k] = pth
    # one agent per dancer: its own archive (the videos of one choreographer), chosen by the local model
    agents_out = []
    context = _piece_context(items, cues, sound, body.get("title"))
    previous = []
    for k, c in enumerate(body.get("costumes") or []):
        name = (c.get("agent") or "").strip()
        if not name:
            continue
        mine = [r for r in S["items"] if r["medium"] == "video" and r.get("choreographer") == name and r.get("motion_file")]
        pinned = c.get("video")
        if pinned and pinned in S["by_uid"]:
            mine = [S["by_uid"][pinned]]
        label = "Agent " + chr(ord("A") + k)
        if not mine:
            agents_out.append({"label": label, "choreographer": name, "video": None, "note": "No analysed videos in this archive. Put videos in raw/videos/" + name + " and run the video cells again."})
            continue
        info = vc.choreographer_info(S["project"], name)
        plan = agent.dancer_choose(body.get("agent_model") or "qwen2.5:3b", label, name, info,
                                   [{"uid": r["uid"], "line": f'"{r["title"][:60]}"; {r.get("info", "")}'} for r in mine], context, previous, index=k)
        row = S["by_uid"][plan["video"]]
        mo = json.loads((S["project"] / row["motion_file"]).read_text())
        tracks = mo.get("tracks", [])
        if not tracks:
            agents_out.append({"label": label, "choreographer": name, "video": row["title"], "note": "No person was found in this video."})
            continue
        pj = _person(c)
        tr = tracks[pj] if (pj is not None and 0 <= pj < len(tracks)) else tracks[k % len(tracks)]
        start = vc.pick_window(tr, active, plan["mood"])
        paths[k] = vc.stage_path(tr, ss.DEFAULT_STAGE, active, mo.get("stage_coords", False), start=start)
        rec = {"label": label, "choreographer": name, "video": row["title"], "video_uid": row["uid"], "mood": plan["mood"],
               "note": plan["note"], "used_llm": plan["used_llm"], "from_second": None if start is None else round(start, 1)}
        agents_out.append(rec)
        previous.append({"label": label, "choreographer": name, "video_title": row["title"], "mood": plan["mood"], "note": plan["note"]})
    if any(paths):
        opts["video_paths"] = paths
    hms = human_model_paths(body.get("human_models") or body.get("human_model"))
    if hms:
        n_dancers = max(len(agents_out), len(items_costumes_hint(S, body)), 1)
        opts["human_models"] = models_for_dancers(hms, (agents_out + [{}] * n_dancers)[:n_dancers])
    extra = []
    for sc in sorted((body.get("extra_scenes") or [])[:2], key=lambda x: float(x.get("start", 0))):      # at most 3 scenes in all
        if sc.get("uid") in S["by_uid"]:
            extra.append({"pieces": (S["pieces"].get(sc["uid"]) or extract_pieces(sc["uid"], "auto"))[0], "start": float(sc.get("start", seconds / 2)), "uid": sc["uid"]})
    spec = ss.build_scene(items, cues, sound, curve, opts, pieces, body.get("title") or "Stage score",
                          set_item=set_item, costumes=costumes, extra_scenes=extra)
    spec["agents"] = agents_out
    if spec.get("sound") and sound:
        spec["sound"]["file"] = str((S["project"] / sound["file"]).resolve())
    spec["set_uid"] = set_item["uid"] if set_item else None
    return spec


def series(spec, step=0.5):
    n = int(spec["animation"]["seconds"] / step) + 1
    out = []
    for i in range(n):
        t = i * step
        gain, tint = ss.sound_gain(spec, t)
        out.append({"t": t, "gain": gain, "tint": tint, "lights": ss.state_at(spec, t)})
    return out


# ------------------------------------------------------------------ routes
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/meta")
def meta():
    return jsonify({"facets": facets(), "models": S["models"], "has_clip": "clip" in S["emb"] and not S["no_models"],
                    "has_clap": "clap" in S["emb"] and not S["no_models"], "has_dino": "dino" in S["emb"],
                    "server": S["server"], "stage": ss.DEFAULT_STAGE, "instruments": ss.instrument_positions(ss.DEFAULT_STAGE)})


@app.post("/api/search")
def search():
    return jsonify(do_search(request.get_json(force=True)))


@app.get("/api/similar/<uid>")
def api_similar(uid):
    if uid not in S["by_uid"]:
        abort(404)
    return jsonify(similar(uid))


@app.get("/api/item/<uid>")
def item(uid):
    if uid not in S["by_uid"]:
        abort(404)
    r = S["by_uid"][uid]
    d = card(r)
    d.update({"description": r["description"], "set": r.get("set"), "page_url": r.get("page_url"), "file": r["file"],
              "category_reason": r.get("category_reason"), "drawing_score": r.get("drawing_score")})
    return jsonify(d)


@app.get("/media/<uid>")
def media(uid):
    if uid not in S["by_uid"]:
        abort(404)
    r = S["by_uid"][uid]
    path = S["project"] / r["file"]
    if r["medium"] in ("image", "videokey") and request.args.get("w"):
        from PIL import Image
        w = max(64, min(1600, int(request.args["w"])))
        stamp = int(path.stat().st_mtime) if path.exists() else 0      # a new file under the same id gets a new thumbnail
        cache = S["project"] / "atlas" / "thumbs" / f"{uid}_{w}_{stamp}.jpg"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as im:
                im = im.convert("RGB"); im.thumbnail((w, w)); im.save(cache, quality=84)
        return send_file(cache)
    return send_file(path)


@app.get("/api/curve/<uid>")
def curve(uid):
    f = S["project"] / "atlas" / "curves" / f"{uid}.json"
    if not f.exists():
        abort(404)
    return send_file(f)


@app.post("/api/scene")
def scene():
    try:
        spec = make_spec(request.get_json(force=True))
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    sid = uuid.uuid4().hex[:8]
    S["scenes"][sid] = spec
    return jsonify({"scene_id": sid, "spec": ui_spec(spec),
                    "sound": ({k: spec["sound"][k] for k in ("uid", "title", "hz", "duration", "onsets")} | {"fade_out": spec["sound"].get("fade_out"), "rms": spec["sound"]["rms"], "centroid": spec["sound"]["centroid"]}) if spec["sound"] else None,
                    "set_info": set_info_for(spec)})


def ui_spec(spec):
    """The scene without the heavy meshes (they are only needed by Blender and the 3D snapshot)."""
    out = {k: spec[k] for k in ("title", "stage", "instruments", "cues", "animation", "camera", "context", "world", "camera_mode")}
    out["agents"] = spec.get("agents", [])
    out["scenes"] = spec.get("scenes") or []
    out["set"] = [{k: v for k, v in f.items() if k != "mesh"} | {"has_mesh": "mesh" in f} for f in spec["set"]]
    out["costumes"] = [{k: v for k, v in c.items() if k != "figure"} for c in spec["costumes"]]
    out["motion"] = spec["motion"]
    out["timeline"] = spec.get("timeline")
    out["path_info"] = spec.get("path_info")
    return out


def set_info_for(spec):
    uid = body_set(spec)
    if not uid or uid not in S["pieces"]:
        return None
    pieces, info = S["pieces"][uid]
    return {**info, "pieces": [{k: p.get(k) for k in ("id", "role", "steps", "bbox", "color", "area")} for p in pieces]}


@app.post("/api/set_analysis")
def api_set_analysis():
    """Read a hand-drawn design: pieces, roles, step counts and the overlay picture. Cached; force=true re-reads."""
    body = request.get_json(force=True)
    uid = body.get("uid")
    if uid not in S["by_uid"]:
        return jsonify({"error": "Unknown picture."}), 400
    try:
        if body.get("force") or uid not in S["pieces"]:
            extract_pieces(uid, body.get("method", "auto"), body.get("detail", "high"))
        pieces, info = S["pieces"][uid]
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    return jsonify({"uid": uid, "info": {**info, "pieces": [{k: p.get(k) for k in ("id", "role", "steps", "bbox", "color", "area")} for p in pieces]}})


@app.post("/api/costume_analysis")
def api_costume_analysis():
    body = request.get_json(force=True)
    uid = body.get("uid")
    if uid not in S["by_uid"]:
        return jsonify({"error": "Unknown picture."}), 400
    try:
        key = ("costume", uid)
        if key not in S["pieces"]:
            S["pieces"][key] = dt.costume_cutout(S["project"], S["by_uid"][uid], cutout_dir() / "costumes")
        c = S["pieces"][key]
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    m = c["model"]
    return jsonify({"uid": uid, "analysis": c["analysis"], "model": {k: m[k] for k in ("garment", "legs", "bands", "skin", "hair", "torso", "sleeve", "lower", "hem", "shoe")}})


@app.get("/api/motion/<uid>")
def api_motion(uid):
    r = S["by_uid"].get(uid)
    if not r or not r.get("motion_file"):
        abort(404)
    return send_file(S["project"] / r["motion_file"])


@app.post("/api/save_motion")
def api_save_motion():
    """Save the choreography of a built scene as a new, searchable 'motion' item (the dataset grows)."""
    body = request.get_json(force=True)
    spec = S["scenes"].get(body.get("scene_id", ""))
    if not spec or not spec.get("motion", {}).get("chars"):
        return jsonify({"error": "Build a stage with at least one costume first."}), 400
    mo = spec["motion"]
    n = len([r for r in S["items"] if r["medium"] == "motion"]) + 1
    uid = f"m{n:04d}"
    tracks = []
    for c in mo["chars"]:
        tracks.append({"id": c["uid"], "t": [round(i / mo["hz"], 2) for i in range(mo["n"])], "x": c["x"], "y": c["y"],
                       "arms_up": [1.0 if min(a, b) < -0.9 else 0.0 for a, b in zip(c["armL"], c["armR"])], "stage": True})
    atlas = S["project"] / "atlas"
    (atlas / "motion").mkdir(parents=True, exist_ok=True)
    (atlas / "motion" / f"g_{uid}.json").write_text(json.dumps({"hz": mo["hz"], "stage_coords": True, "tracks": tracks}))
    cue_titles = [S["by_uid"][c["uid"]]["title"] for c in spec["cues"] if c["uid"] in S["by_uid"]] if spec.get("cues") else []
    snd = spec.get("sound") or {}
    title = (body.get("title") or "").strip() or f"Choreography {n}"
    speed = float(np.mean([np.hypot(np.diff(c["x"]), np.diff(c["y"])).mean() * mo["hz"] for c in mo["chars"]]))
    item = {"uid": uid, "medium": "motion", "title": title, "source": "Generated by Stage Atlas",
            "description": f"Generated from lighting cues: {', '.join(cue_titles)}. Sound: {snd.get('title', 'none')}. Camera: {spec.get('camera_mode')}.",
            "tags": ["generated", "choreography", f"{len(tracks)} character(s)"] + [w for t in cue_titles for w in t.lower().split()][:8],
            "page_url": "", "file": "", "motion_file": f"atlas/motion/g_{uid}.json",
            "video": {"duration": spec["animation"]["seconds"], "people": len(tracks), "activity_label": "slow" if speed < 0.6 else "lively",
                      "brightness_label": "mid", "activity": round(speed, 2)},
            "info": f"generated, {len(tracks)} track(s), {spec['animation']['seconds']:.0f} s"}
    gf = atlas / "generated.json"
    data = json.loads(gf.read_text()) if gf.exists() else {"items": []}
    data["items"].append(item)
    gf.write_text(json.dumps(data))
    S["items"].append(item)
    S["by_uid"][uid] = item
    S["idx"]["motion"].append(uid)
    return jsonify({"uid": uid, "title": title})


@app.get("/api/agents")
def api_agents():
    """The agents' archives: one per choreographer folder in raw/videos."""
    groups = {}
    for r in S["items"]:
        if r["medium"] == "video" and r.get("choreographer"):
            groups.setdefault(r["choreographer"], []).append({"uid": r["uid"], "title": r["title"], "analysed": bool(r.get("motion_file"))})
    return jsonify({"agents": [{"name": n, "videos": v, "info": vc.choreographer_info(S["project"], n)[:200]} for n, v in sorted(groups.items())]})


def _tracks_of(uid):
    row = S["by_uid"].get(uid)
    if not row or not row.get("motion_file"):
        return None, []
    mo = json.loads((S["project"] / row["motion_file"]).read_text())
    return row, mo.get("tracks", [])


@app.get("/api/people")
def api_people():
    """The people found in one video (the tracks), longest first, so that a dancer can use the movement of one of them."""
    row, tracks = _tracks_of(request.args.get("uid", ""))
    if row is None:
        return jsonify({"people": []})
    return jsonify({"people": [{"i": i, "seconds": round(float(tr["t"][-1] - tr["t"][0]), 1) if tr.get("t") else 0.0,
                                "from": round(float(tr["t"][0]), 1) if tr.get("t") else 0.0,
                                "has_skeleton": bool(tr.get("kp"))} for i, tr in enumerate(tracks)]})


@app.get("/api/person_thumb")
def api_person_thumb():
    """A small picture of one person of a video (cropped around the skeleton in the middle of the time he or she is seen)."""
    import cv2
    uid, i = request.args.get("uid", ""), int(request.args.get("i", 0))
    row, tracks = _tracks_of(uid)
    if row is None or i >= len(tracks):
        abort(404)
    f = S["project"] / "atlas" / "person_thumbs" / f"{uid}_{i}_{int((S['project'] / row['file']).stat().st_mtime)}.jpg"
    if not f.exists():
        tr = tracks[i]
        k = len(tr["t"]) // 2
        t = float(tr["t"][k])
        cap = cv2.VideoCapture(str(S["project"] / row["file"]))
        fps_, n_ = cap.get(cv2.CAP_PROP_FPS) or 25.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        if n_ and t * fps_ >= n_ - 1:
            t = max(0.0, (n_ - 2) / fps_)                       # the track ends after the end of the file (should not happen): last frame
        fr, ok = None, False
        want = int(max(0, t * fps_))
        cap.set(cv2.CAP_PROP_POS_FRAMES, want)                  # seeking by frame number works on more OpenCV builds than seeking by milliseconds
        ok, fr = cap.read()
        if not ok:                                              # seeking failed: read the video from the start
            cap.release()
            cap = cv2.VideoCapture(str(S["project"] / row["file"]))
            for _ in range(want + 1):
                ok, fr_ = cap.read()
                if not ok:
                    break
                fr = fr_
            ok = fr is not None
        cap.release()
        if not ok:
            print("person_thumb: could not read", row["file"], flush=True)
            abort(404)
        H, W = fr.shape[:2]
        pts = [p for p in (tr.get("kp") or [[]])[min(k, len(tr.get("kp") or [[]]) - 1)] if len(p) > 2 and p[2] > 0.3]
        if pts:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        else:
            cx = float(tr["x"][k]); x0, x1, y0, y1 = cx - 0.12, cx + 0.12, 0.1, 0.95
        px, py = 0.25 * (x1 - x0) + 0.03, 0.12 * (y1 - y0) + 0.03
        a, b, c, d = int(max(0, (x0 - px)) * W), int(min(1, (x1 + px)) * W), int(max(0, (y0 - py)) * H), int(min(1, (y1 + py)) * H)
        crop = fr[c:d, a:b] if (b - a > 8 and d - c > 8) else fr
        sc = 160.0 / max(crop.shape[:2])
        crop = cv2.resize(crop, (max(8, int(crop.shape[1] * sc)), max(8, int(crop.shape[0] * sc))))
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return send_file(f)


@app.get("/api/agent/status")
def api_agent_status():
    return jsonify(agent.status(request.args.get("model", "qwen2.5:3b")))


def _line(r):
    lt, sn, v = r.get("lighting"), r.get("sound"), r.get("video")
    if sn:
        return f'"{r["title"][:60]}"; {sn.get("brightness_label")} tone, {sn.get("dynamics_label")}, {sn.get("onsets_per_s_label")} rhythm'
    if lt and r.get("category") == "photo":
        return f'"{r["title"][:60]}"; {lt.get("gel_name")} light from {lt.get("direction")}, brightness {lt.get("brightness", 0):.2f}, {lt.get("warmth_label")}'
    if v:
        return f'"{r["title"][:60]}"; {r.get("info", "")}'
    return f'"{r["title"][:70]}"'


@app.post("/api/agent")
def api_agent():
    """Director: search finds candidates for the brief, the local language model chooses and explains."""
    body = request.get_json(force=True)
    brief = (body.get("brief") or "").strip()
    if not brief:
        return jsonify({"error": "Write a short brief first."}), 400
    def find(medium, n, cat=None):
        flt = {"category": [cat]} if cat else {}
        res = do_search({"q": brief, "medium": medium, "filters": flt, "limit": n})["items"]
        got = [c["uid"] for c in res]
        if len(got) < n:                                    # words matched too little: add other items so the model still has a choice
            import random
            pool = [u for u in (S["idx"]["video"] if medium == "video" else S["idx"][medium])
                    if u not in got and (not cat or S["by_uid"][u].get("category") == cat)]
            random.Random(brief).shuffle(pool)
            got += pool[:n - len(got)]
        return [{"uid": u, "line": _line(S["by_uid"][u])} for u in got]
    cands = {"cues": find("image", 10, "photo"), "sets": find("image", 6, "drawing"), "costumes": find("image", 6, "costume"),
             "sounds": find("sound", 6), "videos": find("video", 5)}
    cands["videos"] = [c for c in cands["videos"] if S["by_uid"][c["uid"]]["medium"] == "video"]
    plan = agent.direct(brief, cands, body.get("model") or "qwen2.5:3b")
    plan["candidates"] = {k: len(v) for k, v in cands.items()}
    return jsonify({"plan": plan})


@app.get("/api/preview3d.png")
def api_preview3d():
    """3D snapshot of the scene (geometry + mannequins in pose + light pools), drawn with matplotlib."""
    import scene_preview
    spec = S["scenes"].get(request.args.get("scene_id", "")) or abort(404)
    t = float(request.args.get("t", 0))
    buf = io.BytesIO()
    f = Path(tempfile.gettempdir()) / f"stage_atlas_preview_{uuid.uuid4().hex[:6]}.png"
    if request.args.get("elev") == "pic":
        scene_preview.audience_png(spec, t, f)
    else:
        elev, azim = float(request.args.get("elev", 24)), float(request.args.get("azim", -62))
        scene_preview.preview_png(spec, t, f, elev=elev, azim=azim)
    buf.write(f.read_bytes())
    f.unlink(missing_ok=True)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


def body_set(spec):
    return spec.get("set_uid")


@app.get("/api/cutout")
def api_cutout():
    """Serve a cut-out PNG, but only from the cutouts folder."""
    f = Path(request.args.get("path", "")).resolve()
    root = cutout_dir().resolve()
    if root not in f.parents or not f.exists():
        abort(404)
    return send_file(f)


@app.post("/api/category")
def api_category():
    body = request.get_json(force=True)
    uid, cat = body.get("uid"), body.get("category")
    if uid not in S["by_uid"] or cat not in dt.CATEGORIES:
        return jsonify({"error": "Unknown picture or category."}), 400
    f = S["project"] / "atlas" / "overrides.json"
    ov = json.loads(f.read_text()) if f.exists() else {}
    ov[uid] = cat
    f.write_text(json.dumps(ov, indent=1))
    S["by_uid"][uid]["category"], S["by_uid"][uid]["category_reason"] = cat, "set by you"
    return jsonify({"ok": True, "facets": facets()})


@app.get("/api/script/<sid>")
def script(sid):
    spec = S["scenes"].get(sid) or abort(404)
    buf = io.BytesIO(bsb.blender_code(spec).encode("utf-8"))
    return send_file(buf, mimetype="text/x-python", as_attachment=True, download_name="stage_atlas_blender.py")


@app.post("/api/blender/check")
def blender_check():
    body = request.get_json(force=True) or {}
    if body.get("server"):
        S["server"] = body["server"]
        (S["project"] / "atlas" / "mcp_server.json").write_text(json.dumps(S["server"], indent=1))
    return jsonify(mcp_bridge.check(S["server"]))


@app.post("/api/blender/send")
def blender_send():
    body = request.get_json(force=True)
    spec = S["scenes"].get(body.get("scene_id"))
    if not spec:
        return jsonify({"error": "Build the scene first."}), 400
    try:
        res = mcp_bridge.run_blender_codes(S["server"], bsb.blender_chunks(spec))
        note = ""
        if "VERIFY: no collection" in res.get("verify", ""):
            note = "Blender accepted the scripts but the collection StageAtlas is not in the open file."
        elif res["confirmed_by_scene"] is False and not res["confirmed_by_output"] and "VERIFY" not in res.get("verify", ""):
            note = ("Blender accepted the scripts but the scene does not show the StageAtlas objects. "
                    "Check that the MCP add-on is connected to the Blender window you are looking at.")
        return jsonify({"ok": not note, "error": note, **res})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)[:1500]}), 200


@app.post("/api/blender/ping")
def blender_ping():
    try:
        return jsonify({"ok": True, **mcp_bridge.ping(S["server"])})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)[:1500]})


@app.post("/api/blender/render")
def blender_render():
    body = request.get_json(force=True)
    out = str((S["project"] / "atlas" / "render_frame.png").resolve())
    try:
        res = mcp_bridge.run_blender_code(S["server"], bsb.render_code(out, int(body.get("frame", 1))))
        return jsonify({"ok": True, "output": res["output"], "path": out})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)[:600]})


@app.get("/api/render.png")
def render_png():
    f = S["project"] / "atlas" / "render_frame.png"
    if not f.exists():
        abort(404)
    return send_file(f)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-models", action="store_true", help="keyword search only (do not load CLIP/CLAP)")
    a = ap.parse_args(argv)
    load_catalogue(a.project, a.no_models)
    print(f"Stage Atlas: {len(S['items'])} items. Open http://127.0.0.1:{a.port}")
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
