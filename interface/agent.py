"""
Director agent on a local Ollama model.

The model does not search the catalogue. The catalogue search (CLIP / CLAP / keywords) finds candidates for a brief;
the model reads the short descriptions and chooses: which pictures become lighting cues (in order), which drawing is the
set, which costumes, which sound, which video gives the movement, which camera. If the model is not running or answers
badly, a plain rule (the best search results) is used, and the result says so.
"""
import json
import urllib.request

OLLAMA = "http://127.0.0.1:11434"
CAMERAS = ["wide", "follow", "pov", "cycle"]

SYSTEM = (
    "You are the director of a small theatre piece. You get a brief and lists of candidate material, each with an id. "
    "Choose only from the ids that are listed. Answer with one JSON object and nothing else, with these keys: "
    '"cues" (2 to 4 picture ids, in the order they should happen), "set" (one drawing id or null), '
    '"costumes" (0 to 3 costume ids), "sound" (one sound id or null), "video" (one video id or null, it gives the movement), '
    '"camera" (one of wide, follow, pov, cycle), "reason" (two short sentences in English about why this fits the brief).'
)


def status(model):
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3) as r:
            names = [m["name"] for m in json.loads(r.read().decode()).get("models", [])]
    except Exception as exc:
        return {"running": False, "error": f"{type(exc).__name__}", "models": [], "has_model": False}
    base = model.split(":")[0]
    return {"running": True, "models": names, "has_model": model in names or any(n.split(":")[0] == base and ":" not in model for n in names)}


def chat(model, system, user, timeout=240):
    body = {"model": model, "stream": False, "format": "json", "keep_alive": "1m",
            "options": {"temperature": 0.3, "num_ctx": 4096, "num_predict": 450},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())["message"]["content"]


def prompt(brief, cands):
    parts = [f"BRIEF: {brief}", ""]
    for key, label in (("cues", "PICTURES (for lighting)"), ("sets", "DRAWINGS (for the set)"), ("costumes", "COSTUMES"),
                       ("sounds", "SOUNDS"), ("videos", "VIDEOS (for movement)")):
        parts.append(label + ":")
        parts += [f"- {c['uid']}: {c['line']}" for c in cands.get(key, [])] or ["- (none)"]
        parts.append("")
    return "\n".join(parts)


def _ids(cands, key):
    return {c["uid"] for c in cands.get(key, [])}


def validate(raw, cands):
    """Return a clean plan from the model's JSON, or None if it has no usable cues."""
    try:
        d = json.loads(raw)
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    cue_ids = [u for u in dict.fromkeys(d.get("cues") or []) if u in _ids(cands, "cues")][:4]
    if not cue_ids:
        return None
    one = lambda k, key: d.get(k) if d.get(k) in _ids(cands, key) else None
    return {"cues": cue_ids, "set": one("set", "sets"),
            "costumes": [u for u in dict.fromkeys(d.get("costumes") or []) if u in _ids(cands, "costumes")][:3],
            "sound": one("sound", "sounds"), "video": one("video", "videos"),
            "camera": d.get("camera") if d.get("camera") in CAMERAS else "wide", "reason": str(d.get("reason", ""))[:400]}


def fallback(cands):
    first = lambda key: (cands.get(key) or [{}])[0].get("uid")
    return {"cues": [c["uid"] for c in cands.get("cues", [])[:3]], "set": first("sets"),
            "costumes": [c["uid"] for c in cands.get("costumes", [])[:2]], "sound": first("sounds"), "video": first("videos"),
            "camera": "cycle" if cands.get("costumes") else "wide", "reason": "Best search matches for the brief (the language model was not used)."}


def direct(brief, cands, model="qwen2.5:3b"):
    st = status(model)
    if not st["running"]:
        plan = fallback(cands)
        plan.update(used_llm=False, note="Ollama is not running. Start the Ollama app, then ask again.")
        return plan
    if not st["has_model"]:
        plan = fallback(cands)
        plan.update(used_llm=False, note=f"Model {model} is not installed. In PowerShell run: ollama pull {model}")
        return plan
    try:
        raw = chat(model, SYSTEM, prompt(brief, cands))
    except Exception as exc:
        plan = fallback(cands)
        plan.update(used_llm=False, note=f"Ollama did not answer ({type(exc).__name__}). The best search matches were used.")
        return plan
    plan = validate(raw, cands)
    if plan is None:
        plan = fallback(cands)
        plan.update(used_llm=False, note="The model's answer could not be used. The best search matches were used.", raw=raw[:400])
        return plan
    plan.update(used_llm=True, model=model)
    return plan


# ---------------------------------------------------------------- dancer agents
DANCER_SYSTEM = (
    "You are one dancer-agent in a small theatre piece. You are the agent of ONE choreographer and you know ONLY your own archive, "
    "which is listed below with ids. Choose exactly one video from your archive, and the mood of the excerpt to perform: "
    "energetic, calm or varied. If other agents have already chosen, respond to them: echo, contrast or answer them, and say how. "
    'Answer with one JSON object and nothing else: {"video": id, "mood": "energetic|calm|varied", "note": one short sentence in English}.'
)


def dancer_prompt(label, name, info, videos, context, previous):
    parts = [f"YOU ARE {label}, the agent of the choreographer {name}.", ""]
    if info:
        parts += ["ABOUT YOUR CHOREOGRAPHER:", info[:900], ""]
    parts.append("YOUR ARCHIVE (videos):")
    parts += [f"- {v['uid']}: {v['line']}" for v in videos] or ["- (empty)"]
    parts += ["", "THE PIECE: " + context, ""]
    if previous:
        parts.append("WHAT THE OTHER AGENTS HAVE CHOSEN:")
        parts += [f"- {p['label']} ({p['choreographer']}): '{p['video_title']}', mood {p['mood']}. {p['note']}" for p in previous]
    else:
        parts.append("You are the first agent to choose.")
    return "\n".join(parts)


def dancer_choose(model, label, name, info, videos, context, previous, index=0):
    """videos: [{'uid', 'line'}]. Returns {'video', 'mood', 'note', 'used_llm'}; a plain rule answers when the model is not available."""
    def rule(note):
        ids = [v["uid"] for v in videos]
        last = previous[-1]["mood"] if previous else None
        mood = "calm" if last == "energetic" else "energetic"
        return {"video": ids[index % len(ids)], "mood": mood, "note": note, "used_llm": False}
    if not videos:
        return None
    st = status(model)
    if not st["running"] or not st["has_model"]:
        return rule("Chosen by a rule (the local model is not running): " + ("contrast with the previous agent." if previous else "first agent leads."))
    try:
        raw = chat(model, DANCER_SYSTEM, dancer_prompt(label, name, info, videos, context, previous))
        d = json.loads(raw)
        vid = d.get("video") if d.get("video") in {v["uid"] for v in videos} else None
        if vid is None:
            return rule("The model's answer could not be used; a rule chose.")
        mood = d.get("mood") if d.get("mood") in ("energetic", "calm", "varied") else "varied"
        return {"video": vid, "mood": mood, "note": str(d.get("note", ""))[:240], "used_llm": True}
    except Exception as exc:
        return rule(f"The model did not answer ({type(exc).__name__}); a rule chose.")
