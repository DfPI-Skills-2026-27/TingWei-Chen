"""
Turns a scene spec (scene_spec.build_scene) into ONE Python script that Blender runs.
The script is sent over MCP (see mcp_bridge.py). It is safe to run again: it deletes and rebuilds
only the collection named "StageAtlas". Always run it on a COPY of your .blend file.
"""
import base64
import json
import textwrap

import numpy as np

import scene_spec as ss

COLLECTION = "StageAtlas"


def bake_keys(spec, step=4):
    """Sample the cue states and the sound gain every `step` frames (done here, so Blender only keyframes)."""
    fps, seconds = spec["animation"]["fps"], spec["animation"]["seconds"]
    frames = int(round(fps * seconds))
    keys = []
    for f in list(range(1, frames + 1, step)) + [frames]:
        t = (f - 1) / fps
        states = ss.state_at(spec, t)
        gain, tint = ss.sound_gain(spec, t)
        lights = []
        for s in states:
            col = np.array(s["color"], dtype=float)
            if spec["animation"].get("tint_with_sound") and spec.get("sound"):
                warm, cool = np.array([1.0, 0.72, 0.45]), np.array([0.62, 0.78, 1.0])
                col = 0.8 * col + 0.2 * (warm * (1 - tint) + cool * tint)
            watts = float(s["power"]) * gain * spec["animation"]["max_power_w"] if s["on"] else 0.0
            lights.append({"w": round(watts, 2), "c": [round(float(x), 4) for x in col],
                           "t": [round(float(x), 3) for x in s["target"]], "b": round(float(s["beam_deg"]), 1)})
        keys.append({"f": f, "lights": lights})
    return keys, frames


def build_payload(spec, step=4):
    keys, frames = bake_keys(spec, step)
    costumes = [{k: v for k, v in c.items() if k not in ("figure", "model", "palette")} for c in spec.get("costumes", [])]
    return {"title": spec["title"], "stage": spec["stage"], "instruments": spec["instruments"],
            "set": spec.get("set", []), "costumes": costumes, "world": spec["world"], "camera": spec["camera"],
            "fps": spec["animation"]["fps"], "frames": frames, "keys": keys,
            "sound_file": (spec.get("sound") or {}).get("file"), "timeline": spec.get("timeline"), "fade_out": (spec.get("sound") or {}).get("fade_out")}


COMMON = r'''
import base64, json, math
import bpy
P = json.loads(base64.b64decode("__PAYLOAD__").decode("utf-8"))
LOOK = (P.get("world") or {}).get("look", "cinematic")
NAME = "__COLLECTION__"
PREFIX = ("Spot_", "Aim_", "Stage_", "Set_", "Costume_", "StageAtlas_")

def hex_rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]

def material(name, rgb, rough=0.8):
    m = bpy.data.materials.new("StageAtlas_" + name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = rough
    return m

def cmat(hx, rough=0.75):
    nm = "c" + hx.lstrip("#")
    m = bpy.data.materials.get("StageAtlas_" + nm)
    return m if m else material(nm, hex_rgb(hx), rough)

def get_col():
    c = bpy.data.collections.get(NAME)
    if c is None:
        c = bpy.data.collections.new(NAME)
        bpy.context.scene.collection.children.link(c)
    return c

def wrap_material(name, path):
    """The costume drawing as the surface of the mannequin parts (front projection, UVs are made in Python)."""
    m = bpy.data.materials.new("StageAtlas_" + name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.85
    return m

def mesh_object(name, m, parent=None, loc=(0.0, 0.0, 0.0), smooth=False, tex_mat=None):
    """Plain vertex and face lists (made in Python) become a Blender object. No bpy.ops needed."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in m["verts"]], [], [tuple(f) for f in m["faces"]])
    me.update()
    use_tex = tex_mat is not None and bool(m.get("uv") or m.get("uvproj"))
    if use_tex:
        me.materials.append(tex_mat)
        uvl = me.uv_layers.new(name="UVMap")
        if m.get("uvproj"):
            ox, oz, uw, uh = m["uvproj"]
            vv = m["verts"]
            for poly, f in zip(me.polygons, m["faces"]):
                for k, li in enumerate(range(poly.loop_start, poly.loop_start + poly.loop_total)):
                    p3 = vv[f[k]]
                    uvl.data[li].uv = (min(max((p3[0] + ox) / uw, 0.0), 1.0), min(max((p3[2] + oz) / uh, 0.0), 1.0))
        else:
            for poly, fuv in zip(me.polygons, m["uv"]):
                for k, li in enumerate(range(poly.loop_start, poly.loop_start + poly.loop_total)):
                    uvl.data[li].uv = (fuv[k][0], fuv[k][1])
    else:
        for hx in m["mats"]:
            me.materials.append(cmat(hx))
        for poly, mi in zip(me.polygons, m["fmat"]):
            poly.material_index = mi
    if smooth:
        try:
            for poly in me.polygons:
                poly.use_smooth = True
        except Exception:
            try:
                me.shade_smooth()
            except Exception:
                pass
    ob = bpy.data.objects.new(name, me)
    get_col().objects.link(ob)
    if parent is not None:
        ob.parent = parent
    ob.location = loc
    return ob

def tex_material(name, path, fallback_rgb):
    """Material that shows the cut-out picture (with its transparency). Falls back to a flat colour."""
    m = bpy.data.materials.new("StageAtlas_" + name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        return m
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.9
    bsdf.inputs["Base Color"].default_value = (fallback_rgb[0], fallback_rgb[1], fallback_rgb[2], 1.0)
    try:
        img = bpy.data.images.load(path, check_existing=True)
        try:
            img.reload()
        except Exception:
            pass
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = img
        m.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        m.node_tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        try:
            m.surface_render_method = "DITHERED"
        except Exception:
            try:
                m.blend_method = "HASHED"
            except Exception:
                pass
    except Exception as exc:
        print("texture not loaded, flat colour used:", name, exc)
    return m
'''

SETUP = r'''
try:
    # a heavy viewport (ray tracing, volumes) can keep Blender so busy that the link times out: make it light while building
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.type = "SOLID"
    bpy.context.scene.eevee.use_raytracing = False
except Exception as exc:
    print("viewport not changed:", exc)

def cleanup():
    col = bpy.data.collections.get(NAME)
    if col:
        for ob in list(col.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(col)
    for coll in (bpy.data.lights, bpy.data.meshes, bpy.data.cameras, bpy.data.materials):
        for d in list(coll):
            if d.name.startswith(PREFIX) and d.users == 0:
                coll.remove(d)

cleanup()
col = bpy.data.collections.new(NAME)
bpy.context.scene.collection.children.link(col)

def link(ob):
    col.objects.link(ob)
    return ob

VERTS = [(-.5, -.5, -.5), (.5, -.5, -.5), (.5, .5, -.5), (-.5, .5, -.5), (-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5)]
FACES = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]

def box(name, loc, size, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(VERTS, [], FACES)
    me.update()
    ob = bpy.data.objects.new(name, me)
    link(ob)
    ob.location = loc
    ob.scale = size
    me.materials.append(mat)
    return ob

W, D, H = P["stage"]["width"], P["stage"]["depth"], P["stage"]["height"]
box("Stage_floor", (0, D / 2, -0.05), (W, D, 0.1), material("floor", (0.05, 0.05, 0.055), 0.16 if LOOK == "cinematic" else 0.35))
wall_mat = material("wall", (0.02, 0.02, 0.025))
for side, nm in ((-1, "L"), (1, "R")):
    box("Stage_wall_" + nm, (side * (W / 2 + 0.05), D / 2, H / 2), (0.1, D, H), wall_mat)
# a black board right behind the back picture: however small the picture is, nothing but black shows around it
box("Stage_back_board", (0, D - 0.18, H / 2), (W + 0.2, 0.1, H), material("back_board", (0.0, 0.0, 0.0), 1.0))

PV = [(-.5, 0, 0), (.5, 0, 0), (.5, 0, 1), (-.5, 0, 1)]

def cutout(name, loc, w, h, thick, mat, crop=None):
    """A picture on a vertical plane facing the audience, thickened with a Solidify modifier."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(PV, [], [(0, 1, 2, 3)])
    me.update()
    try:
        uv = me.uv_layers.new(name="UVMap")
        c0 = crop or (0.0, 0.0, 1.0, 1.0)
        for i, co in enumerate([(c0[0], c0[1]), (c0[2], c0[1]), (c0[2], c0[3]), (c0[0], c0[3])]):
            uv.data[i].uv = co
    except Exception as exc:
        print("uv skipped:", exc)
    ob = bpy.data.objects.new(name, me)
    link(ob)
    ob.location = loc
    ob.scale = (w, 1.0, h)
    me.materials.append(mat)
    if thick > 0.02:
        md = ob.modifiers.new("Solidify", "SOLIDIFY")
        md.thickness = thick / 1.0
        md.offset = 1.0
    return ob

def sphere(name, loc, radii, mat, seg=28, rings=14):
    """A smooth ellipsoid (a unit sphere scaled) made from plain vertices."""
    verts, faces = [(0.0, 0.0, 1.0)], []
    for r in range(1, rings):
        ph = math.pi * r / rings
        for k in range(seg):
            th = 2 * math.pi * k / seg
            verts.append((math.sin(ph) * math.cos(th), math.sin(ph) * math.sin(th), math.cos(ph)))
    verts.append((0.0, 0.0, -1.0))
    for k in range(seg):
        faces.append((0, 1 + k, 1 + (k + 1) % seg))
    for r in range(rings - 2):
        a0, a1 = 1 + r * seg, 1 + (r + 1) * seg
        for k in range(seg):
            k2 = (k + 1) % seg
            faces.append((a0 + k, a1 + k, a1 + k2, a0 + k2))
    last = len(verts) - 1
    base = 1 + (rings - 2) * seg
    for k in range(seg):
        faces.append((last, base + (k + 1) % seg, base + k))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    for pl in me.polygons:
        pl.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    link(ob)
    ob.location = loc
    ob.scale = radii
    me.materials.append(mat)
    return ob

def volume(piece, nm):
    """3D mode: the shape of the piece as a solid form. Its front face is where the flat picture would stand."""
    g = piece["geo"]
    x, y, z, w, h = piece["x"], piece["y"], piece["z"], max(piece["w"], 0.2), max(piece["h"], 0.2)
    vm = material("vol_" + piece["id"], hex_rgb(piece["color"]), 0.55)
    d = float(g["d"])
    if g["kind"] == "ellipsoid":
        sphere(nm, (x, y + d / 2.0, z + h / 2.0), (w / 2.0, d / 2.0, h / 2.0), vm)
    elif g["kind"] == "steps":
        n = int(g["n"])
        for k in range(n):
            hk = h * (k + 1) / n
            yc = y - (n - 1 - k) * d + d / 2.0
            box("%s_step%d" % (nm, k), (x, yc, z + hk / 2.0), (w, d, hk), vm)
    else:
        box(nm, (x, y + d / 2.0, z + h / 2.0), (w, d, h), vm)

n_mesh = 0
for piece in P["set"]:
    nm = "Set_%s_%s" % (piece["role"], piece["id"])
    if piece.get("solid_pending"):
        continue
    if piece.get("geo"):
        volume(piece, nm)
        n_mesh += 1
        continue
    mat = tex_material("set_" + piece["id"], piece.get("texture") or "", hex_rgb(piece["color"]))
    if piece.get("mesh"):
        mesh_object(nm, piece["mesh"], None, (piece["x"], piece["y"], piece["z"]), smooth=piece["role"] in ("sculpture", "column") or bool(piece.get("solid")),
                    tex_mat=mat if piece.get("solid") else None)
        n_mesh += 1
        continue
    cutout(nm, (piece["x"], piece["y"], piece["z"]), max(piece["w"], 0.2), max(piece["h"], 0.2), piece["thick"], mat, piece.get("uvcrop"))

scn = bpy.context.scene
try:
    if scn.world is None:
        scn.world = bpy.data.worlds.new("StageWorld")
    scn.world.use_nodes = True
    bg = scn.world.node_tree.nodes.get("Background")
    if bg:
        a = float(P["world"]["ambient"])
        ac = P["world"].get("ambient_color") or [1.0, 1.0, 1.2]
        bg.inputs[0].default_value = (a * ac[0], a * ac[1], a * ac[2], 1.0)
        bg.inputs[1].default_value = 1.0
except Exception as exc:
    print("world setup skipped:", exc)
try:
    hz = float(P["world"].get("haze", 0.0))
    if hz > 0.01:
        nt = scn.world.node_tree
        wout = nt.nodes.get("World Output")
        vs = nt.nodes.new("ShaderNodeVolumeScatter")
        vs.inputs["Density"].default_value = hz * 0.02
        nt.links.new(vs.outputs["Volume"], wout.inputs["Volume"])
        print("STAGEATLAS_OK haze: volume scatter density", round(hz * 0.02, 4))
except Exception as exc:
    print("STAGEATLAS_WARN haze not added:", exc)

def lamp_mesh():
    """A small stage-lamp body (a barrel with a wider front ring), built from plain vertices. Points along local -Z."""
    n = 14
    rings = [(0.16, 0.30), (0.16, -0.02), (0.20, -0.04), (0.20, -0.12)]
    verts, faces = [], []
    for r, z in rings:
        for k in range(n):
            a = 2 * math.pi * k / n
            verts.append((r * math.cos(a), r * math.sin(a), z))
    for ri in range(len(rings) - 1):
        for k in range(n):
            a, b = ri * n + k, ri * n + (k + 1) % n
            faces.append((a, b, b + n, a + n))
    faces.append(tuple(range(n - 1, -1, -1)))
    me = bpy.data.meshes.new("LampBody")
    me.from_pydata(verts, [], faces)
    me.update()
    try:
        for p in me.polygons:
            p.use_smooth = True
    except Exception:
        pass
    return me


if LOOK == "cinematic" and P["instruments"]:
    try:
        zs = sorted(float(i["position"][2]) for i in P["instruments"])
        ys = sorted(set(round(float(i["position"][1]), 1) for i in P["instruments"]))
        tm = material("truss", (0.04, 0.04, 0.045), 0.5)
        for yy in ys:
            box("Truss_%s" % str(yy).replace(".", "_").replace("-", "m"), (0, yy, zs[-1] + 0.35), (W, 0.12, 0.08), tm)
    except Exception as exc:
        print("STAGEATLAS_WARN truss skipped:", exc)

for inst in P["instruments"]:
    i = inst["index"]
    px, py, pz = inst["position"]
    tgt = bpy.data.objects.new("Aim_%d" % i, None)
    link(tgt)
    tgt.empty_display_type = "SPHERE"
    tgt.empty_display_size = 0.15
    ld = bpy.data.lights.new("Spot_%d" % i, "SPOT")
    ld.spot_size = math.radians(40)
    ld.spot_blend = 0.4
    ld.energy = 0.0
    ld.shadow_soft_size = 0.1
    ob = bpy.data.objects.new("Spot_%d" % i, ld)
    link(ob)
    ob.location = (px, py, pz)
    if LOOK == "cinematic":
        try:
            ld.volume_factor = 1.0          # the beam shows up in the haze
            ld.spot_blend = 0.55
            ld.shadow_soft_size = 0.18
        except Exception:
            pass
        cyl = lamp_mesh()
        body = bpy.data.objects.new("Lamp_%d" % i, cyl)
        link(body)
        body.parent = ob
        body.location = (0, 0, 0.0)
        cyl.materials.append(material("lamp", (0.03, 0.03, 0.035), 0.4))
    con = ob.constraints.new("TRACK_TO")
    con.target = tgt
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"

cam_d = bpy.data.cameras.new("Stage_cam")
cam_d.lens = P["camera"]["lens"]
try:
    cam_d.sensor_width = 36.0
except Exception:
    pass
cam = bpy.data.objects.new("Stage_cam", cam_d)
link(cam)
cam.location = P["camera"]["position"]
cam_t = bpy.data.objects.new("Stage_cam_target", None)
link(cam_t)
cam_t.location = P["camera"]["target"]
c = cam.constraints.new("TRACK_TO")
c.target = cam_t
c.track_axis = "TRACK_NEGATIVE_Z"
c.up_axis = "UP_Y"
scn.camera = cam
cam_d.clip_end = 200.0
print("STAGEATLAS_OK setup: %d spots, %d set pieces (%d built from geometry), %d costumes follow" % (len(P["instruments"]), len(P["set"]), n_mesh, len(P.get("costumes", []))))
'''

ANIM = r'''
for key in P["keys"]:
    f = key["f"]
    for i, st in enumerate(key["lights"]):
        ob = bpy.data.objects["Spot_%d" % i]
        ld = ob.data
        tgt = bpy.data.objects["Aim_%d" % i]
        ld.energy = st["w"]
        ld.color = st["c"]
        ld.spot_size = math.radians(max(8.0, st["b"] * 1.6))
        tgt.location = st["t"]
        ld.keyframe_insert("energy", frame=f)
        ld.keyframe_insert("color", frame=f)
        ld.keyframe_insert("spot_size", frame=f)
        tgt.keyframe_insert("location", frame=f)
print("STAGEATLAS_OK animation frames %d to %d" % (P["keys"][0]["f"], P["keys"][-1]["f"]))
'''
CHAR = r'''
uid = P["uid"]
root = bpy.data.objects.new("Costume_" + uid, None)
get_col().objects.link(root)
root.empty_display_type = "PLAIN_AXES"
root.empty_display_size = 0.3
root.location = (P["x"], P["y"], 0.0)
made = {"root": root}
tex_mat = None
if P.get("texture"):
    try:
        tex_mat = wrap_material("wrap_" + uid, P["texture"])
    except Exception as exc:
        print("STAGEATLAS_WARN drawing not wrapped (colours are used instead):", exc)
for part in P["parts"]:
    made[part["name"]] = mesh_object("Costume_%s_%s" % (uid, part["name"]), part["mesh"], made.get(part["parent"], root),
                                     tuple(part["pivot"]), smooth=True, tex_mat=tex_mat)
print("STAGEATLAS_OK character %s built: %d parts%s" % (uid, len(P["parts"]), ", drawing wrapped" if tex_mat else ""))
'''

SCENES = r'''
last = P["frames"]
for sc in P["scenes"]:
    f0, f1 = sc["f0"], sc["f1"]
    for nm in sc["objs"]:
        ob = bpy.data.objects.get(nm)
        if ob is None:
            continue
        for prop in ("hide_viewport", "hide_render"):
            if f0 > 1:
                setattr(ob, prop, True)
                ob.keyframe_insert(prop, frame=1)
            setattr(ob, prop, False)
            ob.keyframe_insert(prop, frame=max(f0, 1))
            if f1 < last:
                setattr(ob, prop, True)
                ob.keyframe_insert(prop, frame=f1)
print("STAGEATLAS_OK scenes: %d sets swap during the piece" % len(P["scenes"]))
'''

MODEL_SOLVE = r"""
import re
from mathutils import Matrix, Vector

CHILD = {"Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "LeftArm": "LeftForeArm", "LeftForeArm": "LeftHand",
         "RightArm": "RightForeArm", "RightForeArm": "RightHand", "LeftUpLeg": "LeftLeg", "LeftLeg": "LeftFoot", "LeftFoot": "LeftToeBase",
         "RightUpLeg": "RightLeg", "RightLeg": "RightFoot", "RightFoot": "RightToeBase"}

def short_name(n):
    return re.sub(r"^.*mixamorig[:_]?", "", n)

def bones_by_short(arm):
    return {short_name(b.name): b for b in arm.data.bones}

def rest_dirs(by_short):
    out = {}
    for s, c in CHILD.items():
        if s in by_short and c in by_short:
            v = by_short[c].head_local - by_short[s].head_local
            if v.length > 1e-9:
                out[s] = v.normalized()
    return out

def solve_frame(by_short, rd, targets, Fin):
    # targets: short bone name -> figure-space direction (list) or None (keep the rest direction). Fin: figure -> armature rotation.
    I = Matrix.Identity(3)
    R, D = {}, {}
    def delta(b):
        if b.name in D:
            return D[b.name]
        if b.parent is None:
            d = I.copy()
        else:
            p = b.parent
            Mp = p.matrix_local.to_3x3()
            d = delta(p) @ Mp @ rot(p) @ Mp.inverted()
        D[b.name] = d
        return d
    def rot(b):
        if b.name in R:
            return R[b.name]
        s = short_name(b.name)
        r = I.copy()
        if s in targets and s in rd:
            dl = delta(b)
            M = b.matrix_local.to_3x3()
            cur = dl @ rd[s]
            tg = targets[s]
            tgt = rd[s] if tg is None else (Fin @ Vector(tg)).normalized()
            Q = cur.rotation_difference(tgt).to_matrix()
            N = dl @ M
            r = N.inverted() @ Q @ N
        R[b.name] = r
        return r
    return {s: rot(b) for s, b in by_short.items() if s in targets}

REGION_OF = {"Head": "head", "HeadTop_End": "head", "Neck": "head", "Hips": "lower", "Spine": "torso", "Spine1": "torso", "Spine2": "torso",
             "LeftShoulder": "torso", "RightShoulder": "torso", "LeftArm": "sleeve", "LeftForeArm": "sleeve", "RightArm": "sleeve", "RightForeArm": "sleeve",
             "LeftUpLeg": "leg", "LeftLeg": "leg", "RightUpLeg": "leg", "RightLeg": "leg", "LeftFoot": "shoe", "LeftToeBase": "shoe", "LeftToe_End": "shoe",
             "RightFoot": "shoe", "RightToeBase": "shoe", "RightToe_End": "shoe"}

def region_of(short):
    if short in REGION_OF:
        return REGION_OF[short]
    if "Hand" in short:
        return "skin"
    return "torso"

def _hex(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]

def costume_vcols(co, regions, cfg, tex=None):
    # Colour of every vertex so that the costume is worn: skin on head and hands, hair on top of the head, the garment colours of
    # the costume on torso, sleeves and legs, and the picture of the costume projected from the front on torso, hips and legs.
    # co: (n, 3) metres in the figure's frame (x across, z up from the floor). regions: list of region names. tex: (h, w, 4) floats or None.
    import numpy as np
    n = len(regions)
    col = np.ones((n, 4), dtype=np.float32)
    H = float(cfg.get("height", 1.75))
    base = {k: _hex(cfg.get(k) or d) for k, d in (("skin", "#d9b99b"), ("hair", "#2a1f1a"), ("torso", "#6b7280"), ("sleeve", "#6b7280"),
                                                   ("lower", "#374151"), ("leg", "#374151"), ("shoe", "#111111"))}
    reg = np.array(regions)
    for r in ("skin", "torso", "sleeve", "lower", "leg", "shoe"):
        col[reg == r, :3] = base[r]
    head = reg == "head"
    col[head, :3] = base["skin"]
    col[head & (co[:, 2] > 0.935 * H), :3] = base["hair"]
    if tex is not None and tex.size:
        th, tw = tex.shape[:2]
        asp = float(cfg.get("aspect", 0.45))
        u = 0.5 + co[:, 0] / max(H * asp, 1e-6)
        v = co[:, 2] / H
        ok = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & np.isin(reg, ["torso", "lower", "leg"])
        iu = np.clip((u * (tw - 1)).astype(int), 0, tw - 1)
        iv = np.clip(((1.0 - v) * (th - 1)).astype(int), 0, th - 1)
        px = tex[iv, iu]
        use = ok & (px[:, 3] > 0.5)
        k = float(cfg.get("mix", 0.9))
        col[use, :3] = (1 - k) * col[use, :3] + k * px[use, :3]
    return col
"""

MODEL = r"""
import math
from mathutils import Matrix, Vector
uid = P["uid"]
ok = False
try:
    root = bpy.data.objects["Costume_" + uid]
    before = set(bpy.data.objects.keys())
    try:
        bpy.ops.import_scene.fbx(filepath=P["fbx"])
    except Exception as e1:
        print("STAGEATLAS_WARN import_scene.fbx failed (%s), trying wm.fbx_import" % str(e1)[:80])
        bpy.ops.wm.fbx_import(filepath=P["fbx"])
    new = [o for o in bpy.data.objects if o.name not in before]
    arm = next((o for o in new if o.type == "ARMATURE"), None)
    if arm is None:
        raise RuntimeError("the file has no armature")
    try:
        arm.animation_data_clear()
    except Exception:
        pass
    model = bpy.data.objects.new("Costume_%s_model" % uid, None)
    get_col().objects.link(model)
    model.parent = root
    tops = [o for o in new if o.parent is None or o.parent not in new]
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        get_col().objects.link(o)
    for o in tops:
        o.parent = model
        o.matrix_parent_inverse = Matrix.Identity(4)
    for o in new:
        o.name = "Costume_%s_m_%s" % (uid, o.name)
    arm.name = "Costume_%s_arm" % uid
    by = {}
    for b in arm.data.bones:
        by[short_name(b.name)] = b
    need = ("Hips", "LeftArm", "RightArm", "HeadTop_End", "LeftToe_End", "RightToe_End")
    miss = [n for n in need if n not in by]
    if miss:
        raise RuntimeError("bones not found: %s (is it a Mixamo model?)" % ", ".join(miss))
    A = arm.matrix_basis
    pos = lambda n: A @ by[n].head_local
    lat = pos("LeftArm") - pos("RightArm")                      # points to the figure's left, which must be +x
    yaw = -math.atan2(lat.y, lat.x)
    zmin = min(pos("LeftToe_End").z, pos("RightToe_End").z)
    s = P["target_h"] / max(pos("HeadTop_End").z - zmin, 1e-6)
    Rz = Matrix.Rotation(yaw, 4, "Z")
    ph = Rz @ (pos("Hips") * s)
    model.rotation_euler[2] = yaw
    model.scale = (s, s, s)
    model.location = (-ph.x, -ph.y, -zmin * s)
    # the costume is worn: colours of its parts on the body, and its picture projected from the front
    worn = False
    try:
        import numpy as np
        bpy.context.view_layer.update()
        cfgc = dict(P.get("costume") or {})
        tex = None
        if cfgc.get("tex"):
            try:
                img = bpy.data.images.load(cfgc["tex"], check_existing=True)
                w_, h_ = img.size
                arr = np.empty(w_ * h_ * 4, dtype=np.float32)
                img.pixels.foreach_get(arr)
                tex = arr.reshape(h_, w_, 4)[::-1]            # Blender stores the bottom row first
            except Exception as e2:
                print("STAGEATLAS_WARN costume picture not read:", str(e2)[:80])
        inv = np.array(root.matrix_world.inverted())
        for o in new:
            if o.type != "MESH":
                continue
            me = o.data
            n = len(me.vertices)
            co = np.empty(n * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(n, 3)
            wc = np.c_[co, np.ones(n)] @ np.array(o.matrix_world).T
            lc = (wc @ inv.T)[:, :3]
            gname = {i: g.name for i, g in enumerate(o.vertex_groups)}
            regions = []
            for v in me.vertices:
                best, bw = None, 0.0
                for g in v.groups:
                    if g.weight > bw:
                        best, bw = g.group, g.weight
                regions.append(region_of(short_name(gname.get(best, ""))) if best is not None else "torso")
            cols = costume_vcols(lc, regions, cfgc, tex)
            cols[:, :3] = np.power(np.clip(cols[:, :3], 0, 1), 2.2)
            attr = me.color_attributes.new("SA_Col", "FLOAT_COLOR", "POINT")
            attr.data.foreach_set("color", cols.reshape(-1).tolist())
            mat = bpy.data.materials.new("StageAtlas_%s_%s" % (uid, o.name))
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            an = mat.node_tree.nodes.new("ShaderNodeAttribute")
            an.attribute_name = "SA_Col"
            mat.node_tree.links.new(an.outputs["Color"], bsdf.inputs["Base Color"])
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.75
            me.materials.clear()
            me.materials.append(mat)
        worn = True
        print("STAGEATLAS_OK costume worn on the model for", uid)
    except Exception as e3:
        print("STAGEATLAS_WARN costume colours not painted, one colour used:", str(e3)[:100])
    if not worn:
        # every dancer gets the colour of its costume
        tint = P.get("tint")
        if tint:
            rgb = hex_rgb(tint)
            for o in new:
                if o.type != "MESH":
                    continue
                for slot in o.material_slots:
                    try:
                        m2 = slot.material.copy()
                        m2.use_nodes = True
                        bsdf = m2.node_tree.nodes.get("Principled BSDF")
                        for l in list(m2.node_tree.links):
                            if bsdf and l.to_socket == bsdf.inputs["Base Color"]:
                                m2.node_tree.links.remove(l)
                        if bsdf:
                            bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
                        slot.material = m2
                    except Exception:
                        pass
    for nm in P.get("hide", []):
        ob = bpy.data.objects.get(nm)
        if ob is not None:
            ob.hide_viewport = True
            ob.hide_render = True
    ok = True
    print("STAGEATLAS_OK human model for %s: %d objects, %d bones, scale %.3f, yaw %.0f deg" % (uid, len(new), len(by), s, math.degrees(yaw)))
except Exception as exc:
    print("STAGEATLAS_WARN human model not used, the mannequin stays:", exc)
"""

MODELMOTION = r"""
uid = P["uid"]
arm = bpy.data.objects.get("Costume_%s_arm" % uid)
model = bpy.data.objects.get("Costume_%s_model" % uid)
if arm is None or model is None:
    print("STAGEATLAS_WARN no human model for", uid, "- movement keys skipped")
else:
    by = bones_by_short(arm)
    rd = rest_dirs(by)
    Fin = (model.matrix_basis @ arm.matrix_basis).to_3x3().normalized().inverted()
    for p in arm.pose.bones:
        p.rotation_mode = "QUATERNION"
    pbs = {short_name(p.name): p for p in arm.pose.bones}
    root = bpy.data.objects.get("Costume_" + uid)
    base_z = float(arm.location.z)
    MARGIN = {"Toe_End": 0.0, "ToeBase": 0.02, "Foot": 0.08, "Leg": 0.06, "UpLeg": 0.10, "Hips": 0.10, "Head": 0.10, "Neck": 0.05,
              "Hand": 0.04, "ForeArm": 0.05, "Arm": 0.06, "Shoulder": 0.05}
    def margin(short):
        s0 = short.replace("Left", "").replace("Right", "")
        if s0.startswith("Spine"):
            return 0.10
        if any(s0.startswith(x) for x in ("Thumb", "Index", "Middle", "Ring", "Pinky")):
            return 0.015
        return MARGIN.get(s0, 0.06)
    marg = {pb.name: margin(short_name(pb.name)) for pb in arm.pose.bones}
    head_pb = next((pb for pb in arm.pose.bones if short_name(pb.name) == "Head"), None)
    eyes = []
    lifts = []
    for k, f in enumerate(P["f"]):
        tg = {b: v[k] for b, v in P["dirs"].items()}
        for s, r in solve_frame(by, rd, tg, Fin).items():
            pb = pbs[s]
            pb.rotation_quaternion = r.to_quaternion()
            pb.keyframe_insert("rotation_quaternion", frame=f)
        # floor contact: the lowest part of the body rests on the floor (feet when standing, hips when sitting, knees or hands when on the floor)
        try:
            arm.location.z = base_z
            bpy.context.view_layer.update()
            inv = root.matrix_world.inverted() if root is not None else Matrix.Identity(4)
            low = min((inv @ (arm.matrix_world @ pb.head)).z - marg[pb.name] for pb in arm.pose.bones)
            lifts.append(-float(low))
            if head_pb is not None:
                hp = inv @ (arm.matrix_world @ head_pb.head)
                eyes.append((float(hp.x), float(hp.y), float(hp.z)))
        except Exception as exc:
            lifts.append(0.0)
            if k == 0:
                print("STAGEATLAS_WARN floor contact skipped:", exc)
    sm = [sum(lifts[max(0, q - 1):q + 2]) / len(lifts[max(0, q - 1):q + 2]) for q in range(len(lifts))]
    for k, f in enumerate(P["f"]):
        arm.location.z = base_z + sm[k]
        arm.keyframe_insert("location", index=2, frame=f)
    if head_pb is not None and len(eyes) == len(P["f"]) and root is not None:
        # the eyes of the dancer for the first person camera: in front of the head bone, in the space of the dancer (it moves and turns with the dancer)
        eye = bpy.data.objects.get("Costume_%s_eye" % uid)
        if eye is None:
            eye = bpy.data.objects.new("Costume_%s_eye" % uid, None)
            get_col().objects.link(eye)
            eye.parent = root
        for k, f in enumerate(P["f"]):
            eye.location = (eyes[k][0], eyes[k][1] - 0.26, eyes[k][2] + sm[k] + 0.14)   # outside the head, in front of the face
            eye.keyframe_insert("location", frame=f)
    # the bones (orange lines), the eye marker and the root marker are hidden in the viewport: only the model itself is seen
    for ob_ in (arm, root, bpy.data.objects.get("Costume_%s_eye" % uid)):
        try:
            if ob_ is not None:
                ob_.hide_set(True)
        except Exception as exc:
            print("STAGEATLAS_WARN could not hide", getattr(ob_, "name", "?"), exc)
    print("STAGEATLAS_OK human model movement %s: %d keys; floor contact lift %.2f to %.2f m" % (uid, len(P["f"]), min(sm), max(sm)))
"""

CLOTH = r"""
import math
from mathutils import Matrix, Vector
uid = P["uid"]
root = bpy.data.objects.get("Costume_" + uid)
arm = bpy.data.objects.get("Costume_%s_arm" % uid)
body = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Costume_%s_m_" % uid)]
if root is None or arm is None or not body:
    print("STAGEATLAS_WARN cloth skipped for", uid, "- no human model")
else:
    scn = bpy.context.scene
    scn.frame_set(1)
    bpy.context.view_layer.update()
    # the garment profile (rings from the drawing): height above the floor, half width, half depth
    rings = sorted([r for r in P["rings"] if r[0] <= 1.05], key=lambda r: -r[0])
    if not rings:
        rings = [[1.0, 0.2, 0.14, 0]]
    top = {"z": 1.0, "rx": max(rings[0][1], 0.2), "ry": max(rings[0][2], 0.15)}
    hem_z = max(min(rings[-1][0], 0.7), 0.06)
    prof = [(top["z"], top["rx"], top["ry"])] + [(max(r[0], hem_z), max(r[1], 0.2), max(r[2], 0.15)) for r in rings if r[0] < top["z"] - 0.02]
    if prof[-1][0] > hem_z + 0.01:
        prof.append((hem_z, prof[-1][1] * 1.1, prof[-1][2] * 1.1))
    NZ, NA = 22, 28
    def at(z):
        zs = [p[0] for p in prof]
        for i in range(len(prof) - 1):
            if prof[i][0] >= z >= prof[i + 1][0]:
                t = (prof[i][0] - z) / max(prof[i][0] - prof[i + 1][0], 1e-6)
                return prof[i][1] + (prof[i + 1][1] - prof[i][1]) * t, prof[i][2] + (prof[i + 1][2] - prof[i][2]) * t
        return prof[-1][1], prof[-1][2]
    M0 = root.matrix_world.copy()
    verts, faces, uvs = [], [], []
    H = float(P.get("height", 1.75)); asp = float(P.get("aspect", 0.45))
    for i in range(NZ):
        z = top["z"] + (hem_z - top["z"]) * i / (NZ - 1)
        rx, ry = at(z)
        for a in range(NA):
            th = 2 * math.pi * a / NA
            lv = Vector((rx * math.sin(th), ry * math.cos(th), z))
            verts.append(M0 @ lv)
            uvs.append((0.5 + lv.x / max(H * asp, 1e-6), lv.z / H))
    for i in range(NZ - 1):
        for a in range(NA):
            b = (a + 1) % NA
            faces.append((i * NA + a, i * NA + b, (i + 1) * NA + b, (i + 1) * NA + a))
    me = bpy.data.meshes.new("Cloth_%s" % uid)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    for poly in me.polygons:
        poly.use_smooth = True
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    ob = bpy.data.objects.new("Cloth_%s" % uid, me)
    get_col().objects.link(ob)
    # material: the colour of the garment, and the picture of the costume projected from the front when there is one
    mat = bpy.data.materials.new("StageAtlas_cloth_%s" % uid)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    rgb = hex_rgb(P.get("color") or "#6b7280")
    bsdf.inputs["Base Color"].default_value = (rgb[0] ** 2.2, rgb[1] ** 2.2, rgb[2] ** 2.2, 1.0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.8
    if P.get("tex"):
        try:
            tn = mat.node_tree.nodes.new("ShaderNodeTexImage")
            tn.image = bpy.data.images.load(P["tex"], check_existing=True)
            tn.extension = "EXTEND"
            mat.node_tree.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
        except Exception as e:
            print("STAGEATLAS_WARN cloth picture not used:", str(e)[:80])
    me.materials.append(mat)
    try:
        mat.use_backface_culling = False
    except Exception:
        pass
    # the waist ring is pinned to the hips (a hook that follows the Hips bone); the rest is free
    vg = ob.vertex_groups.new(name="Pin")
    vg.add(list(range(0, NA)), 1.0, "REPLACE")
    vg.add(list(range(NA, 2 * NA)), 0.5, "REPLACE")
    hips = next((pb for pb in arm.pose.bones if pb.name.split(":")[-1] == "Hips"), None)
    hook_ob = bpy.data.objects.new("ClothHook_%s" % uid, None)
    get_col().objects.link(hook_ob)
    con = hook_ob.constraints.new("COPY_TRANSFORMS")
    con.target = arm
    con.subtarget = hips.name
    bpy.context.view_layer.update()
    hk = ob.modifiers.new("SA_Hook", "HOOK")
    hk.object = hook_ob
    hk.vertex_group = "Pin"
    try:
        hk.matrix_inverse = hook_ob.matrix_world.inverted()
    except Exception as e:
        print("STAGEATLAS_WARN hook bind:", str(e)[:80])
    cl = ob.modifiers.new("SA_Cloth", "CLOTH")
    st = cl.settings
    for k, v in (("quality", 6), ("mass", 0.25), ("tension_stiffness", 12.0), ("compression_stiffness", 12.0), ("shear_stiffness", 8.0),
                 ("bending_stiffness", 0.6), ("air_damping", 1.5), ("vertex_group_mass", "Pin"), ("pin_stiffness", 1.0)):
        try:
            setattr(st, k, v)
        except Exception as e:
            print("STAGEATLAS_WARN cloth setting", k, str(e)[:60])
    cs = cl.collision_settings
    for k, v in (("use_collision", True), ("distance_min", 0.012), ("collision_quality", 3), ("use_self_collision", False)):
        try:
            setattr(cs, k, v)
        except Exception as e:
            print("STAGEATLAS_WARN cloth collision", k, str(e)[:60])
    cl.point_cache.frame_start = 1
    cl.point_cache.frame_end = int(P["frames"])
    for o in body:
        try:
            o.modifiers.new("SA_Collision", "COLLISION")
            o.collision.thickness_outer = 0.01
        except Exception as e:
            print("STAGEATLAS_WARN collision on", o.name, str(e)[:60])
    scn.frame_set(1)
    print("STAGEATLAS_OK cloth garment for %s: %d vertices, hem %.2f m. Press Play from frame 1 once: the cloth is simulated while it plays (Physics tab > Bake keeps it)." % (uid, len(verts), hem_z))
"""

FOLLOWSPOT = r"""
import math
uid = P["uid"]
scn = bpy.context.scene
k = int(P["index"])
n_all = int(P["count"])
tgt = bpy.data.objects.new("FollowTarget_%s" % uid, None)
get_col().objects.link(tgt)
ld = bpy.data.lights.new("FollowSpot_%s" % uid, "SPOT")
ld.energy = float(P["power"])
ld.spot_size = math.radians(float(P["beam_deg"]))
ld.spot_blend = 0.55
ld.color = tuple(P["color"])
try:
    ld.shadow_soft_size = 0.25
    ld.use_shadow = True
except Exception:
    pass
lo = bpy.data.objects.new("FollowSpot_%s" % uid, ld)
get_col().objects.link(lo)
span = 4.0 if n_all < 2 else 7.0
lo.location = ((k - (n_all - 1) / 2.0) * span / max(n_all, 1) * 0.5, -2.5, 6.2)
con = lo.constraints.new("TRACK_TO")
con.target = tgt
con.track_axis = "TRACK_NEGATIVE_Z"
con.up_axis = "UP_Y"
for f, x, y, z in zip(P["f"], P["x"], P["y"], P["z"]):
    tgt.location = (x, y, 1.0 + z)
    tgt.keyframe_insert("location", frame=f)
fps = float(P["fps"])
tl = P.get("timeline")
def E(t):
    # the spot comes up when the curtain is open and goes down with the music
    if not tl:
        return 1.0
    a = max(0.0, min(1.0, (t - tl["open_end"] + 1.0) / 1.0))
    b = 1.0 if t <= tl["fade_start"] else max(0.0, 1.0 - (t - tl["fade_start"]) / max(tl["fade_end"] - tl["fade_start"], 0.1))
    return a * b
T = P["seconds"]
steps = sorted(set([0.0, T] + ([tl["open_end"] - 1.0, tl["open_end"], tl["fade_start"], tl["fade_end"]] if tl else [])))
for t in steps:
    t = max(0.0, min(T, t))
    ld.energy = float(P["power"]) * E(t)
    ld.keyframe_insert("energy", frame=1 + int(round(t * fps)))
print("STAGEATLAS_OK follow spot for %s: it stays on the dancer (%d keys)" % (uid, len(P["f"])))
"""

SOLIDPIECE = r'''
piece = P["piece"]
nm = "Set_%s_%s" % (piece["role"], piece["id"])
mat = tex_material("set_" + piece["id"], piece.get("texture") or "", hex_rgb(piece["color"]))
mesh_object(nm, piece["mesh"], None, (piece["x"], piece["y"], piece["z"]), smooth=piece["role"] in ("sculpture", "column") or bool(piece.get("solid")),
            tex_mat=mat if piece.get("solid") else None)
print("STAGEATLAS_OK solid piece %s built: %d faces" % (nm, len(piece["mesh"]["faces"])))
'''

MOTION = r'''
uid = P["uid"]
root = bpy.data.objects["Costume_" + uid]
rig = P.get("rig") or {}
limbs = {n: bpy.data.objects["Costume_%s_%s" % (uid, n)] for n in ("legL", "legR", "armL", "armR") if n not in rig}
rig_obs = {n: bpy.data.objects.get("Costume_%s_%s" % (uid, n)) for n in rig}
for k, f in enumerate(P["f"]):
    root.location = (P["x"][k], P["y"][k], P["z"][k])
    root.rotation_euler[2] = P["yaw"][k]
    root.keyframe_insert("location", frame=f)
    root.keyframe_insert("rotation_euler", index=2, frame=f)
    for n, ob in limbs.items():
        ob.rotation_euler[0] = P[n][k]
        ob.keyframe_insert("rotation_euler", index=0, frame=f)
    for n, ob in rig_obs.items():
        if ob is None:
            continue
        ob.rotation_euler[0] = rig[n]["x"][k]
        ob.rotation_euler[1] = rig[n]["y"][k]
        ob.keyframe_insert("rotation_euler", index=0, frame=f)
        ob.keyframe_insert("rotation_euler", index=1, frame=f)
print("STAGEATLAS_OK motion %s: %d keys" % (uid, len(P["f"])))
'''

CAMERA = r'''
cam = bpy.data.objects["Stage_cam"]
tgt = bpy.data.objects["Stage_cam_target"]
for k, f in enumerate(P["f"]):
    cam.location = P["pos"][k]
    tgt.location = P["target"][k]
    cam.data.lens = P["lens"][k]
    cam.keyframe_insert("location", frame=f)
    tgt.keyframe_insert("location", frame=f)
    cam.data.keyframe_insert("lens", frame=f)
who = P.get("who")
if who and any(w >= 0 for w in who):
    # first person: the camera sits in the eyes of the dancer (they follow the head, also when the dancer kneels or lies down)
    cons = {}
    for ui, uid_ in enumerate(P["uids"]):
        eye = bpy.data.objects.get("Costume_%s_eye" % uid_)
        if eye is None:
            continue
        con = cam.constraints.get("POV_%s" % uid_)
        if con is None:
            con = cam.constraints.new("COPY_LOCATION")
            con.name = "POV_%s" % uid_
            con.target = eye
            try:
                cam.constraints.move(len(cam.constraints) - 1, 0)
            except Exception:
                pass
        cons[ui] = con
    for k, f in enumerate(P["f"]):
        for ui, con in cons.items():
            con.influence = 1.0 if who[k] == ui else 0.0
            con.keyframe_insert("influence", frame=f)
    try:
        cam.data.clip_start = 0.03
    except Exception:
        pass
if LOOK == "cinematic":
    try:
        cam_d.dof.use_dof = True
        cam_d.dof.focus_object = cam_t
        cam_d.dof.aperture_fstop = 3.2
    except Exception as exc:
        print("STAGEATLAS_WARN depth of field skipped:", exc)
print("STAGEATLAS_OK camera keys: %d" % len(P["f"]))
'''


FINISH = r'''
scn = bpy.context.scene
scn.render.fps = int(P["fps"])
scn.frame_start = 1
scn.frame_end = int(P["frames"])
scn.frame_set(1)
try:
    # show the view through Stage_cam, so the camera movement is what you see in the 3D view
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
except Exception as exc:
    print("STAGEATLAS_WARN could not switch the 3D view to the camera (press Numpad 0 in Blender):", exc)
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
    try:
        scn.render.engine = eng
        break
    except Exception:
        continue
try:
    scn.render.resolution_x, scn.render.resolution_y, scn.render.resolution_percentage = 1920, 1080, 100
except Exception:
    pass
if LOOK == "cinematic":
    for vt in ("AgX", "Filmic", "Standard"):
        try:
            scn.view_settings.view_transform = vt
            break
        except Exception:
            continue
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            scn.view_settings.look = look
            break
        except Exception:
            continue
    ev = getattr(scn, "eevee", None)
    for attr, val in (("use_raytracing", False), ("use_shadows", True), ("taa_render_samples", 96), ("taa_samples", 16)):
        try:
            setattr(ev, attr, val)
        except Exception as exc:
            print("STAGEATLAS_WARN render setting %s skipped: %s" % (attr, exc))
    try:
        scn.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = max(scn.world.node_tree.nodes.get("Background").inputs["Strength"].default_value, 0.02)
    except Exception:
        pass
    print("STAGEATLAS_OK cinematic look: AgX colours, lamps, beams in haze, depth of field (ray-traced reflections are switched on only for the final render, to keep the 3D view fast)")
sf = P.get("sound_file")
if sf:
    try:
        if scn.sequence_editor is None:
            scn.sequence_editor_create()
        se = scn.sequence_editor
        coll = se.strips if hasattr(se, "strips") else se.sequences
        for old in list(coll):
            if old.name == "StageAtlas_sound":
                coll.remove(old)
        TLs = P.get("timeline")
        fps_s = int(P["fps"])
        start_f = 1 + (int(round(TLs["music_start"] * fps_s)) if TLs else 0)
        strip = coll.new_sound("StageAtlas_sound", sf, 1, start_f)
        try:
            strip.frame_final_end = min(int(strip.frame_final_end), int(P["frames"]))      # never longer than the piece
        except Exception:
            pass
        FO = P.get("fade_out")
        if FO and not TLs:
            try:
                strip.volume = 1.0
                strip.keyframe_insert("volume", frame=1 + int(round(FO["start"] * fps_s)))
                strip.volume = 0.0
                strip.keyframe_insert("volume", frame=1 + int(round(FO["end"] * fps_s)))
                print("STAGEATLAS_OK music fades out over the last %.1f s" % (FO["end"] - FO["start"]))
            except Exception as e_v:
                print("STAGEATLAS_WARN music fade not set:", e_v)
        if TLs:
            try:
                strip.volume = 1.0
                strip.keyframe_insert("volume", frame=1 + int(round(TLs["fade_start"] * fps_s)))
                strip.volume = 0.0
                strip.keyframe_insert("volume", frame=1 + int(round(TLs["fade_end"] * fps_s)))
                print("STAGEATLAS_OK music fades out between %.1f s and %.1f s" % (TLs["fade_start"], TLs["fade_end"]))
            except Exception as e_v:
                print("STAGEATLAS_WARN music fade not set:", e_v)
        try:
            scn.sync_mode = "AUDIO_SYNC"
        except Exception:
            pass
        scn.use_audio = False   # in Blender this flag means "mute", so False = sound on
        print("STAGEATLAS_OK sound added:", sf)
    except Exception as exc:
        print("STAGEATLAS_WARN sound could not be added:", exc)
print("STAGEATLAS_OK done: engine", scn.render.engine, "frames", P["frames"])
'''


DRESSING = r'''
DRESS = (P.get("world") or {}).get("dressing", "theatre")

def new_obj(name, verts, faces, mat, loc=(0, 0, 0), smooth=True, shadow=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    if smooth:
        try:
            for p in me.polygons:
                p.use_smooth = True
        except Exception:
            pass
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    link(ob)
    ob.location = loc
    if not shadow:
        try:
            ob.visible_shadow = False
        except Exception:
            pass
    return ob

def drape(name, x0, x1, z_bottom, z_top, y, folds, amp, mat, loc=(0, 0, 0), hem=None, nx=64, nz=6, shadow=False):
    """A vertical cloth in the x-z plane with soft vertical folds. hem(x) lowers the bottom edge (swags)."""
    verts, faces = [], []
    for j in range(nz + 1):
        t = j / float(nz)
        for i in range(nx + 1):
            u = i / float(nx)
            x = x0 + (x1 - x0) * u
            zb = z_bottom + (hem(x) if hem else 0.0)
            z = z_top + (zb - z_top) * t
            fold = amp * math.sin(folds * 2.0 * math.pi * u) * (0.55 + 0.45 * t)
            verts.append((x, y + fold, z))
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    return new_obj(name, verts, faces, mat, loc, True, shadow)

def disc(name, loc, r, depth, mat):
    n = 28
    verts = [(r * math.cos(2 * math.pi * k / n), s * depth / 2.0, r * math.sin(2 * math.pi * k / n)) for s in (-1, 1) for k in range(n)]
    faces = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    faces.append(tuple(range(n - 1, -1, -1)))
    faces.append(tuple(range(n, 2 * n)))
    return new_obj(name, verts, faces, mat, loc, True, True)

def metal(name, rgb, rough):
    m = material(name, rgb, rough)
    try:
        m.node_tree.nodes.get("Principled BSDF").inputs["Metallic"].default_value = 1.0
    except Exception:
        pass
    return m

def glow(name, rgb, strength):
    m = material(name, rgb, 0.5)
    try:
        b = m.node_tree.nodes.get("Principled BSDF")
        b.inputs["Emission Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        b.inputs["Emission Strength"].default_value = strength
    except Exception:
        pass
    return m

if DRESS != "none":
    try:
        fps = int(P["fps"])
        gold = metal("gold", (0.78, 0.55, 0.17), 0.33)
        gold_dk = metal("gold_dark", (0.42, 0.29, 0.09), 0.45)
        velvet = material("velvet", (0.30, 0.012, 0.022), 0.9)
        try:
            velvet.node_tree.nodes.get("Principled BSDF").inputs["Sheen Weight"].default_value = 1.0
        except Exception:
            pass
        velour = material("velour", (0.006, 0.006, 0.008), 0.97)
        cyc = material("cyc", (0.012, 0.015, 0.03), 0.95)
        ow = W - 1.0                      # width of the opening
        oh = min(H - 1.3, 5.8)            # height of the opening
        py = -0.25                        # the proscenium arch stands at the front of the stage

        # proscenium arch: pillars, lintel, mouldings, a central medallion
        for sd, nm in ((-1, "L"), (1, "R")):
            box("Pros_pillar_" + nm, (sd * (ow / 2 + 0.6), py, H / 2), (1.2, 0.8, H), gold_dk)
            box("Pros_pillar_trim_" + nm, (sd * (ow / 2 + 0.04), py - 0.38, oh / 2), (0.1, 0.1, oh), gold)
            box("Pros_base_" + nm, (sd * (ow / 2 + 0.6), py, 0.22), (1.55, 1.0, 0.45), gold)
            box("Pros_capital_" + nm, (sd * (ow / 2 + 0.6), py, oh - 0.2), (1.55, 1.0, 0.4), gold)
        box("Pros_lintel", (0, py, oh + (H - oh) / 2), (ow + 2.4, 0.8, H - oh), gold_dk)
        box("Pros_trim_top", (0, py - 0.38, oh + 0.05), (ow + 0.1, 0.1, 0.1), gold)
        box("Pros_cornice", (0, py - 0.05, H - 0.1), (ow + 2.9, 1.0, 0.22), gold)
        box("Pros_frieze", (0, py - 0.42, oh + (H - oh) / 2 + 0.05), (ow + 1.6, 0.06, 0.12), gold)
        disc("Pros_medallion", (0, py - 0.42, oh + (H - oh) / 2 - 0.05), 0.42, 0.12, gold)
        disc("Pros_medallion_core", (0, py - 0.5, oh + (H - oh) / 2 - 0.05), 0.26, 0.1, velvet)

        # swag valance and the two curtain halves (house tabs), red velvet
        sw = ow / 3.0
        drape("Valance", -ow / 2 - 0.1, ow / 2 + 0.1, oh - 0.95, oh, py + 0.32, 6, 0.05, velvet,
              hem=lambda x: -(0.05 + 0.34 * abs(math.sin(math.pi * (x + ow / 2.0) / sw))))
        cw = ow / 2.0 + 0.2
        tabs = []
        for sd, nm in ((-1, "L"), (1, "R")):
            if sd < 0:
                ob = drape("Curtain_" + nm, 0.0, cw, 0.0, oh - 0.2, py + 0.12, 15, 0.09, velvet, loc=(-ow / 2 - 0.05, 0, 0), nz=8)
            else:
                ob = drape("Curtain_" + nm, -cw, 0.0, 0.0, oh - 0.2, py + 0.12, 15, 0.09, velvet, loc=(ow / 2 + 0.05, 0, 0), nz=8)
            tabs.append(ob)
        TL = P.get("timeline")
        fr = lambda sec: 1 + int(round(sec * fps))
        for ob in tabs:
            if DRESS == "theatre":
                if TL:
                    # shut -> opens (dancers and music start with it) -> stays open -> closes after the music has faded
                    for sec, sx in ((0.0, 1.0), (TL["open_start"], 1.0), (TL["open_end"], 0.17), (TL["close_start"], 0.17), (TL["close_end"], 1.0)):
                        ob.scale = (sx, 1.0, 1.0)
                        ob.keyframe_insert("scale", frame=fr(sec))
                else:
                    ob.scale = (1.0, 1.0, 1.0)
                    ob.keyframe_insert("scale", frame=1)
                    ob.keyframe_insert("scale", frame=fps)
                    ob.scale = (0.17, 1.0, 1.0)
                    ob.keyframe_insert("scale", frame=4 * fps)
            else:
                ob.scale = (0.17, 1.0, 1.0)

        # black masking: legs at the sides, borders across the top, and the back cloth
        for k, yy in enumerate((1.8, 4.0, 6.2)):
            for sd, nm in ((-1, "L"), (1, "R")):
                box("Leg_%d_%s" % (k, nm), (sd * (W / 2 - 0.4), yy, H * 0.49), (0.8, 0.06, H * 0.98), velour)
            box("Border_%d" % k, (0, yy - 0.2, H - 1.3), (W, 0.06, 1.0), velour)
        drape("Back_cloth", -W / 2, W / 2, 0.0, H, D - 0.05, 22, 0.1, cyc, nz=4)

        # apron, orchestra pit with a brass rail, footlights, boards
        box("Apron", (0, -1.1, -0.05), (W + 1.2, 2.2, 0.1), material("apron", (0.12, 0.07, 0.04), 0.28))
        box("Pit_floor", (0, -4.2, -1.9), (W + 3.0, 4.2, 0.1), velour)
        box("Pit_front", (0, -2.18, -0.95), (W + 1.2, 0.12, 1.9), velour)
        box("Pit_rail", (0, -2.1, 0.5), (W + 1.0, 0.07, 0.07), gold)
        fl = glow("footlight", (1.0, 0.62, 0.28), 9.0)
        for k in range(15):
            box("Footlight_%d" % k, (-W / 2 + 0.5 + k * (W - 1.0) / 14.0, -2.0, 0.06), (0.22, 0.1, 0.12), fl)
        line = material("board_line", (0.012, 0.012, 0.014), 0.5)
        for k in range(1, 60):
            box("Board_%d" % k, (-W / 2 + k * W / 60.0, D / 2, 0.003), (0.012, D, 0.004), line)
        print("STAGEATLAS_OK theatre dressing: proscenium, curtain (%s), legs, borders, back cloth, apron and pit" % ("opens at the start" if DRESS == "theatre" else "already open"))
    except Exception as exc:
        print("STAGEATLAS_WARN stage dressing incomplete:", exc)

'''

SETUP = SETUP.replace('n_mesh = 0\nfor piece in P["set"]:', DRESSING + 'n_mesh = 0\nfor piece in P["set"]:', 1)
assert "DRESS = " in SETUP


def _wrap(payload, body):
    b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    head = COMMON.replace("__PAYLOAD__", b64).replace("__COLLECTION__", COLLECTION)
    inner = textwrap.indent(body.strip("\n"), "    ")
    return (head + "\ntry:\n" + inner + "\nexcept Exception:\n    import traceback\n"
            "    print('STAGEATLAS_ERROR')\n    print(traceback.format_exc())\n    raise\n")


def _frame_of(i, hz, fps):
    return 1 + int(round(i / float(hz) * fps))


def motion_chunks(spec, per_chunk=60):
    """Character walking keys and camera keys, from the motion baked in choreo.py."""
    mo = spec.get("motion")
    if not mo:
        return []
    fps, hz, n = spec["animation"]["fps"], mo["hz"], mo["n"]
    frames = [_frame_of(i, hz, fps) for i in range(n)]
    out = []
    cos_by_uid = {c["uid"]: c for c in spec.get("costumes", [])}
    for c in mo["chars"]:
        for a in range(0, n, per_chunk):
            sl = slice(a, a + per_chunk)
            pay = {"uid": c["uid"], "f": frames[sl]}
            for k in ("x", "y", "z", "yaw", "legL", "legR", "armL", "armR"):
                pay[k] = c[k][sl]
            if c.get("rig"):
                pay["rig"] = {n: {"x": a["x"][sl], "y": a["y"][sl]} for n, a in c["rig"].items()}
            out.append(_wrap(pay, MOTION))
        if c.get("rig") and cos_by_uid.get(c["uid"], {}).get("human_model"):
            import human_rig
            tg = human_rig.targets(c["rig"], n)
            if c.get("d3"):                                  # MotionBERT 3D pose: the bone directions come from the 3D joints
                for bi, b in enumerate(human_rig.BONES):
                    if all(fr is not None and fr[bi] is not None for fr in c["d3"]):
                        tg[b] = [fr[bi] for fr in c["d3"]]
            for a in range(0, n, 30):
                sl = slice(a, a + 30)
                out.append(_wrap({"uid": c["uid"], "f": frames[sl], "dirs": {k: v[sl] for k, v in tg.items()}}, MODEL_SOLVE + MODELMOTION))
    if spec.get("camera_mode", "wide") != "wide":
        cam = mo["camera"]
        for a in range(0, n, per_chunk):
            sl = slice(a, a + per_chunk)
            shots = mo.get("shots") or []
            who_all = []
            for i in range(n):
                kind_, who_ = (shots[0]["kind"], shots[0]["who"]) if shots else ("wide", -1)
                for sh in shots:
                    if sh["time"] <= i / float(hz) + 1e-6:
                        kind_, who_ = sh["kind"], sh["who"]
                who_all.append(who_ if kind_ == "pov" else -1)
            out.append(_wrap({"f": frames[sl], "pos": cam["pos"][sl], "target": cam["target"][sl], "lens": cam["lens"][sl],
                              "who": who_all[sl], "uids": [c["uid"] for c in mo["chars"]]}, CAMERA))
    return out


def _clean_mesh(m):
    """Drop faces that Blender dislikes (fewer than 3 different corners, repeated corners, NaN, duplicates) and unused vertices."""
    import math as _m
    if not m or not m.get("faces"):
        return m
    verts = m["verts"]
    ok_v = [all(_m.isfinite(c) for c in v) for v in verts]
    seen, keep = set(), []
    for k, f in enumerate(m["faces"]):
        if len(set(f)) != len(f) or len(f) < 3 or not all(ok_v[i] for i in f):
            continue
        key = tuple(sorted(f))
        if key in seen:
            continue
        seen.add(key)
        keep.append(k)
    used = sorted({i for k in keep for i in m["faces"][k]})
    remap = {old: new for new, old in enumerate(used)}
    out = dict(m)
    out["verts"] = [verts[i] for i in used]
    out["faces"] = [[remap[i] for i in m["faces"][k]] for k in keep]
    out["fmat"] = [m["fmat"][k] for k in keep] if m.get("fmat") else [0] * len(keep)
    if m.get("uv"):
        out["uv"] = [m["uv"][k] for k in keep]
    return out


def _label(code, label):
    return "# StageAtlas part: %s\n%s" % (label, code)


def blender_chunks(spec, step=4, keys_per_chunk=18):
    """A list of small scripts, run one after the other (one big script can time out the MCP link)."""
    payload = build_payload(spec, step)
    base = {k: v for k, v in payload.items() if k != "keys"}
    for f in base["set"]:
        if f.get("mesh"):
            f["mesh"] = _clean_mesh(f["mesh"])
    solids = [f for f in base["set"] if f.get("mesh")]        # every piece that has geometry goes in its own small script (one big script makes the link drop)
    base["set"] = [({k: v for k, v in f.items() if k != "mesh"} | {"solid_pending": True}) if f.get("mesh") else f for f in base["set"]]
    chunks = [_label(_wrap(base, SETUP), "SETUP stage, dressing, lights and camera")]
    for f in solids:
        chunks.append(_label(_wrap({"piece": f}, SOLIDPIECE), "set piece %s (%s, %d faces)" % (f["id"], f["role"], len(f["mesh"]["faces"]))))
    for c in spec.get("costumes", []):
        fig = c.get("figure")
        if fig:
            parts = [dict(p, mesh=_clean_mesh(p["mesh"])) for p in fig["parts"]]
            chunks.append(_label(_wrap({"uid": c["uid"], "x": c["x"], "y": c["y"], "parts": parts, "texture": fig.get("texture")}, CHAR),
                                 "costume %s (%d faces)" % (c["uid"], sum(len(p["mesh"]["faces"]) for p in parts))))
            if fig.get("rig") and c.get("human_model"):
                chunks.append(_label(_wrap({"uid": c["uid"], "fbx": c["human_model"], "target_h": 1.75, "tint": c.get("color"),
                                            "costume": dict({k: v for k, v in (c.get("model") or {}).items() if k in ("skin", "hair", "torso", "sleeve", "lower", "leg", "shoe")}, tex=c.get("texture"), aspect=c.get("aspect", 0.45), height=1.75),
                                            "hide": ["Costume_%s_%s" % (c["uid"], p["name"]) for p in fig["parts"]]}, MODEL_SOLVE + MODEL),
                                     "human model for costume %s" % c["uid"]))
    keys = payload["keys"]
    for i in range(0, len(keys), keys_per_chunk):
        chunks.append(_label(_wrap({"keys": keys[i:i + keys_per_chunk]}, ANIM), "light animation %d" % (i // keys_per_chunk + 1)))
    chunks += [_label(c, "movement and camera") for c in motion_chunks(spec)]
    mo_ = spec.get("motion")
    if spec.get("followspot", True) and mo_ and mo_.get("chars"):
        fps_, hz_, n_ = spec["animation"]["fps"], mo_["hz"], mo_["n"]
        fr_ = [_frame_of(i, hz_, fps_) for i in range(n_)]
        for k_, c in enumerate(mo_["chars"]):
            chunks.append(_label(_wrap({"uid": c["uid"], "index": k_, "count": len(mo_["chars"]), "f": fr_, "x": c["x"], "y": c["y"], "z": c["z"],
                                        "power": 1400.0, "beam_deg": 16.0, "color": [1.0, 0.93, 0.82], "fps": fps_,
                                        "seconds": float(spec["animation"]["seconds"]), "timeline": spec.get("timeline")}, FOLLOWSPOT),
                                 "follow spot on costume %s" % c["uid"]))
    if spec.get("cloth", False):
        for c in spec.get("costumes", []):
            mdl = c.get("model") or {}
            if c.get("figure") and (c.get("figure") or {}).get("rig") and c.get("human_model") and not mdl.get("legs", True) and mdl.get("rings"):
                chunks.append(_label(_wrap({"uid": c["uid"], "rings": mdl["rings"], "color": mdl.get("lower") or mdl.get("torso"), "tex": c.get("texture"),
                                            "aspect": c.get("aspect", 0.45), "height": 1.75, "frames": payload["frames"]}, CLOTH),
                                     "cloth garment for costume %s" % c["uid"]))
    sc = spec.get("scenes") or []
    if len(sc) > 1:
        fps, total = payload["fps"], payload["frames"]
        groups = []
        for k, s_ in enumerate(sc):
            f0 = int(round(s_["start"] * fps)) + 1
            f1 = int(round(sc[k + 1]["start"] * fps)) + 1 if k + 1 < len(sc) else total + 1
            groups.append({"f0": f0, "f1": f1, "objs": ["Set_%s_%s" % (f["role"], f["id"]) for f in spec["set"] if f.get("scene", 0) == k]})
        chunks.append(_label(_wrap({"frames": total, "scenes": groups}, SCENES), "set changes during the piece"))
    chunks.append(_label(_wrap({"fps": payload["fps"], "frames": payload["frames"], "sound_file": payload.get("sound_file"), "world": {"look": payload["world"].get("look", "cinematic")}}, FINISH), "finish"))
    return chunks


def blender_code(spec, step=4):
    """All chunks joined, for the "Download script" button (paste into Blender's Scripting tab)."""
    return "\n\n".join(blender_chunks(spec, step))


def render_code(path, frame=None):
    frame_line = "bpy.context.scene.frame_set(%d)" % frame if frame else ""
    return ("import bpy\n%s\nbpy.context.scene.render.filepath = r'%s'\n"
            "bpy.context.scene.render.image_settings.file_format = 'PNG'\n"
            "ev = getattr(bpy.context.scene, 'eevee', None)\n"
            "try:\n    ev.use_raytracing = True\n    ev.use_volumetric_shadows = True\nexcept Exception:\n    pass\n"
            "bpy.ops.render.render(write_still=True)\n"
            "try:\n    ev.use_raytracing = False\n    ev.use_volumetric_shadows = False\nexcept Exception:\n    pass\n"
            "print('rendered')\n") % (frame_line, path)


VERIFY_CODE = (
    "import bpy\n"
    "c = bpy.data.collections.get('StageAtlas')\n"
    "if c is None:\n"
    "    print('VERIFY: no collection named StageAtlas in the open Blender file')\n"
    "else:\n"
    "    n = len([o for o in c.objects if o.type == 'LIGHT'])\n"
    "    print('VERIFY: StageAtlas has %d objects, %d lights, frames %d-%d, file: %s' % "
    "(len(c.objects), n, bpy.context.scene.frame_start, bpy.context.scene.frame_end, bpy.data.filepath or 'unsaved'))\n"
)

PING_CODE = (
    "import bpy\n"
    "col = bpy.data.collections.get('StageAtlas_ping')\n"
    "if col is None:\n"
    "    col = bpy.data.collections.new('StageAtlas_ping')\n"
    "    bpy.context.scene.collection.children.link(col)\n"
    "bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5))\n"
    "ob = bpy.context.active_object\n"
    "for c in list(ob.users_collection):\n"
    "    c.objects.unlink(ob)\n"
    "col.objects.link(ob)\n"
    "print('PING: cube added to collection StageAtlas_ping')\n"
)
