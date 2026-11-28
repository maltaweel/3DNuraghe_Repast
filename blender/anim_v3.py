"""combined_v3, Blender side: renders the 3D frames of one segment (Z, S or M) recorded by v3_pipeline.py export.

Derived from build_scene.py (the still): its helpers (materials, rough stones, people, oxen, terrain material,
vegetation import, scatter with the instance cap, sky and sun) are copied unchanged below; the scene assembly is
new and per frame. Run through blender/render_v3.py (chunks, timeouts, resume), e.g.

  blender -b -t 12 -P blender/anim_v3.py -- --seg S --start 0 --end 40 --step 2 --samples 16

Per frame: placed blocks are shown by their placement time in the event log (per-course objects, the course being
laid is rebuilt from its placed blocks); moving blocks, sledges, ropes, levers, mauls, stair steps, people and
neighbouring nuraghi come from v2's own frame() / vignette() at that frame; the camera is v2's camera.
The site shots show only the model's methods (as v2); oxen and the earth ramp appear only in their methods
vignettes, which carry v2's HYPOTHESIS tags.
"""
from __future__ import annotations
import json, math, os, sys, time
import numpy as np
import bpy
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
DATA = os.path.join(HERE, "data", "v3")


def parse_args():
    import argparse
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, choices=["Z", "S", "M"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10 ** 6)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--frames", default="", help="explicit comma list of frame indices (overrides start/end/step)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "out", "v3_frames"))
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--budget", type=float, default=1e9, help="stop starting new frames after this many seconds")
    ap.add_argument("--sun-az", type=float, default=222.0)
    ap.add_argument("--sun-el", type=float, default=9.0)
    ap.add_argument("--grass-density", type=float, default=30.0)
    ap.add_argument("--no-grass", action="store_true")
    ap.add_argument("--no-shrubs", action="store_true")
    ap.add_argument("--save", default="")
    ap.add_argument("--transp", type=int, default=4, help="transparent bounces (grass/leaf alpha cards)")
    ap.add_argument("--fast-denoise", action="store_true")
    return ap.parse_args(argv)


A = parse_args()
A.out = ""; A.lens = 35.0; A.fstop = 0.0
RNG = np.random.default_rng(7)
SEG = A.seg
INFO = json.load(open(os.path.join(DATA, "static.json")))
ST = np.load(os.path.join(DATA, "static.npz"))
if SEG == "M":
    _ax = np.concatenate([np.arange(-240, -40, 4.0), np.arange(-40, 40, 0.5), np.arange(40, 240.01, 4.0)])
    D = dict(ter_ax=_ax, ter_ay=_ax, ter_Z=np.zeros((len(_ax), len(_ax))))
else:
    D = dict(ter_ax=ST["ter_ax"], ter_ay=ST["ter_ay"], ter_Z=ST["ter_Z"])
CAMS = np.load(os.path.join(DATA, SEG, "cams.npy"))
NF = len(CAMS)
if A.frames:
    FRAMES = [int(x) for x in A.frames.split(",") if x != "" and int(x) < NF]
else:
    FRAMES = list(range(A.start, min(A.end, NF), A.step))
CAM = CAMS[FRAMES[0], 3:6] if FRAMES else np.zeros(3)
TGT = CAMS[FRAMES[0], 0:3] if FRAMES else np.zeros(3)
STONE = "limestone"          # Nurnet's data: limestone/marble for this site; methods vignettes drawn in the same stone
OX_PHASE = 0.0
T0 = time.time()


def lin(c):
    """sRGB display colour -> linear (Blender attributes/sockets are linear)."""
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# --------------------------------------------------------------------------------------------------------------
# scene reset
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
for c in list(bpy.data.collections):
    bpy.data.collections.remove(c)
SC = bpy.context.scene


def collection(name, hide=False):
    c = bpy.data.collections.new(name)
    SC.collection.children.link(c)
    if hide:
        SC.view_layers[0].layer_collection.children[name].exclude = True
    return c


# --------------------------------------------------------------------------------------------------------------
# terrain heights (same grid as render_v2.Terrain, resampled; z = 0 at the site platform)
TAX = D["ter_ax"]; TZ = D["ter_Z"]   # TZ[iy, ix]


def ground(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ix = np.clip(np.searchsorted(TAX, x) - 1, 0, len(TAX) - 2)
    iy = np.clip(np.searchsorted(TAX, y) - 1, 0, len(TAX) - 2)
    fx = np.clip((x - TAX[ix]) / (TAX[ix + 1] - TAX[ix]), 0, 1)
    fy = np.clip((y - TAX[iy]) / (TAX[iy + 1] - TAX[iy]), 0, 1)
    z00 = TZ[iy, ix]; z01 = TZ[iy, ix + 1]; z10 = TZ[iy + 1, ix]; z11 = TZ[iy + 1, ix + 1]
    return (z00 * (1 - fx) + z01 * fx) * (1 - fy) + (z10 * (1 - fx) + z11 * fx) * fy


def smooth_field(x, y, seed, scales=(18, 41, 95, 210), w=(0.35, 0.3, 0.2, 0.15)):
    """Cheap smooth noise in [0, 1] from random-direction sinusoids (FOR SHOW patterns)."""
    r = np.random.default_rng(seed)
    f = np.zeros(np.shape(x))
    for s, ww in zip(scales, w):
        for _ in range(3):
            a = r.uniform(0, 2 * np.pi); ph = r.uniform(0, 2 * np.pi)
            f += ww * np.sin((np.cos(a) * x + np.sin(a) * y) * 2 * np.pi / s + ph)
    f = f / (sum(w) * 1.7)
    return np.clip(0.5 + 0.5 * f, 0, 1)


# --------------------------------------------------------------------------------------------------------------
# mesh helpers
def make_mesh(name, V, F, coll, mats=(), mat_idx=None, smooth=True, attrs=None):
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    nl = F.shape[1]
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, nl, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    for m in mats:
        me.materials.append(m)
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", np.asarray(mat_idx, np.int32))
    me.polygons.foreach_set("use_smooth", np.full(len(F), bool(smooth)))
    for nm, (dom, typ, val) in (attrs or {}).items():
        at = me.attributes.new(nm, typ, dom)
        key = "color" if typ == "FLOAT_COLOR" else ("vector" if typ == "FLOAT_VECTOR" else "value")
        at.data.foreach_set(key, np.asarray(val, np.float32).ravel())
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


class MB:
    """Triangle-mesh builder with per-face material index and per-vertex attributes."""

    def __init__(self):
        self.V, self.F, self.M, self.att = [], [], [], {}
        self.n = 0

    def add(self, V, F, mat=0, **att):
        V = np.asarray(V, float); F = np.asarray(F, int)
        self.V.append(V); self.F.append(F + self.n); self.M.append(np.full(len(F), mat))
        for k, v in att.items():
            self.att.setdefault(k, []).append(np.broadcast_to(np.asarray(v, float), (len(V),) + np.shape(v)[-1:] if np.ndim(v) else (len(V),)).copy())
        self.n += len(V)

    def build(self, name, coll, mats, smooth=True, attr_types=None):
        V = np.concatenate(self.V); F = np.concatenate(self.F); M = np.concatenate(self.M)
        attrs = {}
        for k, lst in self.att.items():
            a = np.concatenate(lst)
            if a.ndim == 2 and a.shape[1] == 3:
                a = np.c_[a, np.ones(len(a))]
                attrs[k] = ("POINT", "FLOAT_COLOR", a)
            else:
                attrs[k] = ("POINT", "FLOAT", a)
        return make_mesh(name, V, F, coll, mats, M, smooth, attrs)


def frame_from(d):
    d = d / (np.linalg.norm(d) + 1e-12)
    up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.95 else np.array([1.0, 0, 0])
    u = np.cross(up, d); u /= np.linalg.norm(u)
    w = np.cross(d, u)
    return u, w


def loft(rings, nseg=12, caps=True):
    """rings: list of (centre(3), u(3), w(3), rx, ry). Returns V, F (tris)."""
    th = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    V = []
    for C, u, w, rx, ry in rings:
        V.append(np.asarray(C)[None] + rx * np.cos(th)[:, None] * np.asarray(u)[None] + ry * np.sin(th)[:, None] * np.asarray(w)[None])
    V = np.concatenate(V)
    F = []
    nr = len(rings)
    i = np.arange(nseg); j = (i + 1) % nseg
    for k in range(nr - 1):
        a = k * nseg + i; b = k * nseg + j; c = (k + 1) * nseg + j; d = (k + 1) * nseg + i
        F.append(np.stack([a, b, c], 1)); F.append(np.stack([a, c, d], 1))
    if caps:
        c0 = len(V); c1 = c0 + 1
        V = np.vstack([V, np.mean(V[:nseg], 0), np.mean(V[-nseg:], 0)])
        F.append(np.stack([np.full(nseg, c0), j, i], 1))
        F.append(np.stack([np.full(nseg, c1), (nr - 1) * nseg + i, (nr - 1) * nseg + j], 1))
    return V, np.concatenate(F)


def limb(pts, radii, nseg=10):
    """Smooth tube through points with radii, rounded ends."""
    pts = [np.asarray(p, float) for p in pts]
    rings = []
    for k, (p, r) in enumerate(zip(pts, radii)):
        d = (pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)])
        u, w = frame_from(d)
        if k == 0:
            dd = d / np.linalg.norm(d)
            rings.append((p - dd * r * 0.55, u, w, r * 0.55, r * 0.55))
        rings.append((p, u, w, r, r))
        if k == len(pts) - 1:
            dd = d / np.linalg.norm(d)
            rings.append((p + dd * r * 0.55, u, w, r * 0.55, r * 0.55))
    return loft(rings, nseg)


_SPH = {}


def ellipsoid(C, R, radii, nu=14, nv=9):
    key = (nu, nv)
    if key not in _SPH:
        th = np.linspace(0, 2 * np.pi, nu, endpoint=False)
        ph = np.linspace(-np.pi / 2, np.pi / 2, nv)[1:-1]
        V = [[0, 0, -1.0]]
        for p in ph:
            V += [[math.cos(p) * math.cos(t), math.cos(p) * math.sin(t), math.sin(p)] for t in th]
        V.append([0, 0, 1.0])
        V = np.array(V)
        F = []
        n = len(ph)
        i = np.arange(nu); j = (i + 1) % nu
        F.append(np.stack([np.zeros(nu, int), 1 + j, 1 + i], 1))
        for k in range(n - 1):
            a = 1 + k * nu + i; b = 1 + k * nu + j; c = 1 + (k + 1) * nu + j; d = 1 + (k + 1) * nu + i
            F.append(np.stack([a, b, c], 1)); F.append(np.stack([a, c, d], 1))
        top = len(V) - 1
        F.append(np.stack([np.full(nu, top), 1 + (n - 1) * nu + i, 1 + (n - 1) * nu + j], 1))
        _SPH[key] = (V, np.concatenate(F))
    V, F = _SPH[key]
    return (V * np.asarray(radii)[None]) @ np.asarray(R).T + np.asarray(C)[None], F


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# --------------------------------------------------------------------------------------------------------------
# materials
def img(path, colour=True):
    im = bpy.data.images.load(path, check_existing=True)
    if not colour:
        im.colorspace_settings.name = "Non-Color"
    return im


def tex_paths(name):
    d = os.path.join(ASSETS, name)
    f = {k: None for k in ("diff", "rough", "disp", "nor_gl")}
    for fn in os.listdir(d):
        for k in f:
            if f"_{k}_" in fn:
                f[k] = os.path.join(d, fn)
    return f


def new_mat(name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return m, nt, out


def haze(nt, shader_out, out_node, dist=4500.0, col=(0.66, 0.70, 0.76), strength=0.55):
    """Fake aerial perspective: blend to an emissive haze colour with camera distance (FOR SHOW)."""
    cd = nt.nodes.new("ShaderNodeCameraData")
    mth = nt.nodes.new("ShaderNodeMath"); mth.operation = "DIVIDE"; mth.inputs[1].default_value = -dist
    nt.links.new(cd.outputs["View Distance"], mth.inputs[0])
    ex = nt.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"
    nt.links.new(mth.outputs[0], ex.inputs[0])
    inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
    nt.links.new(ex.outputs[0], inv.inputs[1])
    mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 0.85
    nt.links.new(inv.outputs[0], mul.inputs[0])
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (*lin(col), 1); em.inputs["Strength"].default_value = strength
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul.outputs[0], mix.inputs[0]); nt.links.new(shader_out, mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out_node.inputs["Surface"])


def box_tex(nt, path, vec, colour=True, blend=0.25):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img(path, colour)
    t.projection = "BOX"; t.projection_blend = blend
    nt.links.new(vec, t.inputs["Vector"])
    return t


def flat_tex(nt, path, vec, colour=True):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img(path, colour)
    nt.links.new(vec, t.inputs["Vector"])
    return t


def mapping(nt, scale, coord="Object", rot=0.0):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    mp.inputs["Rotation"].default_value = (0, 0, rot)
    nt.links.new(tc.outputs[coord], mp.inputs["Vector"])
    return mp.outputs["Vector"], tc


def attr(nt, name, kind="Color"):
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = name
    return a.outputs[kind] if kind != "Fac" else a.outputs["Fac"]


def math_node(nt, op, a, b=None, val=None):
    m = nt.nodes.new("ShaderNodeMath"); m.operation = op
    if isinstance(a, (int, float)):
        m.inputs[0].default_value = a
    else:
        nt.links.new(a, m.inputs[0])
    if b is not None:
        if isinstance(b, (int, float)):
            m.inputs[1].default_value = b
        else:
            nt.links.new(b, m.inputs[1])
    return m.outputs[0]


def mixrgb(nt, fac, a, b, blend="MIX"):
    m = nt.nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = blend
    for sock, v in ((m.inputs[0], fac), (m.inputs[6], a), (m.inputs[7], b)):
        if isinstance(v, (int, float)):
            sock.default_value = v
        elif isinstance(v, tuple):
            sock.default_value = (*lin(v[:3]), *v[3:])
        else:
            nt.links.new(v, sock)
    return m.outputs[2]


def stone_material(name, kind, tint=(1, 1, 1), scale=0.55, bump=1.0, rough_core=False):
    """Rough dressed stone: Poly Haven rock texture, box-projected in object (= world) space, per-block tint."""
    m, nt, out = new_mat(name)
    tp = tex_paths("rock_boulder_dry" if kind == "limestone" else "dark_rock")
    vec, tc = mapping(nt, scale)
    diff = box_tex(nt, tp["diff"], vec)
    rgh = box_tex(nt, tp["rough"], vec, False)
    dsp = box_tex(nt, tp["disp"], vec, False)
    # second, larger-scale lookup to break tiling
    vec2, _ = mapping(nt, scale * 0.23, rot=0.7)
    diff2 = box_tex(nt, tp["diff"], vec2)
    col = mixrgb(nt, 0.35, diff.outputs["Color"], diff2.outputs["Color"], "MULTIPLY")
    col = mixrgb(nt, 0.6, col, diff.outputs["Color"])
    # per-block variation (attribute "bvar": rgb multiplier) and overall tint
    bv = attr(nt, "bvar")
    col = mixrgb(nt, 1.0, col, bv, "MULTIPLY")
    col = mixrgb(nt, 1.0, col, (*tint, 1), "MULTIPLY")
    # lichen / weathering spots (FOR SHOW): darker grey-green noise patches, subtle
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 2.2; nz.inputs["Detail"].default_value = 6
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.58; ramp.color_ramp.elements[1].position = 0.75
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    lich = (0.36, 0.36, 0.31, 1) if kind == "limestone" else (0.30, 0.31, 0.27, 1)
    col = mixrgb(nt, math_node(nt, "MULTIPLY", ramp.outputs["Color"], 0.35 if not rough_core else 0.1), col, lich)
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(col, p.inputs["Base Color"])
    rr = math_node(nt, "MULTIPLY_ADD", rgh.outputs["Color"], 0.25)
    rr.node.inputs[2].default_value = 0.72
    nt.links.new(rr, p.inputs["Roughness"])
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = bump; bmp.inputs["Distance"].default_value = 0.04
    nt.links.new(dsp.outputs["Color"], bmp.inputs["Height"])
    # coarse chisel / pitting bump
    nz2 = nt.nodes.new("ShaderNodeTexNoise"); nz2.inputs["Scale"].default_value = 9.0; nz2.inputs["Detail"].default_value = 4
    nt.links.new(tc.outputs["Object"], nz2.inputs["Vector"])
    bmp2 = nt.nodes.new("ShaderNodeBump"); bmp2.inputs["Strength"].default_value = 0.5; bmp2.inputs["Distance"].default_value = 0.03
    nt.links.new(nz2.outputs["Fac"], bmp2.inputs["Height"]); nt.links.new(bmp.outputs["Normal"], bmp2.inputs["Normal"])
    nt.links.new(bmp2.outputs["Normal"], p.inputs["Normal"])
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return m


def simple_material(name, col, rough=0.8, tex=None, tex_scale=1.0, sheen=0.0, coord="Object", attr_col=None,
                    bump=0.3, tex_mix=1.0):
    m, nt, out = new_mat(name)
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    c = (*lin(col), 1)
    cnode = None
    if attr_col:
        cnode = attr(nt, attr_col)
    if tex:
        tp = tex_paths(tex)
        vec, tc = mapping(nt, tex_scale, coord)
        d = box_tex(nt, tp["diff"], vec)
        # neutralise the texture's own colour: use its luminance as a pattern on the given colour
        bw = nt.nodes.new("ShaderNodeRGBToBW"); nt.links.new(d.outputs["Color"], bw.inputs[0])
        g = math_node(nt, "MULTIPLY", bw.outputs[0], 2.2)
        base = cnode if cnode is not None else c
        cc = mixrgb(nt, tex_mix, base, g, "MULTIPLY")
        nt.links.new(cc, p.inputs["Base Color"])
        if tp["disp"]:
            ds = box_tex(nt, tp["disp"], vec, False)
            bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = bump
            bmp.inputs["Distance"].default_value = 0.01
            nt.links.new(ds.outputs["Color"], bmp.inputs["Height"]); nt.links.new(bmp.outputs["Normal"], p.inputs["Normal"])
    elif cnode is not None:
        nt.links.new(cnode, p.inputs["Base Color"])
    else:
        p.inputs["Base Color"].default_value = c
    p.inputs["Roughness"].default_value = rough
    if sheen:
        p.inputs["Sheen Weight"].default_value = sheen
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return m


def skin_material():
    m, nt, out = new_mat("skin")
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(attr(nt, "skin"), p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.55
    p.inputs["Subsurface Weight"].default_value = 0.15
    p.inputs["Subsurface Radius"].default_value = (0.35, 0.15, 0.08)
    p.inputs["Subsurface Scale"].default_value = 0.03
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return m


def terrain_material():
    m, nt, out = new_mat("terrain")
    tg = tex_paths("withered_grass"); te = tex_paths("dry_ground_rocks")
    vg, tc = mapping(nt, 1 / 2.6)
    ve, _ = mapping(nt, 1 / 2.2, rot=0.4)
    vg2, _ = mapping(nt, 1 / 11.0, rot=1.1)
    gd = flat_tex(nt, tg["diff"], vg); gd2 = flat_tex(nt, tg["diff"], vg2)
    ed = flat_tex(nt, te["diff"], ve)
    gdisp = flat_tex(nt, tg["disp"], vg, False); edisp = flat_tex(nt, te["disp"], ve, False)
    grass = mixrgb(nt, 0.5, gd.outputs["Color"], gd2.outputs["Color"])
    # dry Mediterranean late-season tones: push towards straw / ochre (FOR SHOW)
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.515; hsv.inputs["Saturation"].default_value = 1.1; hsv.inputs["Value"].default_value = 0.95
    nt.links.new(grass, hsv.inputs["Color"])
    grass = mixrgb(nt, 0.35, hsv.outputs["Color"], (0.62, 0.52, 0.33, 1), "MULTIPLY")
    grass = mixrgb(nt, 0.25, grass, (0.62, 0.50, 0.30, 1))
    grass = mixrgb(nt, 1.0, grass, (0.72, 0.70, 0.66, 1), "MULTIPLY")
    # macro patches: maquis-dark olive vs straw (attribute "mq" from the same field as the shrubs)
    mq = attr(nt, "mq", "Fac")
    nzc = nt.nodes.new("ShaderNodeTexNoise"); nzc.inputs["Scale"].default_value = 0.05; nzc.inputs["Detail"].default_value = 5
    nt.links.new(tc.outputs["Object"], nzc.inputs["Vector"])
    patch = math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", nzc.outputs["Fac"], 0.35), 1.6)
    grass = mixrgb(nt, math_node(nt, "MULTIPLY", patch, 0.35), grass, (0.55, 0.45, 0.28, 1))
    grass = mixrgb(nt, math_node(nt, "MULTIPLY", mq, 0.85), grass, (0.20, 0.22, 0.12, 1))
    earth = mixrgb(nt, 0.6, ed.outputs["Color"], (0.62, 0.50, 0.38, 1), "MULTIPLY")
    earth = mixrgb(nt, 0.35, earth, ed.outputs["Color"])
    ef = attr(nt, "earth", "Fac")
    nze = nt.nodes.new("ShaderNodeTexNoise"); nze.inputs["Scale"].default_value = 0.9; nze.inputs["Detail"].default_value = 6
    nt.links.new(tc.outputs["Object"], nze.inputs["Vector"])
    efac = math_node(nt, "MULTIPLY", math_node(nt, "ADD", ef, math_node(nt, "SUBTRACT", nze.outputs["Fac"], 0.5)), 1.0)
    efac = math_node(nt, "MAXIMUM", math_node(nt, "MINIMUM", math_node(nt, "MULTIPLY", math_node(nt, "SUBTRACT", efac, 0.35), 3.0), 1.0), 0.0)
    col = mixrgb(nt, efac, grass, earth)
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(col, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.92
    h = mixrgb(nt, efac, gdisp.outputs["Color"], edisp.outputs["Color"])
    bw = nt.nodes.new("ShaderNodeRGBToBW"); nt.links.new(h, bw.inputs[0])
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.6; bmp.inputs["Distance"].default_value = 0.08
    nt.links.new(bw.outputs[0], bmp.inputs["Height"]); nt.links.new(bmp.outputs["Normal"], p.inputs["Normal"])
    haze(nt, p.outputs[0], out)
    try:
        m.cycles.emission_sampling = "NONE"     # the haze emission must not become a 1M-triangle light source
    except Exception:
        pass
    return m


# --------------------------------------------------------------------------------------------------------------
# rock templates (rough blocks): rounded box + low-frequency shape noise (FOR SHOW)
def rock_templates(n=24, sub=7, seed=3):
    r = np.random.default_rng(seed)
    g = np.linspace(-0.5, 0.5, sub + 1)
    pts = []
    faces = []
    idx = {}

    def vid(p):
        k = tuple(np.round(p, 5))
        if k not in idx:
            idx[k] = len(pts); pts.append(p)
        return idx[k]
    for ax in range(3):
        for s in (-0.5, 0.5):
            a1, a2 = [i for i in range(3) if i != ax]
            for i in range(sub):
                for j in range(sub):
                    q = []
                    for (di, dj) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3); p[ax] = s; p[a1] = g[i + di]; p[a2] = g[j + dj]
                        q.append(vid(p))
                    if (s > 0) == (ax != 1):
                        q = q[::-1]
                    faces.append([q[0], q[1], q[2]]); faces.append([q[0], q[2], q[3]])
    P = np.array(pts); F = np.array(faces)
    # orientation check: make normals point outwards
    c = P[F].mean(1); nrm = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    flip = (nrm * c).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    out = []
    for k in range(n):
        rad = r.uniform(0.18, 0.34)
        q = np.clip(P, -0.5 + rad, 0.5 - rad)
        dvec = P - q
        dn = dvec / (np.linalg.norm(dvec, axis=1, keepdims=True) + 1e-9)
        V = q + rad * dn
        disp = np.zeros(len(V))
        for oc, amp in ((1.0, 0.06), (2.2, 0.03), (5.0, 0.012)):
            for _ in range(3):
                kk = r.normal(size=3); kk /= np.linalg.norm(kk)
                disp += amp * np.sin(V @ kk * 2 * np.pi * oc + r.uniform(0, 6.3))
        # a few flat-ish facets (dressed faces) by clamping
        V = V + dn * disp[:, None]
        cut = r.uniform(0.43, 0.5, 3)
        V = np.clip(V, -cut, cut) * 0.5 / cut[None] * np.array([1, 1, 1])
        # taper and skew: sub-rectangular, not brick-like
        tp = r.uniform(-0.12, 0.12); sk = r.uniform(-0.1, 0.1)
        V[:, 0] *= 1 - tp * V[:, 2] * 2
        V[:, 0] += sk * V[:, 2]
        V[:, 2] *= 1 + r.uniform(-0.06, 0.06) * np.sign(V[:, 0])
        out.append(V)
    return out, F


ROCKS, ROCK_F = rock_templates()


def add_rocks(mb, C, Rm, S, var, mat=0, jitter=0.0):
    """Place rough stones (centres C (n,3), rotation (n,3,3), size S (n,3))."""
    for i in range(len(C)):
        T = ROCKS[RNG.integers(len(ROCKS))]
        flip = np.array([RNG.choice([-1, 1]), RNG.choice([-1, 1]), 1.0])
        V = (T * flip[None] * S[i][None]) @ Rm[i].T + C[i][None]
        F = ROCK_F if np.prod(flip) > 0 else ROCK_F[:, ::-1]
        mb.add(V, F, mat, bvar=np.broadcast_to(var[i], (3,)))


# --------------------------------------------------------------------------------------------------------------
def build_tower(coll, mat_stone, mat_core):
    log("tower")
    xyz, ldh, ang = D["blk_xyz"], D["blk_ldh"], D["blk_ang"]
    n = len(xyz)
    mb = MB()
    tint_var = RNG.uniform(0.78, 1.12, n)
    var = np.c_[tint_var * RNG.uniform(0.97, 1.03, n), tint_var * RNG.uniform(0.97, 1.03, n), tint_var * RNG.uniform(0.95, 1.03, n)]
    Rm = np.stack([rz(a + RNG.normal(0, 0.03)) @ rx(RNG.normal(0, 0.035)) @ ry(RNG.normal(0, 0.035)) for a in ang])
    S = ldh * np.c_[RNG.uniform(0.90, 0.99, n), RNG.uniform(0.9, 1.0, n), RNG.uniform(0.9, 1.06, n)]
    # small outward/inward offsets of the face stones (irregular face; FOR SHOW)
    C = xyz.copy()
    tw = INFO["towers"]
    for t in tw:
        m = D["blk_tower"] == t["tid"]
        d = C[m, :2] - np.array([t["cx"], t["cy"]])
        r = np.linalg.norm(d, axis=1, keepdims=True)
        C[m, :2] += d / np.maximum(r, 1e-6) * RNG.normal(0, 0.04, (m.sum(), 1))
    C[:, 2] += RNG.normal(0, 0.015, n)
    add_rocks(mb, C, Rm, S, var)
    # small wedge stones (zeppe) in the outer joints, FOR SHOW
    zc, zs, zr = [], [], []
    for t in tw:
        m = np.where(D["blk_tower"] == t["tid"])[0]
        for i in m:
            zb = xyz[i, 2]
            ro = t["R0"] + (t["R1"] - t["R0"]) * zb / t["H"]
            dxy = xyz[i, :2] - np.array([t["cx"], t["cy"]]); r = np.linalg.norm(dxy)
            if r < ro - 0.6 or RNG.random() < 0.35:
                continue
            th = math.atan2(dxy[1], dxy[0]) + (ldh[i, 0] / 2) / max(r, 0.5) * RNG.choice([-1, 1])
            rr_ = ro - 0.12
            zc.append([t["cx"] + rr_ * math.cos(th), t["cy"] + rr_ * math.sin(th), zb + RNG.uniform(-0.15, 0.15)])
            zs.append([RNG.uniform(0.12, 0.25), RNG.uniform(0.2, 0.3), RNG.uniform(0.08, 0.2)])
            zr.append(rz(th + RNG.normal(0, 0.4)))
    if zc:
        add_rocks(mb, np.array(zc), np.stack(zr), np.array(zs), np.repeat(RNG.uniform(0.7, 1.0, (len(zc), 1)), 3, 1))
    ob = mb.build("tower_blocks", coll, [mat_stone])
    # rubble core (model's core rings), with a lumpy look through the material; shift down a touch to sit in gaps
    V, F = D["core_V"].copy(), D["core_T"]
    if len(V):
        V[:, 2] -= 0.04
        make_mesh("rubble_core", V, F, coll, [mat_core], None, False)
        # scatter small stones on the exposed top of the core of the current course (FOR SHOW)
        top = INFO["keep_top_z"]
        k = INFO["towers"][0]
        mb2 = MB()
        ro = k["R0"] + (k["R1"] - k["R0"]) * (top - 0.5) / k["H"] - 0.8
        ri = k["rc0"] * max(0.0, 1 - ((top - 0.5) / k["hc"]) ** 2.5) ** 0.5 + 0.7
        nn = 500
        rr_ = np.sqrt(RNG.uniform(ri ** 2, max(ro, ri + 0.1) ** 2, nn)); aa = RNG.uniform(0, 2 * np.pi, nn)
        zz = np.full(nn, top - 0.5 - 0.06)
        sz = RNG.uniform(0.12, 0.32, (nn, 3)); sz[:, 2] *= 0.6
        C2 = np.c_[rr_ * np.cos(aa), rr_ * np.sin(aa), zz + sz[:, 2] * 0.3]
        R2 = np.stack([rz(a) for a in RNG.uniform(0, 6.3, nn)])
        add_rocks(mb2, C2, R2, sz, np.c_[RNG.uniform(0.6, 0.95, (nn, 1)).repeat(3, 1)])
        mb2.build("core_stones", coll, [mat_stone])
    return ob


# --------------------------------------------------------------------------------------------------------------
HAIR = [(0.05, 0.035, 0.025), (0.09, 0.06, 0.04), (0.04, 0.035, 0.03), (0.13, 0.08, 0.05)]
# plain undyed / earth-dyed wool and linen (FOR SHOW)
CLOTH = [(0.62, 0.55, 0.43), (0.48, 0.38, 0.27), (0.70, 0.64, 0.52), (0.40, 0.31, 0.22), (0.56, 0.47, 0.34),
         (0.66, 0.60, 0.50), (0.44, 0.36, 0.30), (0.52, 0.30, 0.20)]
SKIN = [(0.50, 0.33, 0.23), (0.44, 0.29, 0.20), (0.56, 0.38, 0.27), (0.38, 0.25, 0.17)]


def person(mb, feet, yaw, lean=0.0, stride=0.0, reach=0.0, seed=0, kneel=0.0, arms=None, hold_pole=False):
    """Human-proportioned figure (~1.6 m), short belted tunic, bare arms and legs, sandals. FOR SHOW."""
    r = np.random.default_rng(seed)
    hgt = r.uniform(1.55, 1.70) / 1.62
    cloth = lin(np.array(CLOTH[r.integers(len(CLOTH))]) * r.uniform(0.9, 1.06))
    skin = lin(SKIN[r.integers(len(SKIN))])
    hair = lin(HAIR[r.integers(len(HAIR))])
    belt = lin([0.24, 0.16, 0.10])
    W = rz(yaw)
    tilt = ry(lean * 0.35)          # whole-body tilt (pulling)
    bend = ry(lean * 1.1)           # hip bend
    hip_c = np.array([0, 0, 0.88])

    def P(p, upper=False):
        p = np.asarray(p, float) * hgt
        if upper:
            p = hip_c * hgt + bend @ (p - hip_c * hgt)
        return feet + W @ (tilt @ p)

    def add(V, F, mat, col):
        mb.add(V, F, mat, cloth=col if mat == 1 else cloth, skin=skin)
    # legs
    for sgn in (1, -1):
        sw = 0.32 * stride * sgn
        hip = np.array([0, 0.09 * sgn, 0.88])
        kneep = hip + ry(sw) @ np.array([0, 0.01 * sgn, -0.42])
        ank = kneep + ry(sw - 0.1 * abs(stride)) @ np.array([0, 0, -0.38])
        if kneel and sgn > 0:
            kneep = hip + np.array([0.35, 0, -0.30]); ank = kneep + np.array([-0.38, 0, -0.05])
        V, F = limb([P(hip), P(kneep), P(ank)], [0.072 * hgt, 0.050 * hgt, 0.038 * hgt], 10)
        add(V, F, 0, skin)
        fV, fF = ellipsoid(P(ank + np.array([0.06, 0, -0.04])), W @ tilt, np.array([0.13, 0.05, 0.035]) * hgt, 10, 6)
        mb.add(fV, fF, 3, cloth=belt, skin=skin)
    # tunic skirt (lower body frame) and torso (bent frame)
    rings = []
    for z, rxx, ryy in ((0.95, 0.135, 0.165), (0.80, 0.17, 0.20), (0.62, 0.21, 0.235), (0.50, 0.225, 0.25)):
        C = np.array([0.0, 0, z])
        rings.append((P(C, z > 0.88), W @ tilt @ np.array([1.0, 0, 0]), W @ tilt @ np.array([0, 1.0, 0]), rxx * hgt, ryy * hgt))
    V, F = loft(rings, 16, caps=True)
    add(V, F, 1, cloth)
    rings = []
    for z, rxx, ryy in ((0.90, 0.13, 0.16), (1.05, 0.125, 0.165), (1.22, 0.125, 0.185), (1.34, 0.11, 0.19), (1.40, 0.06, 0.10)):
        C = np.array([0.0, 0, z])
        rings.append((P(C, True), W @ tilt @ bend @ np.array([1.0, 0, 0]), W @ tilt @ bend @ np.array([0, 1.0, 0]), rxx * hgt, ryy * hgt))
    V, F = loft(rings, 16, caps=True)
    add(V, F, 1, cloth)
    # belt
    rings = [(P([0, 0, z], True), W @ tilt @ bend @ np.array([1.0, 0, 0]), W @ tilt @ bend @ np.array([0, 1.0, 0]), 0.142 * hgt, 0.172 * hgt) for z in (0.92, 0.97)]
    V, F = loft(rings, 16)
    mb.add(V, F, 3, cloth=belt, skin=skin)
    # neck + head + hair
    V, F = limb([P([0.0, 0, 1.38], True), P([0.01, 0, 1.47], True)], [0.05 * hgt, 0.048 * hgt], 8)
    add(V, F, 0, skin)
    Rh = W @ tilt @ bend @ ry(-lean * 0.6)
    hc = P([0.015, 0, 1.56], True)
    V, F = ellipsoid(hc, Rh, np.array([0.10, 0.083, 0.115]) * hgt)
    add(V, F, 0, skin)
    V, F = ellipsoid(hc + Rh @ np.array([-0.035, 0, 0.03]) * hgt, Rh, np.array([0.092, 0.087, 0.092]) * hgt, 14, 9)
    mb.add(V, F, 2, cloth=hair, skin=skin)
    nose = hc + Rh @ np.array([0.095, 0, -0.01]) * hgt
    V, F = ellipsoid(nose, Rh, np.array([0.025, 0.018, 0.03]) * hgt, 8, 5)
    add(V, F, 0, skin)
    # arms (in the bent frame)
    for sgn in (1, -1):
        rr = reach if arms is None else arms[0 if sgn > 0 else 1]
        a = np.radians(80) * rr
        sh = np.array([0.0, 0.20 * sgn, 1.34])
        d1 = np.array([math.sin(a), 0.05 * sgn, -math.cos(a)])
        el = sh + 0.29 * d1
        a2 = a + np.radians(25) * rr + np.radians(10)
        d2 = np.array([math.sin(a2), -0.06 * sgn * rr, -math.cos(a2)])
        wr = el + 0.26 * d2
        V, F = limb([P(sh, True), P(el, True), P(wr, True)], [0.048 * hgt, 0.038 * hgt, 0.03 * hgt], 9)
        add(V, F, 0, skin)
        V, F = limb([P(sh - np.array([0, 0.01 * sgn, 0.0]), True), P(sh + 0.12 * d1, True)], [0.066 * hgt, 0.06 * hgt], 10)
        add(V, F, 1, cloth)    # short sleeve
        V, F = ellipsoid(P(wr + 0.05 * d2, True), W @ tilt @ bend, np.array([0.05, 0.03, 0.05]) * hgt, 8, 5)
        add(V, F, 0, skin)
    return P(np.array([0.0, 0.0, 1.34]) + np.array([0.55 * math.sin(np.radians(80) * reach), 0, -0.55 * math.cos(np.radians(80) * reach)]), True)


def build_people(coll, mats):
    log("people")
    mb = MB()
    feet, yaw, lean, stride, reach = D["ppl_feet"], D["ppl_yaw"], D["ppl_lean"], D["ppl_stride"], D["ppl_reach"]
    kneel, role = D["ppl_kneel"], D["ppl_role"]
    for i in range(len(feet)):
        f = feet[i].copy()
        if role[i] not in ("setting",):          # stand on the terrain
            f[2] = float(ground(f[0], f[1]))
        if role[i] == "yard":
            person(mb, f, float(yaw[i]), 0.45, 0.0, 0.0, seed=1000 + i, arms=(0.85, 0.35))
        else:
            person(mb, f, float(yaw[i]), float(lean[i]), float(stride[i]), float(reach[i]), seed=1000 + i, kneel=float(kneel[i]))
    return mb


# --------------------------------------------------------------------------------------------------------------
def cylinder_between(mb, p0, p1, r, mat, nseg=8, col=(0.4, 0.3, 0.2)):
    V, F = limb([p0, p1], [r, r * 0.9], nseg)
    mb.add(V, F, mat, cloth=np.array(col), skin=np.array(col))


def build_debris(coll, mat_stone):
    """Stone chips from dressing around the yard and small stones at the tower foot (FOR SHOW)."""
    yard = np.array(INFO["yard"]); u = np.array(INFO["u"])
    mb = MB()
    pts = []
    c = yard + u * 4.5
    n1 = 900
    r1 = np.abs(RNG.normal(0, 6.0, n1)); a1 = RNG.uniform(0, 2 * np.pi, n1)
    pts.append(np.c_[c[0] + r1 * np.cos(a1) * 1.3, c[1] + r1 * np.sin(a1) * 1.3])
    k = INFO["towers"][0]
    n2 = 500
    a2 = RNG.uniform(0, 2 * np.pi, n2); r2 = k["R0"] + np.abs(RNG.normal(0.3, 1.2, n2))
    pts.append(np.c_[r2 * np.cos(a2), r2 * np.sin(a2)])
    P = np.concatenate(pts)
    n = len(P)
    sz = RNG.uniform(0.04, 0.16, (n, 3)) * np.where(RNG.random(n) < 0.1, 2.0, 1.0)[:, None]
    sz[:, 2] *= 0.6
    z = ground(P[:, 0], P[:, 1]) + sz[:, 2] * 0.25
    R = np.stack([rz(a) @ rx(RNG.normal(0, 0.3)) for a in RNG.uniform(0, 6.3, n)])
    add_rocks(mb, np.c_[P, z], R, sz, np.repeat(RNG.uniform(0.75, 1.05, (n, 1)), 3, 1))
    mb.build("debris", coll, [mat_stone])


def build_props(coll, mats_stone, mat_wood, mat_rope):
    """Sledges, levers, ropes, mauls, yard and quarry blocks from render_v2's frame (shapes FOR SHOW)."""
    log("props")
    C, R, S, kind = D["box_C"], D["box_R"], D["box_S"], D["box_kind"]
    mbw = MB(); mbr = MB(); mbs = MB()
    for i in range(len(C)):
        k = kind[i]
        if k in ("wood", "rope"):
            L, w = S[i][0], max(S[i][1], S[i][2])
            ax = R[i][:, 0]
            if L > 4 * w or k == "rope":   # pole / rope segment -> round
                p0 = C[i] - ax * L / 2; p1 = C[i] + ax * L / 2
                if k == "rope":
                    # gentle sag
                    mid = (p0 + p1) / 2 - np.array([0, 0, 0.06 * L / 3])
                    V, F = limb([p0, mid, p1], [0.016, 0.016, 0.016], 6)
                    mbr.add(V, F, 0, cloth=np.array([0.6, 0.5, 0.35]))
                else:
                    V, F = limb([p0, p1], [w * 0.55, w * 0.45], 8)
                    mbw.add(V, F, 0, cloth=np.array([0.4, 0.3, 0.2]))
            else:   # sledge runner / deck: bevelled timber
                T = ROCKS[0] * 0 + np.clip(ROCKS[0] / np.abs(ROCKS[0]).max(0) * 0.5, -0.5, 0.5)
                V = (T * S[i][None]) @ R[i].T + C[i][None]
                mbw.add(V, ROCK_F, 0, cloth=np.array([0.4, 0.3, 0.2]))
        elif k == "maul":
            add_rocks(mbs, C[i][None], R[i][None], (S[i] * 1.1)[None], np.array([[0.8, 0.8, 0.8]]))
        else:
            add_rocks(mbs, C[i][None], R[i][None], S[i][None], np.full((1, 3), RNG.uniform(0.85, 1.05)))
    out = []
    if mbw.V:
        out.append(mbw.build("timber", coll, [mat_wood]))
    if mbr.V:
        out.append(mbr.build("ropes", coll, [mat_rope]))
    if mbs.V:
        out.append(mbs.build("yard_stones", coll, [mats_stone]))
    return out


# --------------------------------------------------------------------------------------------------------------
def ox(mb, pos, yaw, seed, coat):
    """Procedural ox, ~1.4 m at the withers, ~2.5 m nose to tail, mid-length horns. FOR SHOW."""
    r = np.random.default_rng(seed)
    W = rz(yaw)
    gz = float(ground(pos[0], pos[1]))
    base = np.array([pos[0], pos[1], gz])

    def P(p):
        return base + W @ np.asarray(p, float)
    coat = lin(coat)
    dark = coat * 0.45
    yv, zv = W @ np.array([0, 1.0, 0]), W @ np.array([0, 0, 1.0])
    rings = [(P([x, 0, z]), yv, zv, w, h) for x, z, w, h in (
        (-0.92, 1.13, 0.10, 0.12), (-0.86, 1.09, 0.22, 0.27), (-0.70, 1.04, 0.28, 0.34), (-0.35, 1.00, 0.30, 0.36),
        (0.0, 1.00, 0.31, 0.37), (0.35, 1.03, 0.30, 0.37), (0.58, 1.03, 0.25, 0.35), (0.74, 1.02, 0.16, 0.25),
        (0.80, 1.02, 0.06, 0.10))]
    V, F = loft(rings, 20)
    mb.add(V, F, 0, cloth=coat)
    V, F = ellipsoid(P([0.62, 0, 0.72]), W, [0.16, 0.10, 0.17], 12, 8)      # brisket / dewlap
    mb.add(V, F, 0, cloth=coat)
    V, F = ellipsoid(P([0.40, 0, 1.25]), W, [0.30, 0.17, 0.13], 12, 8)      # withers
    mb.add(V, F, 0, cloth=coat)
    # neck, slightly lowered (in the yoke), head pointing down-forward
    V, F = limb([P([0.62, 0, 1.12]), P([0.92, 0, 1.08]), P([1.10, 0, 1.00])], [0.24, 0.19, 0.14], 14)
    mb.add(V, F, 0, cloth=coat)
    hd = np.array([0.62, 0, -0.78]); a = math.atan2(hd[0], hd[2])
    Rh = W @ ry(a)
    hc = np.array([1.22, 0, 0.86])
    V, F = ellipsoid(P(hc), Rh, [0.12, 0.105, 0.23], 14, 10)
    mb.add(V, F, 0, cloth=coat)
    V, F = ellipsoid(P(hc + hd * 0.2), Rh, [0.085, 0.09, 0.08], 12, 8)     # muzzle
    mb.add(V, F, 0, cloth=lin([0.12, 0.10, 0.09]))
    poll = hc - hd * 0.2
    for sgn in (1, -1):
        V, F = ellipsoid(P(poll + np.array([0.0, 0.13 * sgn, -0.04])), W @ rx(0.4 * sgn), [0.05, 0.10, 0.035], 8, 5)
        mb.add(V, F, 0, cloth=coat)                                         # ears
        pts = [P(poll + np.array([0, 0.05 * sgn, 0.02])), P(poll + np.array([0.02, 0.17 * sgn, 0.06])),
               P(poll + np.array([0.09, 0.26 * sgn, 0.15])), P(poll + np.array([0.17, 0.28 * sgn, 0.26]))]
        V, F = limb(pts, [0.04, 0.032, 0.022, 0.008], 8)
        mb.add(V, F, 1, cloth=lin([0.75, 0.70, 0.60]))                     # horns
    ph = r.uniform(0, 6.3) + OX_PHASE   # v3: leg swing advances with the animation
    for i, (x, y) in enumerate(((0.52, 0.16), (0.52, -0.16), (-0.62, 0.17), (-0.62, -0.17))):
        sw = 0.22 * math.sin(ph + (0 if i in (0, 3) else math.pi))
        top = np.array([x, y, 0.95])
        knee = top + ry(sw) @ np.array([0.03 if x > 0 else -0.07, 0, -0.50])
        hoof = knee + ry(sw * 0.5 + (0.0 if x > 0 else 0.12)) @ np.array([0, 0, -0.42])
        V, F = limb([P(top), P(top + (knee - top) * 0.45), P(knee), P(hoof)], [0.15 if x > 0 else 0.17, 0.11 if x > 0 else 0.12, 0.07, 0.055], 12)
        mb.add(V, F, 0, cloth=coat * 0.85)
        V, F = ellipsoid(P(hoof + np.array([0.025, 0, -0.01])), W, [0.065, 0.05, 0.04], 8, 5)
        mb.add(V, F, 0, cloth=lin([0.06, 0.05, 0.05]))
    V, F = limb([P([-0.90, 0, 1.17]), P([-0.97, 0, 0.85]), P([-0.95, 0, 0.48])], [0.035, 0.025, 0.02], 6)
    mb.add(V, F, 0, cloth=coat)
    V, F = ellipsoid(P([-0.95, 0, 0.42]), W, [0.04, 0.04, 0.09], 8, 5)
    mb.add(V, F, 0, cloth=dark)


def build_oxen(coll, mats, mat_wood, mat_rope, mat_stone, mbp):
    """HYPOTHESIS element (S3e_oxen; not in MR_P10): a yoked pair hauling a block on a sledge toward the yard."""
    log("oxen")
    u = np.array(INFO["u"]); v = np.array(INFO["v"])
    yard = np.array(INFO["yard"])
    # approach the yard from the south-east, heading north-west; sledge behind the oxen
    target = yard + np.array([-3.0, -5.0])
    centre = np.array([A.ox[0], A.ox[1]])
    head_dir = target - centre; head_dir /= np.linalg.norm(head_dir)
    side = np.array([-head_dir[1], head_dir[0]])
    yaw = math.atan2(head_dir[1], head_dir[0])
    mbo = MB()
    for k, sgn in enumerate((1, -1)):
        p = centre - head_dir * 1.1 + side * 0.48 * sgn
        coat = np.array([0.38, 0.21, 0.12]) if k == 0 else np.array([0.31, 0.21, 0.14])
        ox(mbo, p, yaw, 50 + k, coat)
    mbo.build("oxen", coll, mats)
    mbw = MB(); mbr = MB(); mbs = MB()
    gz = lambda p: float(ground(p[0], p[1]))
    # yoke across the necks (just in front of the withers), with bows
    yc = centre - head_dir * 1.1 + head_dir * 0.68
    y0 = np.r_[yc + side * 0.85, gz(yc) + 1.30]; y1 = np.r_[yc - side * 0.85, gz(yc) + 1.30]
    V, F = limb([y0, (y0 + y1) / 2 + np.array([0, 0, 0.05]), y1], [0.06, 0.07, 0.06], 10)
    mbw.add(V, F, 0, cloth=np.array([0.4, 0.3, 0.2]))
    for sgn in (1, -1):
        c = yc + side * 0.48 * sgn
        for s2 in (1, -1):
            a = np.r_[c + side * 0.2 * s2, gz(c) + 1.30]
            b = np.r_[c + side * 0.16 * s2 - head_dir * 0.02, gz(c) + 0.92]
            V, F = limb([a, b], [0.018, 0.018], 6)
            mbw.add(V, F, 0, cloth=np.array([0.4, 0.3, 0.2]))
    # draught pole from yoke to sledge
    sled_c = centre - head_dir * 4.6
    p_end = np.r_[sled_c + head_dir * 1.0, gz(sled_c) + 0.30]
    V, F = limb([np.r_[yc, gz(yc) + 1.28], p_end], [0.055, 0.06], 10)
    mbw.add(V, F, 0, cloth=np.array([0.4, 0.3, 0.2]))
    # sledge: two runners with upturned fronts + cross slats
    for sgn in (1, -1):
        rc_ = sled_c + side * 0.45 * sgn
        pts = [np.r_[rc_ - head_dir * 1.1, gz(rc_) + 0.08], np.r_[rc_ + head_dir * 0.8, gz(rc_) + 0.08],
               np.r_[rc_ + head_dir * 1.15, gz(rc_) + 0.22]]
        V, F = limb(pts, [0.08, 0.08, 0.07], 8)
        mbw.add(V, F, 0, cloth=np.array([0.4, 0.3, 0.2]))
    for t in np.linspace(-0.9, 0.8, 6):
        a = np.r_[sled_c + head_dir * t + side * 0.6, gz(sled_c) + 0.19]
        b = np.r_[sled_c + head_dir * t - side * 0.6, gz(sled_c) + 0.19]
        V, F = limb([a, b], [0.045, 0.045], 6)
        mbw.add(V, F, 0, cloth=np.array([0.4, 0.3, 0.2]))
    # a ~450 kg-class block on it (FOR SHOW size, ~0.8 x 0.6 x 0.45 m), lashed
    bs = np.array([0.95, 0.68, 0.48])
    bc = np.r_[sled_c, gz(sled_c) + 0.24 + bs[2] / 2]
    add_rocks(mbs, bc[None], rz(yaw)[None], bs[None], np.array([[0.95, 0.95, 0.92]]))
    for t in (-0.25, 0.25):
        pts = []
        for a in np.linspace(0, np.pi, 7):
            pts.append(bc + rz(yaw) @ np.array([t, 0.38 * math.cos(a), -0.26 + 0.53 * math.sin(a)]))
        V, F = limb(pts, [0.016] * len(pts), 6)
        mbr.add(V, F, 0, cloth=np.array([0.6, 0.5, 0.35]))
    mbw.build("ox_timber", coll, [mat_wood]); mbr.build("ox_ropes", coll, [mat_rope]); mbs.build("ox_block", coll, [mat_stone])
    # drover walking at the left ox's head with a goad; a second person beside the sledge
    p1 = centre + side * 1.25 + head_dir * 0.3
    hand = person(mbp, np.r_[p1, gz(p1)], yaw - 0.25, lean=0.05, stride=0.6, reach=0.35, seed=77, arms=(0.7, 0.1))
    tip = np.r_[p1 + head_dir * 1.4 - side * 0.3, gz(p1) + 2.2]
    V, F = limb([hand - np.array([0, 0, 0.6]), tip], [0.018, 0.012], 6)
    mbp.add(V, F, 4, cloth=np.array([0.4, 0.3, 0.2]), skin=np.array([0.4, 0.3, 0.2]))
    p2 = sled_c - side * 1.3 + head_dir * 0.4
    person(mbp, np.r_[p2, gz(p2)], yaw + 0.1, lean=0.1, stride=-0.5, reach=0.15, seed=78)
    return centre, head_dir


# --------------------------------------------------------------------------------------------------------------
def build_ramp(coll, mat_earth, mat_wood, mat_stone, ang_deg=212.0):
    """HYPOTHESIS element (S4b_ramp, Laner 1999; not in MR_P10): earth-and-rubble ramp up to the working course,
    with stone-revetted sides and timber sleepers. Radial, slope ~1:3. FOR SHOW geometry."""
    log("ramp")
    k = INFO["towers"][0]
    top = INFO["keep_top_z"] - 0.5
    a = math.radians(ang_deg)
    d = np.array([math.cos(a), math.sin(a)]); s = np.array([-d[1], d[0]])
    r_top = k["R0"] + (k["R1"] - k["R0"]) * top / k["H"] - 0.6
    L = top * 2.4
    w_top = 2.3
    batter = 0.28                                         # side slope run/rise (revetted rubble sides)
    nL, nW = 60, 14
    V, F = [], []
    ts = np.linspace(0, 1, nL)
    for t in ts:
        p = d * (r_top + t * L)
        zt = top * (1 - t)
        g = float(ground(*p))
        zt = max(zt, g)
        half = w_top / 2 + batter * (zt - g)
        ws = np.concatenate([np.linspace(-half - 0.3, -w_top / 2, nW // 2), np.linspace(w_top / 2, half + 0.3, nW // 2)])
        for w in ws:
            q = p + s * w
            gg = float(ground(*q))
            if abs(w) <= w_top / 2 + 1e-6:
                z = zt
            else:
                z = zt - (abs(w) - w_top / 2) / batter
            V.append([q[0], q[1], max(z, gg - 0.05)])
    V = np.array(V)
    for i in range(nL - 1):
        for j in range(nW - 1):
            a0 = i * nW + j; b0 = a0 + 1; c0 = a0 + nW + 1; d0 = a0 + nW
            F.append([a0, d0, c0]); F.append([a0, c0, b0])
    F = np.array(F)
    # inner end against the wall: extend the first row a bit into the wall
    att_e = np.zeros(len(V))
    make_mesh("ramp", V, F, coll, [mat_earth], None, True, {"earth": ("POINT", "FLOAT", np.ones(len(V))),
                                                            "mq": ("POINT", "FLOAT", np.zeros(len(V)))})
    # revetment stones along both side faces, sleepers across the top
    mbs = MB(); mbw = MB()
    nn = 520
    t = RNG.uniform(0.0, 0.98, nn); side_ = RNG.choice([-1, 1], nn); fr = RNG.uniform(0.0, 1.0, nn) ** 0.7
    for k in range(nn):
        p = d * (r_top + t[k] * L)
        zt = top * (1 - t[k]); g = float(ground(*p))
        if zt - g < 0.2:
            continue
        z = g + fr[k] * (zt - g)
        w = w_top / 2 + batter * (zt - z) + 0.05
        c = np.r_[p + s * w * side_[k], z]
        sz = RNG.uniform(0.22, 0.5, 3); sz[2] *= 0.7
        add_rocks(mbs, c[None], (rz(RNG.uniform(0, 6.3)) @ rx(-0.3 * side_[k]))[None], sz[None],
                  np.full((1, 3), RNG.uniform(0.65, 0.95)))
    for t in np.linspace(0.03, 0.95, 22):
        p = d * (r_top + t * L)
        zt = max(top * (1 - t), float(ground(*p)))
        V2, F2 = limb([np.r_[p - s * 1.25, zt + 0.06], np.r_[p + s * 1.25, zt + 0.06]], [0.07, 0.065], 8)
        mbw.add(V2, F2, 0, cloth=np.array([0.4, 0.3, 0.2]))
    mbs.build("ramp_rubble", coll, [mat_stone]); mbw.build("ramp_sleepers", coll, [mat_wood])
    return d, r_top, L


# --------------------------------------------------------------------------------------------------------------
def build_terrain(coll, mat, ramp=None, ox_c=None):
    log("terrain")
    ax = TAX; n = len(ax)
    XX, YY = np.meshgrid(ax, ax)
    V = np.c_[XX.ravel(), YY.ravel(), TZ.ravel()]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1))
    a = (j * n + i).ravel(); b = a + 1; c = a + n; d = c + 1
    F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    x, y = V[:, 0], V[:, 1]
    rr = np.hypot(x, y)
    site_r = INFO["site_r"]
    u = np.array(INFO["u"]); q = np.array(INFO["q"]); yard = np.array(INFO["yard"])
    earth = np.clip(1 - (rr - (site_r + 4)) / 10, 0, 1)
    # track from the quarry to the yard (render_v2's straight haul line)
    p0 = q - u * 6; p1 = yard + u * 2
    dvec = p1 - p0; L = np.linalg.norm(dvec); uu = dvec / L
    rel = np.c_[x, y] - p0
    tpar = np.clip(rel @ uu, 0, L)
    dist = np.linalg.norm(rel - tpar[:, None] * uu[None], axis=1)
    earth = np.maximum(earth, np.clip(1 - (dist - 3.5) / 3.0, 0, 1))
    dq = np.hypot(x - q[0], y - q[1])
    earth = np.maximum(earth, np.clip(1 - (dq - 16) / 8, 0, 1))
    dy_ = np.hypot(x - yard[0] - u[0] * 4, y - yard[1] - u[1] * 4)
    earth = np.maximum(earth, np.clip(1 - (dy_ - 12) / 6, 0, 1))
    if ox_c is not None:
        c, hd = ox_c
        rel = np.c_[x, y] - c
        tp = rel @ hd
        dd = np.abs(rel @ np.array([-hd[1], hd[0]]))
        trail = (tp > -40) & (tp < 2)
        earth = np.maximum(earth, np.where(trail, np.clip(1 - (dd - 1.6) / 2.0, 0, 1) * 0.85, 0))
    if ramp is not None:
        dr, r_top, Lr = ramp
        rel = np.c_[x, y]
        tp = rel @ dr; dd = np.abs(rel @ np.array([-dr[1], dr[0]]))
        earth = np.maximum(earth, np.where((tp > r_top) & (tp < r_top + Lr + 6), np.clip(1 - (dd - 6) / 4, 0, 1), 0))
    mq = smooth_field(x, y, 11)
    mq = np.clip((mq - 0.42) * 2.6, 0, 1) * (1 - earth) * np.clip((rr - 40) / 40, 0, 1)
    att = {"earth": ("POINT", "FLOAT", earth), "mq": ("POINT", "FLOAT", mq)}
    # grass tuft density: near the camera only (far ground is texture), patchy (FOR SHOW)
    dc = np.hypot(x - CAM[0], y - CAM[1])
    patch = smooth_field(x, y, 5, scales=(3, 7, 15, 30))
    gd = np.clip((1 - earth) + 0.10 * earth * (rr > site_r + 6), 0, 1) * np.clip(1 - (dc - 35) / 40, 0, 1) * np.clip(0.25 + 1.1 * patch, 0, 1) * (1 - mq * 0.7)
    att["gdens"] = ("POINT", "FLOAT", gd)
    # shrubs (maquis) density
    sd = mq * np.clip((rr - 35) / 15, 0, 1) * (dist > 9) * (dq > 30)
    sd = sd + 0.08 * (1 - earth) * np.clip((rr - 45) / 20, 0, 1) * (dist > 9)
    att["sdens"] = ("POINT", "FLOAT", np.clip(sd, 0, 1) * (rr < 1400))
    ob = make_mesh("terrain", V, F, coll, [mat], None, True, att)
    ob["_arrays"] = 0
    TERR.update(V=V, F=F, gdens=gd, sdens=att["sdens"][2])
    return ob


TERR = {}


# --------------------------------------------------------------------------------------------------------------
def foliage_material():
    m, nt, out = new_mat("maquis")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3.0; nz.inputs["Detail"].default_value = 8
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    vo = nt.nodes.new("ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = 28.0
    nt.links.new(tc.outputs["Object"], vo.inputs["Vector"])
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    c1 = mixrgb(nt, nz.outputs["Fac"], (0.16, 0.20, 0.09, 1), (0.27, 0.30, 0.14, 1))
    c2 = mixrgb(nt, math_node(nt, "MULTIPLY", oi.outputs["Random"], 0.6), c1, (0.30, 0.27, 0.14, 1))
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(c2, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.75
    p.inputs["Subsurface Weight"].default_value = 0.0
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 1.0; bmp.inputs["Distance"].default_value = 0.08
    nt.links.new(vo.outputs["Distance"], bmp.inputs["Height"]); nt.links.new(bmp.outputs["Normal"], p.inputs["Normal"])
    haze(nt, p.outputs[0], out)
    return m


def blob(r, seed, squash=0.65, sub=3, amp=0.22):
    """Lumpy evergreen clump (icosphere + low-frequency noise)."""
    rr = np.random.default_rng(seed)
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                  [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(sub):
        cache = {}; NF = []; VV = list(V)
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = (VV[a] + VV[b]) / 2; VV.append(m / np.linalg.norm(m)); cache[k] = len(VV) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            NF += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        V = np.array(VV); F = np.array(NF)
    d = np.zeros(len(V))
    for oc, a in ((1.2, amp), (2.7, amp * 0.5), (6.0, amp * 0.25)):
        for _ in range(3):
            k = rr.normal(size=3); k /= np.linalg.norm(k)
            d += a * np.sin(V @ k * oc * np.pi + rr.uniform(0, 6.3))
    V = V * (1 + d)[:, None] * r
    V[:, 2] *= squash
    V[:, 2] -= V[:, 2].min() * 0.85
    return V, F


def make_maquis(cols, hidden):
    """Procedural maquis clumps and a few wild-olive / holm-oak-like trees (FOR SHOW, no external asset)."""
    m_f = foliage_material()
    m_b = simple_material("trunk", (0.30, 0.25, 0.20), 0.9, tex="bark_brown_02", tex_scale=2.0, tex_mix=0.7, bump=0.6)
    c = bpy.data.collections.new("maquis"); hidden.children.link(c); cols["maquis"] = c
    for k in range(5):
        V, F = blob(RNG.uniform(0.6, 0.9), 300 + k, squash=RNG.uniform(0.55, 0.75))
        o = make_mesh(f"maquis_{k}", V, F, c, [m_f], None, True)
    c2 = bpy.data.collections.new("trees"); hidden.children.link(c2); cols["trees"] = c2
    for k in range(4):
        mb = MB()
        r = np.random.default_rng(400 + k)
        h = r.uniform(2.2, 3.2)
        lean = r.uniform(-0.3, 0.3, 2)
        top = np.array([lean[0], lean[1], h])
        V, F = limb([np.array([0, 0, -0.2]), top * 0.5 + np.array([0.1, 0, 0]), top], [0.22, 0.16, 0.12], 10)
        mb.add(V, F, 1)
        for j in range(r.integers(9, 14)):
            off = r.normal(0, 1.0, 3) * np.array([1.4, 1.4, 0.55])
            V, F = blob(r.uniform(0.7, 1.25), 500 + k * 10 + j, squash=0.75, sub=2, amp=0.35)
            mb.add(V + top + off + np.array([0, 0, 0.6]), F, 0)
        mb.build(f"tree_{k}", c2, [m_f, m_b])


def import_vegetation(hidden):
    """Poly Haven glTF plants into hidden collections; recentre on their base; dry-grass colour variant."""
    log("vegetation assets")
    cols = {}

    def load(name, coll_name, dry=False):
        g = os.path.join(ASSETS, name, f"{name}_1k.gltf")
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=g)
        new = [o for o in bpy.data.objects if o not in before]
        c = cols.get(coll_name) or bpy.data.collections.new(coll_name)
        if coll_name not in cols:
            hidden.children.link(c); cols[coll_name] = c
        for o in new:
            for uc in list(o.users_collection):
                uc.objects.unlink(o)
            if o.type != "MESH" or "LOD1" in o.name or "LOD2" in o.name or "LOD3" in o.name:
                bpy.data.objects.remove(o, do_unlink=True); continue
            o.parent = None
            me = o.data
            co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
            # apply object rotation/scale from the importer, then recentre
            M = np.array(o.matrix_basis)[:3, :3]
            co = co @ M.T
            co[:, :2] -= co[:, :2].mean(0); co[:, 2] -= co[:, 2].min() + 0.02
            me.vertices.foreach_set("co", co.ravel()); me.update()
            o.matrix_basis = Matrix.Identity(4)
            c.objects.link(o)
            for m in me.materials:
                if m is None or not m.node_tree:
                    continue
                ap_ = os.path.join(ASSETS, name, "textures", f"{name}_alpha_1k.jpg")
                pb = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
                dn = [n for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and "_diff_" in n.image.name]
                if os.path.exists(ap_) and pb:
                    t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = img(ap_, False)
                    if dn and dn[0].inputs["Vector"].links:
                        m.node_tree.links.new(dn[0].inputs["Vector"].links[0].from_socket, t.inputs["Vector"])
                    m.node_tree.links.new(t.outputs["Color"], pb[0].inputs["Alpha"])
            if dry:
                for m in me.materials:
                    if m is None or not m.node_tree:
                        continue
                    for nd in m.node_tree.nodes:
                        if nd.type == "TEX_IMAGE" and nd.image and nd.image.name.endswith("_diff_1k.jpg"):
                            p = os.path.join(ASSETS, name, "textures", f"{name}_dry_diff_1k.jpg")
                            if os.path.exists(p):
                                nd.image = img(p)
    make_maquis(cols, hidden)
    load("grass_medium_01", "grass", dry=True)
    load("grass_medium_02", "grass", dry=True)
    load("shrub_02", "shrubs")
    load("wild_rooibos_bush", "shrubs")
    load("shrub_04", "groundplants")
    # drop the tiniest grass pieces (they only add instance count)
    for o in list(cols["grass"].objects):
        if max(o.dimensions) < 0.12:
            bpy.data.objects.remove(o, do_unlink=True)
    # tone the shrubs towards Mediterranean maquis (darker, olive) (FOR SHOW)
    for o in list(cols["maquis"].objects):          # procedural clumps join the shrub pool
        cols["shrubs"].objects.link(o)
    for o in cols["shrubs"].objects:
        if o.name.startswith("maquis"):
            continue
        for m in o.data.materials:
            if m and m.node_tree:
                nt = m.node_tree
                pb = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]
                for p in pb:
                    lk = p.inputs["Base Color"].links
                    if lk:
                        src = lk[0].from_socket
                        h = nt.nodes.new("ShaderNodeHueSaturation")
                        h.inputs["Hue"].default_value = 0.5; h.inputs["Saturation"].default_value = 0.9
                        h.inputs["Value"].default_value = 0.7
                        nt.links.new(src, h.inputs["Color"]); nt.links.new(h.outputs[0], p.inputs["Base Color"])
    return cols


def expected_count(V, F, a):
    P = V[F]
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    return float((area * a[F].mean(1)).sum())


MAX_INSTANCES = 3.0e6


def scatter(target, coll, attr_name, density, scale=(0.8, 1.3), seed=0, name="scatter", align=0.15):
    V, F, a = TERR["V"], TERR["F"], TERR[attr_name]
    keep = a[F].max(1) > 1e-4
    F = F[keep]
    used = np.unique(F)
    remap = np.full(len(V), -1); remap[used] = np.arange(len(used))
    V = V[used]; a = a[used]; F = remap[F]
    n_exp = expected_count(V, F, a) * density
    log(f"scatter {name}: {len(F):,} faces, ~{n_exp:,.0f} instances")
    if n_exp > MAX_INSTANCES:
        raise SystemExit(f"{name}: {n_exp:.0f} instances expected, over the cap {MAX_INSTANCES:.0f}")
    target = make_mesh(name + "_base", V, F, SC.collection, [], None, False, {attr_name: ("POINT", "FLOAT", a)})
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    dist = N.new("GeometryNodeDistributePointsOnFaces"); dist.distribute_method = "RANDOM"
    dist.inputs["Seed"].default_value = seed
    na = N.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; na.inputs["Name"].default_value = attr_name
    ng.links.new(gi.outputs[0], dist.inputs["Mesh"])
    mul = N.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = density
    ng.links.new(na.outputs[0], mul.inputs[0])
    ng.links.new(mul.outputs[0], [i for i in dist.inputs if i.name == "Density"][0])   # RANDOM mode: density field
    ci = N.new("GeometryNodeCollectionInfo"); ci.inputs["Collection"].default_value = coll
    ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    ng.links.new(dist.outputs["Points"], iop.inputs["Points"])
    ng.links.new(ci.outputs[0], iop.inputs["Instance"])
    iop.inputs["Pick Instance"].default_value = True
    ri = N.new("FunctionNodeRandomValue"); ri.data_type = "INT"
    ri.inputs["Min"].default_value = 0; ri.inputs["Max"].default_value = 1000
    ri.inputs["Seed"].default_value = seed + 1
    ng.links.new(ri.outputs["Value"], iop.inputs["Instance Index"])
    rv = N.new("FunctionNodeRandomValue"); rv.data_type = "FLOAT_VECTOR"
    rv.inputs["Min"].default_value = (-align, -align, 0); rv.inputs["Max"].default_value = (align, align, 6.283)
    rv.inputs["Seed"].default_value = seed + 2
    ng.links.new(rv.outputs["Value"], iop.inputs["Rotation"])
    rs = N.new("FunctionNodeRandomValue"); rs.data_type = "FLOAT"
    rs.inputs["Min"].default_value = scale[0]; rs.inputs["Max"].default_value = scale[1]
    rs.inputs["Seed"].default_value = seed + 3
    ng.links.new(rs.outputs["Value"], iop.inputs["Scale"])
    ng.links.new(iop.outputs[0], go.inputs[0])
    mod = target.modifiers.new(name, "NODES"); mod.node_group = ng   # outputs the instances only
    return target


def build_neighbours(coll, mat):
    """Neighbouring nuraghi at their real positions (Nurnet's data), height by MR_P10 progress (render_v2)."""
    for k, cn in enumerate(D["cones"]):
        cx, cy, z, r0, r1, h = cn[:6]
        nseg = 40
        a = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
        V = np.r_[np.c_[cx + r0 * np.cos(a), cy + r0 * np.sin(a), np.full(nseg, z)],
                  np.c_[cx + r1 * np.cos(a), cy + r1 * np.sin(a), np.full(nseg, z + h)], [[cx, cy, z + h]]]
        i = np.arange(nseg); j = (i + 1) % nseg
        F = np.r_[np.stack([i, j, nseg + j], 1), np.stack([i, nseg + j, nseg + i], 1),
                  np.stack([nseg + i, nseg + j, np.full(nseg, 2 * nseg)], 1)]
        make_mesh(f"neighbour_{k}", V, F, coll, [mat], None, False, {"bvar": ("POINT", "FLOAT_COLOR", np.ones((len(V), 4)))})


# --------------------------------------------------------------------------------------------------------------
def setup_world_light_camera():
    log("world")
    w = bpy.data.worlds.new("sky"); SC.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    sky = nt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(A.sun_el)
    sky.sun_rotation = math.radians(A.sun_az)
    sky.altitude = 400.0
    sky.air_density = 1.0; sky.aerosol_density = 2.4; sky.ozone_density = 1.0
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs["Strength"].default_value = 0.16
    nt.links.new(sky.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs["Surface"])
    # sun lamp, warm late-afternoon
    ld = bpy.data.lights.new("sun", "SUN")
    ld.energy = 4.6; ld.angle = math.radians(0.6)
    ld.color = (1.0, 0.74, 0.50)
    lo = bpy.data.objects.new("sun", ld); SC.collection.objects.link(lo)
    az, el = math.radians(A.sun_az), math.radians(A.sun_el)
    to_sun = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    lo.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()
    # camera
    cd = bpy.data.cameras.new("cam"); cd.lens = A.lens; cd.sensor_width = 36.0
    cd.clip_start = 0.1; cd.clip_end = 8000
    co = bpy.data.objects.new("cam", cd); SC.collection.objects.link(co); SC.camera = co
    co.location = Vector(CAM)
    co.rotation_euler = (Vector(TGT) - Vector(CAM)).to_track_quat("-Z", "Y").to_euler()
    if A.fstop > 0:
        cd.dof.use_dof = True; cd.dof.aperture_fstop = A.fstop
        cd.dof.focus_distance = float(np.linalg.norm(TGT - CAM))


def render_settings():
    r = SC.render
    r.engine = "CYCLES"
    SC.cycles.device = "CPU"
    SC.cycles.samples = A.samples
    SC.cycles.use_adaptive_sampling = True
    SC.cycles.adaptive_threshold = 0.02
    SC.cycles.use_denoising = True
    try:
        SC.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    SC.cycles.max_bounces = 6; SC.cycles.diffuse_bounces = 3; SC.cycles.glossy_bounces = 2
    SC.cycles.transparent_max_bounces = 8; SC.cycles.transmission_bounces = 2
    SC.cycles.caustics_reflective = False; SC.cycles.caustics_refractive = False
    SC.cycles.blur_glossy = 1.0
    r.resolution_x, r.resolution_y = A.w, A.h
    r.resolution_percentage = 100
    r.use_persistent_data = False
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.filepath = A.out
    vs = SC.view_settings
    try:
        vs.view_transform = "AgX"
        for lk in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - Base Contrast", "None"):
            try:
                vs.look = lk; break
            except Exception:
                continue
    except Exception:
        pass
    vs.exposure = 0.0



# ==============================================================================================================
# v3: per-frame assembly
TAY = D["ter_ay"]


def ground(x, y):
    """Bilinear height of the terrain mesh (x and y axes may differ)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ix = np.clip(np.searchsorted(TAX, x) - 1, 0, len(TAX) - 2)
    iy = np.clip(np.searchsorted(TAY, y) - 1, 0, len(TAY) - 2)
    fx = np.clip((x - TAX[ix]) / (TAX[ix + 1] - TAX[ix]), 0, 1)
    fy = np.clip((y - TAY[iy]) / (TAY[iy + 1] - TAY[iy]), 0, 1)
    z00 = TZ[iy, ix]; z01 = TZ[iy, ix + 1]; z10 = TZ[iy + 1, ix]; z11 = TZ[iy + 1, ix + 1]
    return (z00 * (1 - fx) + z01 * fx) * (1 - fy) + (z10 * (1 - fx) + z11 * fx) * fy


RAMP = None          # methods lift_ramp: (x0, L, h, half_width)


def support(x, y):
    """Ground, or the top of the (methods) earth ramp where there is one."""
    z = ground(x, y)
    if RAMP is not None:
        x0, L, h, hw = RAMP
        x = np.asarray(x, float); y = np.asarray(y, float)
        zr = 0.05 + 0.95 * h * (1 - (x - x0) / (0.95 * L))
        on = (x >= x0 - 0.3) & (x <= x0 + 0.95 * L) & (np.abs(y) <= hw)
        z = np.where(on, np.maximum(z, zr), z)
    return z


def polyline_dist(P, pts):
    d = np.full(len(P), 1e9)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a; L2 = max(float(ab @ ab), 1e-9)
        t = np.clip(((P - a) @ ab) / L2, 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (a[None] + t[:, None] * ab[None]), axis=1))
    return d


def build_terrain_v3(coll, mat):
    log("terrain")
    nx, ny = len(TAX), len(TAY)
    XX, YY = np.meshgrid(TAX, TAY)
    V = np.c_[XX.ravel(), YY.ravel(), TZ.ravel()]
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
    a = (j * nx + i).ravel(); b = a + 1; c = a + nx; d = c + 1
    F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    x, y = V[:, 0], V[:, 1]
    P = np.c_[x, y]
    rr = np.hypot(x, y)
    # grass tufts near the cameras of this chunk (low cameras only; far ground is texture)
    # one layout for the whole segment (identical in every chunk, so no popping between chunks): low cameras only
    cams = CAMS[:, 3:6]
    low = cams[cams[:, 2] - ground(cams[:, 0], cams[:, 1]) < 15]
    if len(low) > 160:
        low = low[np.linspace(0, len(low) - 1, 160).astype(int)]
    dc = np.full(len(V), 1e9)
    for cpos in low:
        dc = np.minimum(dc, np.hypot(x - cpos[0], y - cpos[1]))
    near = np.clip(1 - (dc - 35) / 40, 0, 1)
    if SEG == "M":
        earth = np.clip(1 - (np.abs(y) - 2.0) / 2.0, 0, 1) * np.clip(1 - (np.abs(x + 2) - 14) / 4, 0, 1)
        earth = np.maximum(earth, np.clip(1 - (rr - 9) / 4, 0, 1) * (x > 0) * 0.9)
        mq = smooth_field(x, y, 11)
        mq = np.clip((mq - 0.45) * 2.6, 0, 1) * np.clip((rr - 30) / 20, 0, 1)
        sd = np.clip(mq + 0.06 * np.clip((rr - 30) / 20, 0, 1), 0, 1) * (rr < 230)
    else:
        site_r = INFO["site_r"]
        u = np.array(INFO["u"]); q = np.array(INFO["q"]); yard = np.array(INFO["yard"])
        earth = np.clip(1 - (rr - (site_r + 4)) / 10, 0, 1)
        p0 = q - u * 6; p1 = yard + u * 2
        dist = polyline_dist(P, np.array([p0, p1]))
        earth = np.maximum(earth, np.clip(1 - (dist - 3.5) / 3.0, 0, 1))
        dq = np.hypot(x - q[0], y - q[1])
        earth = np.maximum(earth, np.clip(1 - (dq - 16) / 8, 0, 1))
        dy_ = np.hypot(x - yard[0] - u[0] * 4, y - yard[1] - u[1] * 4)
        earth = np.maximum(earth, np.clip(1 - (dy_ - 12) / 6, 0, 1))
        mq = smooth_field(x, y, 11)
        mq = np.clip((mq - 0.42) * 2.6, 0, 1) * (1 - earth) * np.clip((rr - 40) / 40, 0, 1)
        dwalk = polyline_dist(P, ST["walk_path"])
        sd = mq * np.clip((rr - 35) / 15, 0, 1) * (dist > 16) * (dq > 30) * (dwalk > 10)
        sd = sd + 0.08 * (1 - earth) * np.clip((rr - 45) / 20, 0, 1) * (dist > 16) * (dwalk > 10)
        sd = np.clip(sd, 0, 1) * (rr < 1400)
        if FS is not None:                       # FOR SHOW layout: paths; keep shrubs/grass off huts, fields, walls
            nogr = np.ones(len(V))
            for pts in FS["paths"]:
                dp = polyline_dist(P, pts)
                earth = np.maximum(earth, np.clip(1 - (dp - 0.7) / 1.2, 0, 1) * 0.85)
                sd = sd * (dp > 4)
            for i_, vc in enumerate(VILL["centres"]):
                dv = np.hypot(x - vc[0], y - vc[1])
                sd = sd * (dv > (110 if i_ == 0 else 60))
                earth = np.maximum(earth, np.clip(1 - (dv - 20) / 10, 0, 1) * 0.55)
            for fc, (fw, fh), rot in FS["fields"]:
                df = np.hypot(x - fc[0], y - fc[1])
                nogr = nogr * (df > max(fw, fh) * 0.62)
            for fc in FS["flocks"]:
                sd = sd * (np.hypot(x - fc[0], y - fc[1]) > 16)
            sd = sd * (np.abs(np.hypot(x - FS["cen"][0], y - FS["cen"][1]) - FS["R_out"]) > 5)
    patch = smooth_field(x, y, 5, scales=(3, 7, 15, 30))
    gd = np.clip((1 - earth) + 0.10 * earth * (rr > 25), 0, 1) * near * np.clip(0.25 + 1.1 * patch, 0, 1) * (1 - mq * 0.7)
    if SEG != "M" and FS is not None:
        gd = gd * nogr
    att = {"earth": ("POINT", "FLOAT", earth), "mq": ("POINT", "FLOAT", mq), "gdens": ("POINT", "FLOAT", gd),
           "sdens": ("POINT", "FLOAT", sd)}
    ob = make_mesh("terrain", V, F, coll, [mat], None, True, att)
    TERR.update(V=V, F=F, gdens=gd, sdens=sd)
    return ob


# --------------------------------------------------------------------------------------------------------------
# tower: every block's rough-stone geometry, built once (cached), shown by its placement time
def tower_geometry():
    cache = os.path.join(DATA, "tower_geom.npz")
    if os.path.exists(cache):
        g = np.load(cache)
        return {k: g[k] for k in g}
    log("tower geometry (first run, cached)")
    r = np.random.default_rng(7)
    xyz, ldh, ang = ST["blk_xyz"], ST["blk_ldh"], ST["blk_ang"]
    n = len(xyz)
    tint = r.uniform(0.78, 1.12, n)
    var = np.c_[tint * r.uniform(0.97, 1.03, n), tint * r.uniform(0.97, 1.03, n), tint * r.uniform(0.95, 1.03, n)]
    Rm = np.stack([rz(a + r.normal(0, 0.03)) @ rx(r.normal(0, 0.035)) @ ry(r.normal(0, 0.035)) for a in ang])
    S = ldh * np.c_[r.uniform(0.90, 0.99, n), r.uniform(0.9, 1.0, n), r.uniform(0.9, 1.06, n)]
    C = xyz.copy()
    for t in INFO["towers"]:
        m = ST["blk_tower"] == t["tid"]
        d = C[m, :2] - np.array([t["cx"], t["cy"]])
        rr_ = np.linalg.norm(d, axis=1, keepdims=True)
        C[m, :2] += d / np.maximum(rr_, 1e-6) * r.normal(0, 0.04, (m.sum(), 1))
    C[:, 2] += r.normal(0, 0.015, n)
    tid = r.integers(len(ROCKS), size=n)
    flip = np.c_[r.choice([-1, 1], n), r.choice([-1, 1], n), np.ones(n)]
    T = np.stack(ROCKS)[tid] * flip[:, None, :]
    V = np.einsum("nij,nkj->nki", Rm, T * S[:, None, :]) + C[:, None, :]
    fl = np.prod(flip, 1) < 0
    # small wedge stones in the outer joints (FOR SHOW), one per outer block at most
    Vw = np.zeros_like(V, dtype=np.float32); hw = np.zeros(n, bool); fw = np.zeros(n, bool); varw = np.ones((n, 3))
    tw_ = {t["tid"]: t for t in INFO["towers"]}
    for i in range(n):
        t = tw_[int(ST["blk_tower"][i])]
        zb = xyz[i, 2]
        ro = t["R0"] + (t["R1"] - t["R0"]) * zb / t["H"]
        dxy = xyz[i, :2] - np.array([t["cx"], t["cy"]]); rad = np.linalg.norm(dxy)
        if rad < ro - 0.6 or r.random() < 0.35:
            continue
        th = math.atan2(dxy[1], dxy[0]) + (ldh[i, 0] / 2) / max(rad, 0.5) * r.choice([-1, 1])
        rr_ = ro - 0.12
        cw = np.array([t["cx"] + rr_ * math.cos(th), t["cy"] + rr_ * math.sin(th), zb + r.uniform(-0.15, 0.15)])
        sw = np.array([r.uniform(0.12, 0.25), r.uniform(0.2, 0.3), r.uniform(0.08, 0.2)])
        Tw = ROCKS[r.integers(len(ROCKS))]
        Vw[i] = (Tw * sw[None]) @ rz(th + r.normal(0, 0.4)).T + cw[None]
        hw[i] = True; varw[i] = r.uniform(0.7, 1.0)
    g = dict(V=V.astype(np.float32), flip=fl, var=var.astype(np.float32), Vw=Vw, hw=hw, varw=varw.astype(np.float32))
    np.savez(cache, **g)
    return g


class Tower:
    def __init__(self, coll, mat, mat_core):
        self.g = tower_geometry()
        self.coll, self.mat, self.mat_core = coll, mat, mat_core
        tp = ST["blk_tp"]
        key = ST["blk_tower"] * 1000 + ST["blk_course"]
        self.groups = []
        for k in np.unique(key):
            idx = np.where(key == k)[0]
            idx = idx[np.argsort(tp[idx], kind="stable")]
            self.groups.append(dict(idx=idx, tp=tp[idx], full=None))
        self.F0 = ROCK_F; self.F1 = ROCK_F[:, ::-1].copy()
        self.nv = self.g["V"].shape[1]
        # rubble core rings (model's core per course), shown when the course is complete
        V, Tt, td = ST["core_V"].copy(), ST["core_T"], ST["core_td"]
        V[:, 2] -= 0.04
        self.core = []
        tri_td = td[Tt[:, 0]]
        for val in np.unique(tri_td):
            tt = Tt[tri_td == val]
            used = np.unique(tt); remap = np.full(len(V), -1); remap[used] = np.arange(len(used))
            ob = make_mesh(f"core_{len(self.core)}", V[used], remap[tt], coll, [mat_core], None, False)
            ob.hide_render = True
            self.core.append((float(val), ob))

    def mesh(self, name, idx, coll=None):
        g = self.g; nv = self.nv
        n = len(idx)
        V = g["V"][idx].reshape(-1, 3)
        F = np.where(g["flip"][idx][:, None, None], self.F1[None], self.F0[None]) + (np.arange(n) * nv)[:, None, None]
        var = np.repeat(g["var"][idx], nv, 0)
        w = idx[g["hw"][idx]]
        if len(w):
            V = np.vstack([V, g["Vw"][w].reshape(-1, 3)])
            F = np.concatenate([F.reshape(-1, 3), (self.F0[None] + (n * nv + np.arange(len(w)) * nv)[:, None, None]).reshape(-1, 3)])
            var = np.vstack([var, np.repeat(g["varw"][w], nv, 0)])
        mb_attrs = {"bvar": ("POINT", "FLOAT_COLOR", np.c_[var, np.ones(len(var))])}
        return make_mesh(name, V, F.reshape(-1, 3), coll or self.coll, [self.mat], None, True, mb_attrs)

    def prepare(self, t_max):
        """Create (hidden) every course object that is complete at some frame of this chunk."""
        for gi, g in enumerate(self.groups):
            if g["tp"][-1] <= t_max and g["full"] is None:
                g["full"] = self.mesh(f"course_{gi}", g["idx"])
                g["full"].hide_render = True

    def update(self, t, parts):
        part = []
        for gi, g in enumerate(self.groups):
            k = int(np.searchsorted(g["tp"], t, side="right"))
            full = k >= len(g["idx"])
            if full and g["full"] is None:
                g["full"] = self.mesh(f"course_{gi}", g["idx"])
            if g["full"] is not None and g["full"].hide_render == full:
                g["full"].hide_render = not full
            if 0 < k < len(g["idx"]):
                part.append(g["idx"][:k])
        if part:
            parts["partial"] = self.mesh("partial", np.concatenate(part), SCRATCH)
        for td, ob in self.core:
            vis = td <= t
            if ob.hide_render == vis:
                ob.hide_render = not vis


# --------------------------------------------------------------------------------------------------------------
def stable_rocks(mb, C, R, S, var, mat=0):
    """Rough stones whose shape stays the same from frame to frame (template from the block's size, and from its
    position when several boxes share a size)."""
    keys = [tuple(np.round(s * 200).astype(int)) for s in S]
    cnt = {}
    for k in keys:
        cnt[k] = cnt.get(k, 0) + 1
    for i in range(len(C)):
        k = keys[i] if cnt[keys[i]] == 1 else keys[i] + tuple(np.round(C[i] * 2).astype(int))
        h = abs(hash(k))
        T = ROCKS[h % len(ROCKS)]
        flip = np.array([1 if (h >> 5) & 1 else -1, 1 if (h >> 6) & 1 else -1, 1.0])
        V = (T * flip[None] * S[i][None]) @ R[i].T + C[i][None]
        F = ROCK_F if np.prod(flip) > 0 else ROCK_F[:, ::-1]
        mb.add(V, F, mat, bvar=np.broadcast_to(var[i], (3,)))


ROLE_ID = {"quarry": 0, "haul": 1, "yard": 2, "setting": 3, "idle": 4, "methods": 5}
CLOTH_V2 = [(0.55, 0.45, 0.32), (0.72, 0.66, 0.52), (0.45, 0.36, 0.26), (0.62, 0.52, 0.38), (0.50, 0.42, 0.36),
            (0.66, 0.58, 0.46), (0.40, 0.33, 0.27)]


def build_frame(fr, M, coll, parts):
    """All per-frame geometry except the tower: moving/loose stones, timber, ropes, people, neighbours, specials."""
    global OX_PHASE, RAMP
    C, R, S, kind, col = fr["box_C"], fr["box_R"], fr["box_S"], fr["box_kind"], fr["box_col"]
    ph = str(fr["ph"])
    mbw, mbr, mbs, mbp = MB(), MB(), MB(), MB()
    if SEG == "M":
        if ph == "lift_ramp":
            if "ramp" not in M:
                M["ramp"] = build_ramp_wedge(coll, M)
            RAMP = M["ramp_dims"]
        else:
            RAMP = None
        for ob in M.get("ramp", []):
            ob.hide_render = ph != "lift_ramp"
    wood_c = np.array([0.4, 0.3, 0.2]); rope_c = np.array([0.6, 0.5, 0.35])
    ref = 0.36 if SEG == "M" else 0.75
    sel = []
    for i in range(len(C)):
        k = kind[i]
        if k in ("earth", "ox"):
            continue
        if SEG == "M" and ph == "haul_oxen" and k == "wood" and C[i][2] > 0.5:
            continue                                    # yoke and pole redrawn below to fit the oxen
        if k in ("wood", "rope"):
            ax_ = int(np.argmax(S[i])); L = S[i][ax_]; w = float(np.max(np.delete(S[i], ax_)))
            axv = R[i][:, ax_]
            p0 = C[i] - axv * L / 2; p1 = C[i] + axv * L / 2
            if k == "rope":
                mid = (p0 + p1) / 2 - np.array([0, 0, 0.06 * L / 3])
                V, F = limb([p0, mid, p1], [0.016, 0.016, 0.016], 6)
                mbr.add(V, F, 0, cloth=rope_c)
            elif L > 4 * w:
                V, F = limb([p0, p1], [w * 0.55, w * 0.45], 8)
                mbw.add(V, F, 0, cloth=wood_c)
            else:
                T = np.clip(ROCKS[0] / np.abs(ROCKS[0]).max(0) * 0.5, -0.5, 0.5)
                V = (T * S[i][None]) @ R[i].T + C[i][None]
                mbw.add(V, ROCK_F, 0, cloth=wood_c)
        else:
            sel.append(i)
    if sel:
        sel = np.array(sel)
        var = np.clip(col[sel].mean(1) / ref, 0.7, 1.12)
        var = np.where(kind[sel] == "maul", 0.8, var)
        stable_rocks(mbs, C[sel], R[sel], S[sel], np.repeat(var[:, None], 3, 1))
    # people
    feet, role = fr["ppl_feet"], fr["ppl_role"]
    for i in range(len(feet)):
        f = feet[i].copy()
        if SEG == "M":
            f[2] = max(f[2], float(support(f[0], f[1])))
        elif role[i] != "setting":
            f[2] = float(ground(f[0], f[1]))
        seed = abs(hash((tuple(np.round(fr["ppl_cloth"][i] * 100).astype(int)),
                         tuple(np.round(fr["ppl_skin"][i] * 100).astype(int)),
                         ROLE_ID.get(str(role[i]), 9)))) % 100000
        person(mbp, f, float(fr["ppl_yaw"][i]), float(fr["ppl_lean"][i]), float(fr["ppl_stride"][i]),
               float(fr["ppl_reach"][i]), seed=seed, kneel=float(fr["ppl_kneel"][i]))
    # methods specials
    if SEG == "M":
        f_ = float(fr["t"])
        if ph == "haul_oxen":
            x = -8 + 12 * f_
            OX_PHASE = x * 2.2
            mbo = MB()
            for k_, oy in enumerate((0.7, -0.7)):
                ox(mbo, (x + 4.2, oy), 0.0, 50 + k_, np.array([0.38, 0.21, 0.12]) if k_ == 0 else np.array([0.31, 0.21, 0.14]))
            parts["oxen"] = mbo.build("oxen", SCRATCH, [M["hide"], M["horn"]])
            yx = x + 4.2 + 0.9
            V, F = limb([np.array([yx, 1.05, 1.30]), np.array([yx, 0, 1.35]), np.array([yx, -1.05, 1.30])], [0.06, 0.07, 0.06], 10)
            mbw.add(V, F, 0, cloth=wood_c)
            for oy in (0.7, -0.7):
                for s2 in (1, -1):
                    V, F = limb([np.array([yx, oy + 0.2 * s2, 1.30]), np.array([yx - 0.02, oy + 0.16 * s2, 0.92])], [0.018, 0.018], 6)
                    mbw.add(V, F, 0, cloth=wood_c)
            V, F = limb([np.array([yx, 0, 1.28]), np.array([x + 0.8, 0, 0.30])], [0.055, 0.06], 10)
            mbw.add(V, F, 0, cloth=wood_c)
        for row in fr["inst"]:                                  # pulley wheel (v2: CYL instance)
            c0 = row[:3] + np.array([0, 0.12, 0.12])
            ex, ez = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
            V, F = loft([(c0 - np.array([0, 0.07, 0]), ex, ez, 0.3, 0.3), (c0 + np.array([0, 0.07, 0]), ex, ez, 0.3, 0.3)], 20)
            mbw.add(V, F, 0, cloth=wood_c)
            V, F = limb([c0 - np.array([0, 0.16, 0]), c0 + np.array([0, 0.16, 0])], [0.04, 0.04], 8)   # axle
            mbw.add(V, F, 0, cloth=wood_c)
    # neighbouring nuraghi (Nurnet positions; height by MR_P10 progress, from v2's frame)
    mbn = MB()
    for k_, cn in enumerate(fr["cones"]):
        cx, cy, z, r0, r1, h = cn[:6]
        nseg = 40
        a = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
        V = np.r_[np.c_[cx + r0 * np.cos(a), cy + r0 * np.sin(a), np.full(nseg, z)],
                  np.c_[cx + r1 * np.cos(a), cy + r1 * np.sin(a), np.full(nseg, z + h)], [[cx, cy, z + h]]]
        i_ = np.arange(nseg); j_ = (i_ + 1) % nseg
        F = np.r_[np.stack([i_, j_, nseg + j_], 1), np.stack([i_, nseg + j_, nseg + i_], 1),
                  np.stack([nseg + i_, nseg + j_, np.full(nseg, 2 * nseg)], 1)]
        mbn.add(V, F, 0, bvar=np.ones(3))
    for nm, mb_, mats in (("neighbours", mbn, [M["far"]]), ("timber", mbw, [M["wood"]]), ("ropes", mbr, [M["rope"]]),
                          ("stones", mbs, [M["stone"]]), ("people", mbp, M["people"])):
        if mb_.V:
            parts[nm] = mb_.build(nm, SCRATCH, mats)


def build_ramp_wedge(coll, M):
    """Methods 'lift_ramp' (HYPOTHESIS in v2's tag): earth wedge with the slope v2's vignette uses (1:5), revetted
    sides; top surface where v2's sledge runs. FOR SHOW geometry."""
    global RAMP
    h = 8 * 0.5
    ro = 6.0 * (1 - 0.18 * h / 14) - 0.4
    L = h / 0.2
    x0 = ro + 0.4
    hw = 1.5
    RAMP = (x0, L, h, hw); M["ramp_dims"] = RAMP
    batter = 0.6
    xs = np.linspace(x0 - 0.3, x0 + 0.95 * L + 0.6, 50)
    V = []
    nW = 16
    for x in xs:
        zt = max(0.0, float(0.05 + 0.95 * h * (1 - (min(max(x, x0), x0 + 0.95 * L) - x0) / (0.95 * L))))
        if x > x0 + 0.95 * L:
            zt = 0.0
        half = hw + batter * zt
        ws = np.concatenate([np.linspace(-half - 0.2, -hw, nW // 2), np.linspace(hw, half + 0.2, nW // 2)])
        for w in ws:
            z = zt if abs(w) <= hw + 1e-6 else zt - (abs(w) - hw) / batter
            V.append([x, w, max(z, -0.05)])
    V = np.array(V)
    F = []
    for i in range(len(xs) - 1):
        for j in range(nW - 1):
            a0 = i * nW + j; b0 = a0 + 1; c0 = a0 + nW + 1; d0 = a0 + nW
            F.append([a0, c0, d0]); F.append([a0, b0, c0])
    ob = make_mesh("ramp", V, np.array(F), coll, [M["ter"]], None, True,
                   {"earth": ("POINT", "FLOAT", np.ones(len(V))), "mq": ("POINT", "FLOAT", np.zeros(len(V)))})
    r = np.random.default_rng(12)
    mbs = MB()
    for k in range(220):
        x = r.uniform(x0, x0 + 0.95 * L)
        zt = 0.05 + 0.95 * h * (1 - (x - x0) / (0.95 * L))
        if zt < 0.2:
            continue
        z = r.uniform(0, 1) ** 0.7 * zt
        sd = r.choice([-1, 1])
        w = hw + batter * (zt - z) + 0.04
        sz = r.uniform(0.2, 0.42, 3); sz[2] *= 0.7
        stable_rocks(mbs, np.array([[x, w * sd, z]]), (rz(r.uniform(0, 6.3)) @ rx(-0.3 * sd))[None], sz[None],
                     np.full((1, 3), r.uniform(0.65, 0.95)))
    o2 = mbs.build("ramp_rubble", coll, [M["stone"]])
    return [ob, o2]


DYN_NAMES = ("partial", "neighbours", "timber", "ropes", "stones", "people", "oxen")
SCRATCH = None


def swap_meshes(placeholders, parts):
    """Give each fixed placeholder object this frame's mesh (or an empty one): no objects are added or removed
    per frame, so the scatter modifiers are not re-evaluated."""
    for nm, ph_ob in placeholders.items():
        old = ph_ob.data
        if nm in parts:
            src = parts[nm]
            ph_ob.data = src.data
            bpy.data.objects.remove(src, do_unlink=True)
        else:
            ph_ob.data = bpy.data.meshes.new(nm + "_empty")
        if old is not None and old.users == 0:
            bpy.data.meshes.remove(old)


def set_camera(co, c, e, fov):
    co.location = Vector(e)
    co.rotation_euler = (Vector(c) - Vector(e)).to_track_quat("-Z", "Y").to_euler()
    co.data.sensor_fit = "VERTICAL"
    co.data.angle_y = math.radians(fov)


# ==============================================================================================================
# FOR SHOW, not simulated (added on request): curtain wall / courtyard of the complex nuraghe, a low outer wall
# with turrets, v2's villages (huts, enclosures, pens, animals, plots, people, smoke) in dry stone and thatch, and
# a lived-in landscape (paths, fields with stone boundaries, grazing flocks with shepherds). Static, finished, the
# same in every frame. Fixed random seeds.
FS = None
VILL = None


def thatch_material():
    m, nt, out = new_mat("thatch")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 1.5; nz.inputs["Detail"].default_value = 6
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    wv = nt.nodes.new("ShaderNodeTexWave"); wv.inputs["Scale"].default_value = 14.0; wv.inputs["Distortion"].default_value = 6.0
    wv.wave_type = "BANDS"; wv.bands_direction = "Z"
    nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
    c = mixrgb(nt, nz.outputs["Fac"], (0.42, 0.33, 0.19, 1), (0.60, 0.50, 0.31, 1))
    c = mixrgb(nt, math_node(nt, "MULTIPLY", wv.outputs["Fac"], 0.35), c, (0.30, 0.24, 0.15, 1))
    p = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(c, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.95
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.8; bmp.inputs["Distance"].default_value = 0.05
    nt.links.new(wv.outputs["Fac"], bmp.inputs["Height"]); nt.links.new(bmp.outputs["Normal"], p.inputs["Normal"])
    haze(nt, p.outputs[0], out)
    return m


def smoke_material():
    m, nt, out = new_mat("smoke")
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (*lin((0.80, 0.80, 0.78)), 1)
    p.inputs["Roughness"].default_value = 1.0
    p.inputs["Alpha"].default_value = 0.22
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return m


def crop_material():
    m = simple_material("crop", (1, 1, 1), 0.95, tex="withered_grass", tex_scale=0.6, attr_col="cloth", tex_mix=0.7, bump=0.4)
    return m


def ring_stones(mb, cx, cy, r_out, depth, height, a0, a1, ch=0.5, slen=0.75, gaps=(), clip=None, base=None,
                batter=0.0, var_seed=0):
    """Dry-stone face: courses of rough stones on an arc (outer radius r_out, stone depth `depth`).
    gaps: (angle, half-width m, top z) openings; clip(x, y, z) -> True to skip a stone."""
    r = np.random.default_rng(var_seed)
    nc = max(1, int(round(height / ch)))
    for k in range(nc):
        zc = (k + 0.5) * height / nc
        rr_ = r_out - batter * zc - depth / 2
        n = max(3, int(abs(a1 - a0) * rr_ / slen))
        a = a0 + (np.arange(n) + 0.5 + 0.5 * (k % 2)) * (a1 - a0) / n
        a = a[(a - a0) * np.sign(a1 - a0) < abs(a1 - a0)]
        x = cx + rr_ * np.cos(a); y = cy + rr_ * np.sin(a)
        keep = np.ones(len(a), bool)
        for (ga, gw, gz) in gaps:
            da = (a - ga + np.pi) % (2 * np.pi) - np.pi
            keep &= ~((np.abs(da) * rr_ < gw + slen * 0.4) & (zc < gz))
        gz0 = ground(x, y) if base is None else np.full(len(a), base)
        z = gz0 + zc
        if clip is not None:
            keep &= ~clip(x, y, z)
        if not keep.any():
            continue
        a, x, y, z = a[keep], x[keep], y[keep], z[keep]
        m_ = len(a)
        S = np.c_[np.full(m_, abs(a1 - a0) * rr_ / n * 0.97) * r.uniform(0.85, 1.05, m_), np.full(m_, depth) * r.uniform(0.85, 1.0, m_),
                  np.full(m_, height / nc * 0.95) * r.uniform(0.85, 1.05, m_)]
        Rm = np.stack([rz(aa + np.pi / 2 + r.normal(0, 0.04)) @ rx(r.normal(0, 0.03)) for aa in a])
        stable_rocks(mb, np.c_[x, y, z], Rm, S, np.repeat(r.uniform(0.75, 1.08, (m_, 1)), 3, 1))


def cone_mesh(cx, cy, z0, r0, h, n=28, sag=0.06):
    V = []
    rings = 7
    for i in range(rings):
        f = i / (rings - 1)
        rad = r0 * (1 - f)
        zz = z0 + h * f - sag * h * math.sin(math.pi * f)
        for j in range(n):
            a = 2 * math.pi * j / n
            V.append([cx + rad * math.cos(a), cy + rad * math.sin(a), zz])
    V = np.array(V)
    F = []
    for i in range(rings - 1):
        for j in range(n):
            a0 = i * n + j; b0 = i * n + (j + 1) % n; c0 = (i + 1) * n + (j + 1) % n; d0 = (i + 1) * n + j
            F.append([a0, b0, c0]); F.append([a0, c0, d0])
    # underside of the eave
    ci = len(V); V = np.vstack([V, [[cx, cy, z0 + 0.02]]])
    for j in range(n):
        F.append([ci, (j + 1) % n, j])
    return V, np.array(F)


def animal(mb, x, y, yaw, L, Wd, Hh, col, head, graze=0.0, seed=0):
    """Rounded grazing animal from v2's box sizes (sheep, goat, cattle, dog). FOR SHOW."""
    z = float(ground(x, y)); W_ = rz(yaw)
    c = np.array([x, y, z + Hh * 0.62])
    colL = lin(col)
    V, F = ellipsoid(c, W_, [L * 0.55, Wd * 0.58, Hh * 0.33], 12, 8); mb.add(V, F, 0, cloth=colL)
    hz = z + Hh * (0.85 - 0.45 * graze)
    hc = c + W_ @ np.array([0.58 * L, 0, 0]); hc[2] = hz
    V, F = limb([c + W_ @ np.array([0.4 * L, 0, 0.05 * Hh]), hc], [Wd * 0.3, head * 0.35], 8); mb.add(V, F, 0, cloth=colL)
    V, F = ellipsoid(hc + W_ @ np.array([head * 0.25, 0, 0]), W_ @ ry(0.5 * graze), [head * 0.55, head * 0.32, head * 0.35], 10, 6)
    mb.add(V, F, 0, cloth=colL * 0.85)
    for dx in (-0.33, 0.33):
        for dy in (-0.28, 0.28):
            p = c + W_ @ np.array([dx * L, dy * Wd, 0]); p[2] = z + Hh * 0.5
            V, F = limb([p, np.array([p[0], p[1], z + 0.02])], [0.045 * max(Hh, 0.6) / 0.75, 0.03 * max(Hh, 0.6) / 0.75], 6)
            mb.add(V, F, 0, cloth=colL * 0.6)


def for_show_layout():
    """Positions of the FOR SHOW elements (also used to keep shrubs off them and to draw paths)."""
    r = np.random.default_rng(31)
    tw = {t["tid"]: t for t in INFO["towers"]}
    u = np.array(INFO["u"]); q = np.array(INFO["q"]); yard = np.array(INFO["yard"])
    track = np.array([q - u * 6, yard + u * 2])
    walk = ST["walk_path"]
    VC = VILL["centres"]
    cen = np.array([2.2, -3.0]); R_out = 34.0
    # outer wall gaps: where the haul track, the eye-level walk and the village paths cross it
    a = np.linspace(-np.pi, np.pi, 1440, endpoint=False)
    ring = cen[None] + R_out * np.c_[np.cos(a), np.sin(a)]
    gaps = []
    for pts, hw in ((track, 7.5), (walk, 5.0)):
        d = polyline_dist(ring, pts)
        if d.min() < 3:
            gaps.append((float(a[np.argmin(d)]), hw, 99.0))
    paths = []
    for i, vc in enumerate(VC):
        if np.hypot(*vc) < 900:
            end = vc / np.linalg.norm(vc) * 26.0
            mid = (vc + end) / 2 + np.array([-(vc - end)[1], (vc - end)[0]]) * 0.08
            paths.append(np.array([vc, mid, end]))
            dd = polyline_dist(ring, paths[-1])
            if dd.min() < 3:
                gaps.append((float(a[np.argmin(dd)]), 2.2, 99.0))
    gaps.append((-math.pi / 4, 1.6, 99.0))           # opposite the courtyard entrance
    # turrets on the outer wall, away from the gaps
    tur = []
    for ang in np.radians([-135.0, -20.0, 60.0, 150.0]) + 0.0:
        for shift in np.radians([0, 12, -12, 24, -24, 36, -36]):
            aa = ang + shift
            if all(abs((aa - g + np.pi) % (2 * np.pi) - np.pi) * R_out > hw + 5 for g, hw, _ in gaps):
                tur.append(aa); break
    # fields around village 0 (v2's own village) and flocks in the pasture
    v0 = VC[0]
    fields = [(v0 + np.array(o), sz, rot) for o, sz, rot in (((-78, -5), (30, 20), 0.1), ((62, 42), (26, 22), -0.2),
                                                             ((-62, 52), (28, 18), 0.25), ((12, 64), (32, 18), 0.05))]
    flocks = []
    tries = 0
    while len(flocks) < 6 and tries < 2000:
        tries += 1
        p = r.uniform(-230, 230, 2)
        rr_ = np.hypot(*p)
        if rr_ < 55 or rr_ > 240:
            continue
        P = p[None]
        if polyline_dist(P, track)[0] < 25 or polyline_dist(P, walk)[0] < 18 or np.hypot(*(p - q)) < 45:
            continue
        if np.min(np.hypot(VC[:, 0] - p[0], VC[:, 1] - p[1])) < 50 or abs(np.hypot(*(p - cen)) - R_out) < 10:
            continue
        if any(np.hypot(*(p - f[0])) < 30 for f in fields) or any(np.hypot(*(p - f)) < 40 for f in flocks):
            continue
        flocks.append(p)
    return dict(tw=tw, cen=cen, R_out=R_out, gaps=gaps, turrets=tur, paths=paths, fields=fields, flocks=flocks)


def build_for_show(coll, M):
    log("for show: walls, villages, fields, flocks")
    tw = FS["tw"]
    keep, L1, L2 = tw[0], tw[1], tw[2]

    def in_towers(x, y, z, pad=0.25):
        hit = np.zeros(np.shape(x), bool)
        for t in (keep, L1, L2):
            R_ = t["R0"] + (t["R1"] - t["R0"]) * np.clip(z, 0, t["H"]) / t["H"]
            hit |= np.hypot(x - t["cx"], y - t["cy"]) < R_ + pad
        return hit
    mbs = MB()
    # curtain wall (bastion) from lateral 1 round the south-east to lateral 2: courtyard in front of the keep door
    a1 = math.atan2(L1["cy"], L1["cx"]); a2 = math.atan2(L2["cy"], L2["cx"])
    Rm_, H_, T0_, T1_ = 13.8, 5.5, 2.4, 1.8
    ent = keep["door_angle"] if keep["door_angle"] is not None else -math.pi / 4
    gap = [(ent, 0.85, 2.3)]
    for face, r_out in (("out", Rm_ + T0_ / 2), ("in", Rm_ - T0_ / 2 + 0.6)):
        ring_stones(mbs, 0.0, 0.0, r_out, 0.6, H_, a1, a2, ch=0.5, slen=0.85, gaps=gap, base=0.0,
                    batter=(T0_ - T1_) / 2 / H_ if face == "out" else -(T0_ - T1_) / 2 / H_,
                    clip=lambda x, y, z: in_towers(x, y, z), var_seed=101 if face == "out" else 102)
    # lintel over the entrance and through-stones in the passage walls
    lc = np.array([Rm_ * math.cos(ent), Rm_ * math.sin(ent), 2.3 + 0.32])
    stable_rocks(mbs, lc[None], rz(ent)[None], np.array([[T0_ + 0.1, 2.6, 0.62]]), np.full((1, 3), 0.95))
    # rubble fill on the wall top
    n = 80
    aa = np.linspace(a1, a2, n)
    V, F = [], []
    for i, a_ in enumerate(aa):
        for rr_ in (Rm_ - T1_ / 2, Rm_ + T1_ / 2):
            V.append([rr_ * math.cos(a_), rr_ * math.sin(a_), H_ - 0.12])
    V = np.array(V)
    for i in range(n - 1):
        c_ = V[2 * i:2 * i + 4].mean(0)
        if in_towers(np.array([c_[0]]), np.array([c_[1]]), np.array([H_]), pad=0.0)[0]:
            continue
        F += [[2 * i, 2 * i + 1, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 2]]
    if F:
        make_mesh("curtain_top", V, np.array(F), coll, [M["core"]], None, False)
    # courtyard floor: trodden earth is already the platform; a few flagstones in the entrance passage
    # outer wall (antemurale) with turrets
    cen, R_out = FS["cen"], FS["R_out"]
    tgaps = FS["gaps"] + [(t_, 3.2, 99.0) for t_ in FS["turrets"]]
    for face, r_out in (("o", R_out + 0.6), ("i", R_out)):
        ring_stones(mbs, cen[0], cen[1], r_out, 0.6, 1.6, -math.pi, math.pi, ch=0.4, slen=0.9, gaps=tgaps,
                    var_seed=201 if face == "o" else 202)
    for k, t_ in enumerate(FS["turrets"]):
        tc = cen + (R_out + 0.3) * np.array([math.cos(t_), math.sin(t_)])
        ring_stones(mbs, tc[0], tc[1], 2.6, 0.65, 3.6, 0, 2 * math.pi, ch=0.45, slen=0.8, base=float(ground(*tc)),
                    batter=0.06, var_seed=300 + k)
        V_, F_ = cone_mesh(tc[0], tc[1], float(ground(*tc)) + 3.45, 2.35, 0.45, n=20, sag=-0.25)
        make_mesh(f"turret_top_{k}", V_, F_, coll, [M["stone"]], None, True,
                  {"bvar": ("POINT", "FLOAT_COLOR", np.c_[np.full((len(V_), 3), 0.8), np.ones(len(V_))])})
    mbs.build("walls_for_show", coll, [M["stone"]])
    # villages (v2's village(): positions, hut radii, walls, pens, plots, animals, people, smoke)
    mbv = MB(); mbt_V, mbt_F = [], []; mba = MB(); mbp = MB(); mbsm = MB(); mbc = MB()
    nb = 0
    hut = VILL["hut"]; th = VILL["thatch"]
    for i in range(len(hut)):
        vid, x, y, z0, sx, sy, sz = hut[i]
        r_ = sx / 2
        vc = VILL["centres"][int(vid)]
        near = np.hypot(*vc) < 400
        zb = z0 + 0.3
        door = math.atan2(vc[1] - y, vc[0] - x)
        if near:
            ring_stones(mbv, x, y, r_, 0.55, 1.95, 0, 2 * math.pi, ch=0.49, slen=0.7, gaps=[(door, 0.45, 1.3)],
                        base=zb - 0.05, batter=0.04, var_seed=400 + i)
            lc = np.array([x + (r_ - 0.27) * math.cos(door), y + (r_ - 0.27) * math.sin(door), zb + 1.48])
            stable_rocks(mbv, lc[None], rz(door + np.pi / 2)[None], np.array([[1.5, 0.6, 0.35]]), np.full((1, 3), 0.9))
        else:
            V, F = loft([(np.array([x, y, zb - 0.3]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), r_, r_),
                         (np.array([x, y, zb + 1.9]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), r_ * 0.96, r_ * 0.96)], 20)
            mbv.add(V, F, 0, bvar=np.ones(3) * 0.85)
        vid, cx_, cy_, cz_, s0, s1, s2 = th[i]
        V, F = cone_mesh(cx_, cy_, cz_ + 0.15, s0 / 2, s2 + 0.25)
        mbt_F.append(F + nb); mbt_V.append(V); nb += len(V)
    for row in VILL["smoke"]:
        vid, x, y, z, s0, s1, s2 = row
        V, F = ellipsoid(np.array([x, y, z]), np.eye(3), np.array([s0, s1, s2]) * 0.5, 10, 6)
        mbsm.add(V, F, 0)
    # boxes: enclosure / pen walls, plots, animals, quern, jar, hearth
    bases = {"sheep": ((0.86, 0.84, 0.76), 0.28), "goat": ((0.30, 0.24, 0.18), 0.25), "cattle": ((0.42, 0.30, 0.20), 0.5),
             "dog": ((0.25, 0.20, 0.15), 0.22)}
    rr = np.random.default_rng(55)
    for row in VILL["box"]:
        vid = int(row[0]); C = row[1:4]; Rm = row[4:13].reshape(3, 3); S = row[13:16]; col = row[16:19]
        vc = VILL["centres"][vid]; near = np.hypot(*vc) < 400
        kind = None
        for nm, (b, hs) in bases.items():
            if np.allclose(col, b, atol=2e-3):
                kind = (nm, "body")
            elif np.allclose(col, np.array(b) * 0.8, atol=2e-3) and abs(S[0] - hs) < 1e-3:
                kind = (nm, "head")
            elif np.allclose(col, np.array(b) * 0.6, atol=2e-3) and abs(S[0] - 0.08) < 1e-3:
                kind = (nm, "leg")
        if kind is not None:
            if kind[1] == "body":
                yaw = math.atan2(Rm[1, 0], Rm[0, 0])
                b, hs = bases[kind[0]]
                animal(mba, C[0], C[1], yaw, S[0], S[1], S[2] / 0.6, b, hs, graze=rr.uniform(0, 1))
            continue
        if np.allclose(col, (0.78, 0.68, 0.36), atol=2e-3) or np.allclose(col, (0.50, 0.55, 0.28), atol=2e-3):
            xs = C[0] + np.array([-1, 1, 1, -1]) * S[0] / 2; ys = C[1] + np.array([-1, -1, 1, 1]) * S[1] / 2
            V = np.c_[xs, ys, ground(xs, ys) + 0.05]
            mbc.add(V, np.array([[0, 1, 2], [0, 2, 3]]), 0, cloth=lin(col * np.array([0.95, 0.92, 0.85])))
            continue
        if S[0] > 1.5 and S[2] > 0.6 and near:                     # dry-stone wall segment: fill with stones
            n_ = max(2, int(S[0] / 0.65))
            for kz in range(2):
                for kx in range(n_):
                    off = Rm @ np.array([(kx + 0.5 + 0.5 * kz) / n_ * S[0] - S[0] / 2, 0, (kz + 0.5) / 2 * S[2] - S[2] / 2])
                    if (kx + 0.5 + 0.5 * kz) / n_ > 1:
                        continue
                    stable_rocks(mbv, (C + off)[None], Rm[None], np.array([[S[0] / n_ * 0.95, S[1] * 0.9, S[2] / 2 * 0.95]]),
                                 np.full((1, 3), rr.uniform(0.7, 1.0)))
            continue
        stable_rocks(mbv, C[None], Rm[None], S[None] * 0.95, np.full((1, 3), 0.8))
    for row in VILL["ppl"]:
        vid, x, y, z, yaw, lean, reach, kneel = row
        person(mbp, np.array([x, y, float(ground(x, y))]), yaw, lean, 0.0, reach, seed=int(900 + x * 7 + y * 3) % 100000, kneel=kneel)
    # FOR SHOW fields with stone boundaries, near v2's village 0
    for k, (fc, (fw, fh), rot) in enumerate(FS["fields"]):
        Rr = rz(rot)[:2, :2]
        nx, ny = int(fw / 2), int(fh / 2)
        gx, gy = np.meshgrid(np.linspace(-fw / 2, fw / 2, nx + 1), np.linspace(-fh / 2, fh / 2, ny + 1))
        P = np.c_[gx.ravel(), gy.ravel()] @ Rr.T + fc
        V = np.c_[P, ground(P[:, 0], P[:, 1]) + 0.05]
        i_, j_ = np.meshgrid(np.arange(nx), np.arange(ny))
        a_ = (j_ * (nx + 1) + i_).ravel(); b_ = a_ + 1; c_ = a_ + nx + 1; d_ = c_ + 1
        F = np.concatenate([np.stack([a_, b_, d_], 1), np.stack([a_, d_, c_], 1)])
        colf = [(0.74, 0.62, 0.36), (0.52, 0.40, 0.27), (0.70, 0.60, 0.34), (0.48, 0.52, 0.27)][k % 4]
        mbc.add(V, F, 0, cloth=lin(colf))
        per = []
        for s_ in np.linspace(0, 1, int(2 * (fw + fh) / 1.1), endpoint=False):
            L_ = s_ * 2 * (fw + fh)
            if L_ < fw:
                p = (-fw / 2 + L_, -fh / 2)
            elif L_ < fw + fh:
                p = (fw / 2, -fh / 2 + L_ - fw)
            elif L_ < 2 * fw + fh:
                p = (fw / 2 - (L_ - fw - fh), fh / 2)
            else:
                p = (-fw / 2, fh / 2 - (L_ - 2 * fw - fh))
            per.append(np.array(p) @ Rr.T + fc)
        per = np.array(per)
        nper = len(per)
        sz = rr.uniform(0.35, 0.6, (nper, 3)); sz[:, 2] *= 0.7
        stable_rocks(mbv, np.c_[per, ground(per[:, 0], per[:, 1]) + sz[:, 2] * 0.35],
                     np.stack([rz(a_) for a_ in rr.uniform(0, 6.3, nper)]), sz, np.repeat(rr.uniform(0.7, 1.0, (nper, 1)), 3, 1))
    # FOR SHOW grazing flocks (sheep and goats) with a shepherd; two cattle groups
    for k, fc in enumerate(FS["flocks"]):
        cattle = k % 3 == 2
        nan = 4 if cattle else int(rr.integers(9, 15))
        for j in range(nan):
            p = fc + rr.normal(0, 4.0 if not cattle else 6.0, 2)
            if cattle:
                animal(mba, p[0], p[1], rr.uniform(0, 6.3), 2.0, 0.75, 1.35, bases["cattle"][0], 0.5, graze=rr.uniform(0.3, 1))
            else:
                nm = "sheep" if rr.random() < 0.65 else "goat"
                L_, W_, H_ = (0.9, 0.42, 0.75) if nm == "sheep" else (0.85, 0.35, 0.75)
                animal(mba, p[0], p[1], rr.uniform(0, 6.3), L_, W_, H_, bases[nm][0], bases[nm][1], graze=rr.uniform(0.3, 1))
        sp = fc + rr.normal(0, 5, 2)
        hand = person(mbp, np.array([sp[0], sp[1], float(ground(*sp))]), rr.uniform(0, 6.3), 0.05, 0.0, 0.3, seed=700 + k)
        V, F = limb([hand + np.array([0, 0, 0.35]), np.array([hand[0], hand[1], float(ground(*sp)) + 0.02])], [0.018, 0.018], 6)
        mbp.add(V, F, 4, cloth=np.array([0.4, 0.3, 0.2]), skin=np.array([0.4, 0.3, 0.2]))
    mbv.build("village_stone", coll, [M["stone"]])
    if mbt_V:
        make_mesh("thatch", np.vstack(mbt_V), np.vstack(mbt_F), coll, [M["thatch"]], None, True)
    if mba.V:
        mba.build("animals", coll, [M["hide"]])
    if mbp.V:
        mbp.build("village_people", coll, M["people"])
    if mbsm.V:
        mbsm.build("smoke", coll, [M["smoke"]])
    if mbc.V:
        mbc.build("fields", coll, [M["crop"]], smooth=False)


def main_v3():
    global SCRATCH
    log("start", A, "frames", len(FRAMES))
    if not FRAMES:
        return
    os.makedirs(os.path.join(A.outdir, SEG), exist_ok=True)
    todo = [f for f in FRAMES if not os.path.exists(os.path.join(A.outdir, SEG, f"f{f:04d}.png"))]
    if not todo:
        log("nothing to do"); return
    main_c = collection("scene")
    dyn_c = collection("dynamic")
    SCRATCH = bpy.data.collections.new("scratch")          # not linked to the scene
    hidden = collection("assets_hidden", hide=True)
    tint = (1.0, 0.98, 0.93)
    M = {}
    M["stone"] = stone_material("stone", STONE, tint)
    M["core"] = stone_material("core", STONE, tuple(x * 0.7 for x in tint), scale=1.6, bump=1.5, rough_core=True)
    M["far"] = stone_material("far_stone", STONE, tint, scale=0.2)
    M["ter"] = terrain_material()
    M["wood"] = simple_material("wood", (0.56, 0.42, 0.28), 0.75, tex="bark_brown_02", tex_scale=2.0, tex_mix=0.8, bump=0.5)
    M["rope"] = simple_material("rope", (0.55, 0.46, 0.32), 0.9, tex="hessian_230", tex_scale=12.0, tex_mix=0.6)
    m_cloth = simple_material("cloth", (1, 1, 1), 0.95, tex="rough_linen", tex_scale=3.0, sheen=0.4, attr_col="cloth", tex_mix=0.45, bump=0.2)
    m_skin = skin_material()
    m_hair = simple_material("hair", (1, 1, 1), 0.6, attr_col="cloth", sheen=0.3)
    m_leather = simple_material("leather", (1, 1, 1), 0.7, attr_col="cloth")
    M["hide"] = simple_material("hide", (1, 1, 1), 0.8, tex="hessian_230", tex_scale=6.0, attr_col="cloth", sheen=0.1, tex_mix=0.08, bump=0.05)
    M["horn"] = simple_material("horn", (0.75, 0.70, 0.60), 0.45)
    M["people"] = [m_skin, m_cloth, m_hair, m_leather, M["wood"]]
    tower = None
    if SEG != "M":
        log("tower")
        tower = Tower(main_c, M["stone"], M["core"])
        tower.prepare(float(CAMS[todo, 7].max()))
        # quarry outcrop: jointed bedrock blocks (v2's static outcrop; shapes FOR SHOW)
        mb = MB()
        stable_rocks(mb, ST["out_C"], ST["out_R"], ST["out_S"], np.repeat(RNG.uniform(0.75, 0.95, (len(ST["out_C"]), 1)), 3, 1))
        mb.build("outcrop", main_c, [M["stone"]])
        # dressing debris around the yard and the tower foot (as in the still)
        build_debris(main_c, M["stone"])
        global VILL, FS
        VILL = np.load(os.path.join(DATA, "village.npz"))
        FS = for_show_layout()
        M["thatch"] = thatch_material(); M["smoke"] = smoke_material(); M["crop"] = crop_material()
        build_for_show(main_c, M)
    ter = build_terrain_v3(main_c, M["ter"])
    cols = import_vegetation(hidden)
    if not A.no_grass and TERR["gdens"].max() > 0:
        scatter(ter, cols["grass"], "gdens", A.grass_density, (0.9, 1.6), seed=1, name="grass_scatter")
        scatter(ter, cols["groundplants"], "gdens", 0.25, (0.6, 1.2), seed=4, name="plants_scatter")
    if not A.no_shrubs:
        scatter(ter, cols["shrubs"], "sdens", 0.08, (1.2, 3.0), seed=2, name="shrub_scatter", align=0.05)
        scatter(ter, cols["trees"], "sdens", 0.0035 if SEG != "M" else 0.01, (0.8, 1.5), seed=6, name="tree_scatter", align=0.05)
    setup_world_light_camera()
    SC.camera.data.clip_start = 0.1; SC.camera.data.clip_end = 12000
    A.out = os.path.join(A.outdir, SEG, "tmp.png")
    render_settings()
    SC.render.use_persistent_data = True
    SC.cycles.adaptive_threshold = 0.05
    SC.cycles.max_bounces = 3; SC.cycles.diffuse_bounces = 2; SC.cycles.glossy_bounces = 1
    SC.cycles.transparent_max_bounces = A.transp
    SC.cycles.denoising_prefilter = "FAST" if A.fast_denoise else "ACCURATE"
    SC.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    log("scene ready; objects", len(bpy.data.objects))
    placeholders = {}
    for nm in DYN_NAMES:
        ob = bpy.data.objects.new(nm, bpy.data.meshes.new(nm + "_empty")); dyn_c.objects.link(ob)
        placeholders[nm] = ob
    t_start = time.time()
    for fi in todo:
        if time.time() - T0 > A.budget:
            log("budget reached"); break
        tf = time.time()
        fr = np.load(os.path.join(DATA, SEG, f"f{fi:04d}.npz"))
        parts = {}
        if tower is not None:
            tower.update(float(fr["t"]), parts)
        build_frame(fr, M, dyn_c, parts)
        swap_meshes(placeholders, parts)
        set_camera(SC.camera, fr["cam_c"], fr["cam_e"], float(fr["fov"]))
        tb = time.time()
        out = os.path.join(A.outdir, SEG, f"f{fi:04d}.png")
        SC.render.filepath = out
        bpy.ops.render.render(write_still=True)
        log(f"frame {SEG} {fi} ph={str(fr['ph'])} build {tb - tf:.1f}s render {time.time() - tb:.1f}s")
    if A.save:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(A.save), compress=False)
    log("done", f"{time.time() - t_start:.1f}s")


main_v3()
