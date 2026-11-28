"""combined_v3: the combined_v2 video (zoom_island_to_site + site_gid4362_v2 + methods_v2) with every 3D shot
re-rendered in Blender (realistic limestone look). Same structure, timing, captions, tags and overlays as v2.

Two modes, both run with the prototype's venv (nothing in the prototype is modified; its functions are imported):

  cd viz3d_prototype
  ./o3d_env.sh .venv/bin/python -B blender/v3_pipeline.py export     # -> blender/data/v3/ (static + per-frame npz)
  (render the 3D frames with blender/render_v3.py, which runs blender/anim_v3.py in Blender)
  ./o3d_env.sh .venv/bin/python -B blender/v3_pipeline.py compose --frames blender/out/v3_frames \
        --step 2 --out blender/out/combined_v3_draft.mp4

The frame plans are the v2 ones, re-run here exactly (frame_plan, camera, Player's camera blending, vignette()).
`export` records, for every 3D frame, what v2 would draw (placed-block time, moving blocks, sledges, ropes, levers,
people with their pose parameters, neighbouring nuraghi) and the camera. `compose` re-runs the same plans, takes the
Blender frame as the picture and draws v2's own overlays on it (overlay(), banner(), inset map), and puts back the
v2 parts that are not 3D shots (opening card, island map and zoom: cut from combined_v2; text cards: regenerated
by the v2 functions).

Segments of combined_v2 (24 fps, 183.5 s):
  Z  zoom_island_to_site  71.5 s: card 5 | island 12 | pause 3.5 | zoom 8 (reused) | site 3D 31 | end card 12
  S  site_gid4362_v2      61.0 s: title card 8 | site 3D 53
  M  methods_v2           51.0 s: card 9 | 7 vignettes x 6 s 3D
"""
from __future__ import annotations
import argparse, inspect, json, math, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.dirname(HERE)
sys.path.insert(0, PROTO)
sys.dont_write_bytecode = True

import render_v2 as v2          # noqa: E402
import methods_v2 as mv2        # noqa: E402

FPS = 24
W, H = 1280, 720
DATA = os.path.join(HERE, "data", "v3")
COMBINED_V2 = os.environ.get("NURAGHE_COMBINED_V2", os.path.join(PROTO, "videos", "combined_v2.mp4"))
ZOOM_REUSE_FRAMES = int(5 * FPS) + int(12 * FPS) + int(3.5 * FPS) + int(8 * FPS)    # 684 = card+island+pause+zoom
ZOOM_PHASES = [("site", 6, False), ("walk", 10, True), ("wall", 5, True), ("site3", 7, False), ("hold", 3, None)]


# ----------------------------------------------------------------------------------------------------------------
def stagger(rp):
    """FOR SHOW (same as cover.py and the Blender still): rotate each course's ring start by the golden angle above
    2 m so courses do not share one vertical joint. Course contents unchanged."""
    for tw in rp.meta["towers"]:
        m = (rp.tower == tw["tid"]) & (rp.pz - rp.pl_H / 2 >= 2.0)
        off = rp.course[m] * 2.39996
        dx, dy = rp.px[m] - tw["cx"], rp.py[m] - tw["cy"]
        rp.px[m] = tw["cx"] + dx * np.cos(off) - dy * np.sin(off)
        rp.py[m] = tw["cy"] + dx * np.sin(off) + dy * np.cos(off)
        rp.pang[m] = rp.pang[m] + off


def scene():
    d = os.path.join(PROTO, "output", "site_gid4362")
    S, R = v2.setup_scene(d, W, H)
    stagger(S.rp)
    return S, R


class Cam:
    """Player.render_frame's camera logic (render_v2), without rendering."""

    def __init__(self, S, prev=None, last=None, blend=None):
        self.S = S; self.prev = prev; self.last_phase = last; self.blend = blend; self.state = {}; self.k = 0

    def step(self, ph, f, t):
        if ph != self.last_phase:
            self.state = {}
        c, e = v2.camera(self.S, ph, f, t, self.state)
        c, e = np.asarray(c, float), np.asarray(e, float)
        if ph != self.last_phase:
            self.blend = ((c, e) if self.prev is None else self.prev, self.k)
            if ph == "walk" or self.last_phase == "walk" or self.prev is None:
                self.blend = ((c, e), self.k)
        (pc, pe), k0 = self.blend
        b = v2.ease((self.k - k0) / (FPS * 1.2))
        c2, e2 = pc * (1 - b) + c * b, pe * (1 - b) + e * b
        self.prev = (c2, e2); self.last_phase = ph
        return c2, e2, (55.0 if ph == "walk" else 40.0)


def site_plans(S):
    """[(seg, list of (ph, f, t, slow)), Cam] for the zoom video's site part and the site_v2 video."""
    rp = S.rp
    target_day = S.island_start_day + 0.42 * (S.island_finish_day - S.island_start_day)
    t_site = (target_day - S.island_start_day) * rp.P["hours_per_day"]
    c1, e1 = v2.camera(S, "site", 0.0, t_site, {})
    c1, e1 = np.asarray(c1, float), np.asarray(e1, float)
    camZ = Cam(S, prev=(c1, e1), last="site", blend=((c1, e1), 0))
    planZ = v2.frame_plan(S, FPS, phases=ZOOM_PHASES, t0=t_site)
    planS = v2.frame_plan(S, FPS)
    return [("Z", planZ, camZ), ("S", planS, Cam(S))]


# ----------------------------------------------------------------------------------------------------------------
# recording hooks
REC = {"people": [], "batches": [], "cones": [], "inst": []}
_orig = {"mesh": v2.Batch.mesh, "cone": v2.truncated_cone, "inst": mv2.instances}


def rec_figures(B, feet, yaw, lean=None, stride=None, reach=None, cloth=None, skin=None, ids=None, kneel=None):
    feet = np.atleast_2d(np.asarray(feet, float)); n = len(feet)
    if n == 0:
        return
    ln = inspect.currentframe().f_back.f_lineno
    role = "methods"
    for l0, r in MARKS:
        if ln >= l0:
            role = r
    bc = lambda x, dflt: np.broadcast_to(np.asarray(dflt if x is None else x, float), (n,)).copy()
    REC["people"].append(dict(feet=feet, yaw=bc(yaw, 0.0), lean=bc(lean, 0.0), stride=bc(stride, 0.0),
                              reach=bc(reach, 0.0), kneel=bc(kneel, 0.0),
                              cloth=np.broadcast_to(np.asarray(cloth, float), (n, 3)).copy(),
                              skin=np.broadcast_to(np.asarray(skin, float), (n, 3)).copy(),
                              role=np.array([role] * n)))


def rec_mesh(self):
    REC["batches"].append(self)
    return _orig["mesh"](self)


def rec_cone(cx, cy, z, r0, r1, h, col, seg=28):
    REC["cones"].append([cx, cy, z, r0, r1, h, *col])
    return _orig["cone"](cx, cy, z, r0, r1, h, col, seg)


def rec_inst(template, C, S_, yaw, col):
    REC["inst"].append(np.c_[np.atleast_2d(C), np.atleast_2d(S_), np.atleast_1d(yaw)])
    return _orig["inst"](template, C, S_, yaw, col)


MARKS = []
src = inspect.getsource(v2.Scene2.frame).splitlines()
first = v2.Scene2.frame.__code__.co_firstlineno
for i, line in enumerate(src):
    s = line.strip()
    for key in ("# ---- quarry", "# ---- haul", "# ---- yard", "# ---- setting", "# ---- idle"):
        if s.startswith(key):
            MARKS.append((first + i, key.split()[-1]))


def hooks(on):
    if on:
        v2.figures = rec_figures; mv2.figures = rec_figures
        v2.Batch.mesh = rec_mesh; v2.truncated_cone = rec_cone; mv2.instances = rec_inst
    else:
        v2.figures = _figs[0]; mv2.figures = _figs[1]
        v2.Batch.mesh = _orig["mesh"]; v2.truncated_cone = _orig["cone"]; mv2.instances = _orig["inst"]


_figs = (v2.figures, mv2.figures)

WOODS = [np.array(v2.WOOD) * k for k in (1.0, 1.15, 0.9, 0.95)]


def classify(col):
    kind = np.full(len(col), "stone", dtype=object)
    for wv in WOODS:
        kind[np.all(np.isclose(col, wv, atol=2e-3), 1)] = "wood"
    kind[np.all(np.isclose(col, v2.ROPE, atol=2e-3), 1)] = "rope"
    kind[np.all(np.isclose(col, [0.45, 0.44, 0.42], atol=1e-3), 1)] = "maul"
    for k in np.linspace(0.9, 1.0, 3):
        kind[np.all(np.isclose(col, mv2.EARTH * k, atol=2e-3), 1)] = "earth"
    for c in ((0.45, 0.33, 0.22), (0.38, 0.28, 0.19), (0.30, 0.22, 0.15), (0.85, 0.8, 0.7)):
        kind[np.all(np.isclose(col, c, atol=1e-3), 1)] = "ox"
    return kind


def take(skip_placed=0):
    """Collect the last Batch (minus its first `skip_placed` boxes part) and the people since the last reset."""
    B = REC["batches"][-1] if REC["batches"] else None
    parts = B.parts[skip_placed:] if B is not None else []
    if parts:
        C = np.concatenate([p[0] for p in parts]); R = np.concatenate([p[1] for p in parts])
        Sz = np.concatenate([p[2] for p in parts]); col = np.concatenate([p[3] for p in parts])
    else:
        C = np.zeros((0, 3)); R = np.zeros((0, 3, 3)); Sz = np.zeros((0, 3)); col = np.zeros((0, 3))
    P = REC["people"]
    out = dict(box_C=C, box_R=R, box_S=Sz, box_col=col, box_kind=classify(col).astype(str))
    for k in ("feet", "yaw", "lean", "stride", "reach", "kneel", "cloth", "skin", "role"):
        out["ppl_" + k] = np.concatenate([p[k] for p in P]) if P else (np.zeros((0, 3)) if k in ("feet", "cloth", "skin") else np.zeros(0))
    out["ppl_role"] = out["ppl_role"].astype(str)
    out["cones"] = np.array(REC["cones"]) if REC["cones"] else np.zeros((0, 9))
    out["inst"] = np.concatenate(REC["inst"]) if REC["inst"] else np.zeros((0, 7))
    return out


def reset():
    for k in REC:
        REC[k] = []


# ----------------------------------------------------------------------------------------------------------------
def export():
    t0 = time.time()
    S, R = scene()
    rp, T = S.rp, S.T
    os.makedirs(DATA, exist_ok=True)
    # static: all blocks with their placement time, rubble-core rings, quarry outcrop, terrain
    hooks(True); reset()
    S.static()
    outcrop = REC["batches"][-1].parts[0]
    hooks(False)
    core_V, core_T, core_td, base = [], [], [], 0
    for td, V, Tt in rp.core_meshes:
        core_V.append(V); core_T.append(Tt + base); core_td.append(np.full(len(V), td)); base += len(V)
    # terrain grid: x fine along the haul line to the quarry (x up to ~420 m), y fine around the site
    axx = np.concatenate([np.arange(-2500, -900, 40.0), np.arange(-900, -220, 10.0), np.arange(-220, -110, 2.0),
                          np.arange(-110, 110, 0.5), np.arange(110, 430.01, 1.0), np.arange(440, 900.01, 10.0),
                          np.arange(940, 2500.01, 40.0)])
    axy = np.concatenate([np.arange(-2500, -900, 40.0), np.arange(-900, -220, 10.0), np.arange(-220, -110, 2.0),
                          np.arange(-110, 110.01, 0.5), np.arange(112, 220.01, 2.0), np.arange(230, 900.01, 10.0),
                          np.arange(940, 2500.01, 40.0)])
    XX, YY = np.meshgrid(axx, axy)
    Z = T.h(XX, YY)
    p0 = S.u * (rp.site_r + 75) + S.v * 6; p1 = S.yard + S.u * 4.5 + S.v * 15; p2 = -S.v * (rp.site_r + 4) + S.u * 3
    ff = np.linspace(0, 1, 60)[:, None]
    walk = (1 - ff) ** 2 * p0 + 2 * (1 - ff) * ff * p1 + ff * ff * p2
    np.savez_compressed(os.path.join(DATA, "static.npz"),
                        blk_xyz=np.c_[rp.px, rp.py, rp.pz], blk_ldh=np.c_[rp.pl_L, rp.pl_D, rp.pl_H], blk_ang=rp.pang,
                        blk_course=rp.course, blk_tower=rp.tower, blk_tp=rp.t_p,
                        core_V=np.concatenate(core_V), core_T=np.concatenate(core_T), core_td=np.concatenate(core_td),
                        out_C=outcrop[0], out_R=outcrop[1], out_S=outcrop[2],
                        ter_ax=axx, ter_ay=axy, ter_Z=Z, walk_path=walk)
    info = dict(towers=rp.meta["towers"], site_r=rp.site_r, q=S.q.tolist(), u=S.u.tolist(), v=S.v.tolist(),
                yard=S.yard.tolist(), idle_c=S.idle_c.tolist(), stone=S.ctx["stone"], lift=S.ctx["lift"],
                T_end=rp.T_end, n_blocks=int(rp.n), fps=FPS, w=W, h=H)
    json.dump(info, open(os.path.join(DATA, "static.json"), "w"), indent=1, default=float)
    print("static", round(time.time() - t0, 1), "s", flush=True)

    index = {}
    for seg, plan, cam in site_plans(S):
        os.makedirs(os.path.join(DATA, seg), exist_ok=True)
        cams = []
        for i, (ph, f, t, slow) in enumerate(plan):
            hooks(True); reset()
            S.frame(t, anim=cam.k / FPS)
            placed = int((rp.t_p <= t).sum())
            dat = take(skip_placed=1 if placed > 0 else 0)
            hooks(False)
            c, e, fov = cam.step(ph, f, t)
            cam.k += 1
            np.savez_compressed(os.path.join(DATA, seg, f"f{i:04d}.npz"), t=t, ph=ph, cam_c=c, cam_e=e, fov=fov, **dat)
            cams.append([*c, *e, fov, t])
        index[seg] = dict(n=len(plan), phases=[p[0] for p in plan])
        np.save(os.path.join(DATA, seg, "cams.npy"), np.array(cams))
        print(seg, len(plan), "frames", round(time.time() - t0, 1), "s", flush=True)
    # methods vignettes
    seg = "M"; os.makedirs(os.path.join(DATA, seg), exist_ok=True)
    cams, phs, k = [], [], 0
    for name, tags, title, src_ in mv2.VIGNETTES:
        nf = int(6.0 * FPS)
        for i in range(nf):
            f = i / (nf - 1)
            hooks(True); reset()
            _, _, (cc, ee) = mv2.vignette(name, f, k / FPS)
            dat = take(0)
            hooks(False)
            np.savez_compressed(os.path.join(DATA, seg, f"f{k:04d}.npz"), t=f, ph=name, cam_c=np.asarray(cc, float),
                                cam_e=np.asarray(ee, float), fov=45.0, **dat)
            cams.append([*cc, *ee, 45.0, f]); phs.append(name)
            k += 1
    index[seg] = dict(n=k, phases=phs)
    np.save(os.path.join(DATA, seg, "cams.npy"), np.array(cams))
    json.dump(index, open(os.path.join(DATA, "index.json"), "w"))
    print("M", k, "frames; export done", round(time.time() - t0, 1), "s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def export_village():
    """FOR SHOW (v2's villages, illustrative placement): record what render_v2.village() draws at each village of
    Scene2.static() - huts (stone drum + thatch cone), enclosure and pen walls, animals, plots, people, smoke."""
    S, R = scene()
    tmpl = {id(v2.CYL): "cyl", id(v2.CONE): "cone", id(v2.BLOB): "blob"}
    rows = {"hut": [], "thatch": [], "smoke": [], "box": [], "ppl": []}
    orig_v, orig_i = v2.village, v2.instances
    cur = {}

    def rec_i(template, C, S_, yaw, col):
        C = np.atleast_2d(C); S_ = np.atleast_2d(S_)
        kind = tmpl.get(id(template))
        for c_, s_ in zip(C, S_):
            rows[{"cyl": "hut", "cone": "thatch", "blob": "smoke"}[kind]].append([cur["vid"], *c_, *s_])
        return orig_i(template, C, S_, yaw, col)

    def rec_v(T, c, rng, n_huts=10):
        cur["vid"] = len(VC)
        VC.append(np.asarray(c, float))
        v2.instances = rec_i
        hooks(True); reset()
        out = orig_v(T, c, rng, n_huts)
        B = REC["batches"][-1]
        for C, Rm, S_, col in B.parts:
            for k in range(len(C)):
                rows["box"].append([cur["vid"], *C[k], *Rm[k].ravel(), *S_[k], *col[k]])
        for pp in REC["people"]:
            for k in range(len(pp["feet"])):
                rows["ppl"].append([cur["vid"], *pp["feet"][k], pp["yaw"][k], pp["lean"][k], pp["reach"][k], pp["kneel"][k]])
        hooks(False)
        v2.instances = orig_i
        return out

    VC = []
    v2.village = rec_v
    S.static()
    v2.village = orig_v
    np.savez_compressed(os.path.join(DATA, "village.npz"), centres=np.array(VC),
                        **{k: np.array(v, float) for k, v in rows.items()})
    print({k: len(v) for k, v in rows.items()}, "villages", len(VC))


# ----------------------------------------------------------------------------------------------------------------
def frame_path(frames_dir, seg, i, step):
    j = (i // step) * step
    return os.path.join(frames_dir, seg, f"f{j:04d}.png")


_AVAIL = {}


def load_frame(frames_dir, seg, i, step, n):
    """The rendered frame for output frame i (every `step`-th frame is rendered; the others repeat it). A missing
    frame falls back to the nearest rendered one (and is counted)."""
    from PIL import Image
    j = min((i // step) * step, ((n - 1) // step) * step)
    p = os.path.join(frames_dir, seg, f"f{j:04d}.png")
    if not os.path.exists(p):
        if seg not in _AVAIL:
            d = os.path.join(frames_dir, seg)
            _AVAIL[seg] = np.array(sorted(int(f[1:5]) for f in os.listdir(d) if f.startswith("f") and f.endswith(".png"))) \
                if os.path.isdir(d) else np.zeros(0, int)
        MISSING[seg] = MISSING.get(seg, 0) + 1
        av = _AVAIL[seg]
        if not len(av):
            return Image.new("RGB", (W, H), (0, 0, 0))
        p = os.path.join(frames_dir, seg, f"f{av[np.argmin(np.abs(av - i))]:04d}.png")
    return Image.open(p).convert("RGB").resize(OUT, Image.LANCZOS)


MISSING = {}
OUT = (W, H)


def with_overlay(base, draw):
    """Draw v2's overlay (laid out for 1280x720) on `base`. At other output sizes the overlay is drawn on black and
    on white, its colour and alpha recovered, upscaled (Lanczos) and composited."""
    from PIL import Image
    if base.size == (W, H):
        draw(base); return base
    b = Image.new("RGB", (W, H), (0, 0, 0)); w = Image.new("RGB", (W, H), (255, 255, 255))
    draw(b); draw(w)
    B = np.asarray(b, np.float32); Wt = np.asarray(w, np.float32)
    a = np.clip(1 - (Wt - B).mean(2, keepdims=True) / 255.0, 0, 1)
    col = np.clip(B / np.maximum(a, 1e-3), 0, 255)
    lay = Image.fromarray(np.concatenate([col, a * 255], 2).astype(np.uint8), "RGBA").resize(base.size, Image.LANCZOS)
    out = base.convert("RGBA"); out.alpha_composite(lay)
    return out.convert("RGB")


FOR_SHOW_WALLS = "Curtain wall, courtyard and outer wall: typical of complex nuraghi, added for show, not simulated."


def compose(frames_dir, step, out, segs="ZSM", size=(W, H), crf=20):
    from PIL import Image, ImageDraw
    import zoom_island as zi
    _ct = v2.card_text

    def card_text_v3(rp_, ctx_):
        so, cj, sh = _ct(rp_, ctx_)
        return so, cj, sh + [FOR_SHOW_WALLS]
    v2.card_text = card_text_v3; zi.card_text = card_text_v3
    global OUT
    OUT = tuple(size)
    t0 = time.time()
    S, R = scene()
    rp = S.rp
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{OUT[0]}x{OUT[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                             "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    n_written = 0
    up = (lambda im: im if im.size == OUT else im.resize(OUT, Image.LANCZOS))

    def put(img):
        nonlocal n_written
        proc.stdin.write(up(img).tobytes()); n_written += 1

    plans = {seg: (plan, cam) for seg, plan, cam in site_plans(S)}

    def site_part(seg):
        plan, cam = plans[seg]
        inset = None
        for i, (ph, f, t, slow) in enumerate(plan):
            mesh, core, labels, stats = S.frame(t, anim=cam.k / FPS)
            R.set_dynamic([mesh, core, S._nmesh])
            c2, e2, fov = cam.step(ph, f, t)
            if ph not in ("establish", "walk") and (inset is None or cam.k % 3 == 0):
                inset = v2.inset_image(S, R, R.W, R.H)
            R.render(c2, e2, fov=fov)                      # sets R.PV for the label projection (image unused)
            pil = load_frame(frames_dir, seg, i, step, len(plan))
            pil = with_overlay(pil, lambda im: v2.overlay(im, S, R, ph, t, slow, labels, stats,
                                                         inset if ph not in ("establish", "walk") else None))
            cam.k += 1
            put(pil)

    if "Z" in segs:
        # opening card, island, pause and zoom: v2 frames as they are (cut from combined_v2)
        rd = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", COMBINED_V2, "-frames:v", str(ZOOM_REUSE_FRAMES),
                               "-vf", f"scale={OUT[0]}:{OUT[1]}:flags=lanczos",
                               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        for _ in range(ZOOM_REUSE_FRAMES):
            buf = rd.stdout.read(OUT[0] * OUT[1] * 3)
            proc.stdin.write(buf); n_written += 1
        rd.stdout.close(); rd.wait()
        site_part("Z")
        ec = zi.end_card(W, H, S)
        for _ in range(int(12 * FPS)):
            put(ec)
        print("Z done", n_written, round(time.time() - t0, 1), flush=True)
    if "S" in segs:
        card = v2.title_card(W, H, rp, S.ctx)
        d = ImageDraw.Draw(card)
        d.rectangle([0, H - 40, W, H], fill=(28, 30, 34))
        d.text((40, H - 30), "Prototype. Event-log replay of a Repast4py block-level model; Blender (Cycles) render, "
                             "CC0 textures and plants (Poly Haven).", fill=(160, 160, 160), font=v2.font(12))
        for _ in range(int(8 * FPS)):
            put(card)
        site_part("S")
        print("S done", n_written, round(time.time() - t0, 1), flush=True)
    if "M" in segs:
        c = mv2.card(W, H)
        for _ in range(int(9 * FPS)):
            put(c)
        k = 0
        nM = len(mv2.VIGNETTES) * int(6.0 * FPS)
        for name, tags, title, src_ in mv2.VIGNETTES:
            nf = int(6.0 * FPS)
            for i in range(nf):
                img = load_frame(frames_dir, "M", k, step, nM)
                img = with_overlay(img, lambda im: mv2.banner(im, tags, title, src_, i / (nf - 1)))
                put(img); k += 1
        print("M done", n_written, round(time.time() - t0, 1), flush=True)
    proc.stdin.close(); proc.wait()
    print("missing rendered frames (filled from nearest):", MISSING)
    print(dict(out=out, frames=n_written, seconds=n_written / FPS, wall_s=round(time.time() - t0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "export-village", "compose"])
    ap.add_argument("--frames", default=os.path.join(HERE, "out", "v3_frames"))
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--segs", default="ZSM")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "combined_v3_draft.mp4"))
    ap.add_argument("--size", default="1280x720", help="output size; 1920x1080 for the final")
    ap.add_argument("--crf", type=int, default=20)
    a = ap.parse_args()
    if a.mode == "export":
        export()
    elif a.mode == "export-village":
        export_village()
    else:
        compose(a.frames, a.step, a.out, a.segs, tuple(int(x) for x in a.size.split("x")), a.crf)


if __name__ == "__main__":
    main()
