"""Replay a block event log in 3D (Open3D offscreen, Filament on Mesa EGL / llvmpipe) and write MP4 + PNG stills.

  run via ./o3d_env.sh .venv/bin/python render3d.py output/webster            (one scenario, orbiting camera)
  run via ./o3d_env.sh .venv/bin/python render3d.py --compare output/webster output/coop_h3 output/ugas_h6

Colours (stage mode): quarry pile ochre, sledge in transit orange, unworked block in the yard tan, being dressed
yellow, dressed and waiting cream, being set blue, placed = stone (shaded by course); rubble core dark brown.
Crew mode (--color crew): placed blocks coloured by the household that led the setting crew.
Quarry and yard positions are visual only (the quarry is drawn at most ~40 m away whatever the haul distance).
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import open3d as o3d
from open3d.visualization import rendering

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

C = dict(quarry=(0.80, 0.62, 0.30), haul=(0.90, 0.38, 0.12), yard=(0.66, 0.52, 0.38), dressing=(0.97, 0.82, 0.18),
         dressed=(0.90, 0.87, 0.78), setting=(0.22, 0.48, 0.88), placed=(0.62, 0.58, 0.52),
         core=(0.36, 0.30, 0.25), ground=(0.55, 0.60, 0.42), track=(0.62, 0.55, 0.42), rock=(0.50, 0.47, 0.44))
STAGE_ORDER = [("quarry", "quarrying"), ("haul", "hauling"), ("dress", "dressing"), ("build", "setting"), ("idle", "idle")]
BAR_C = dict(quarry=C["quarry"], haul=C["haul"], dress=C["dressing"], build=C["setting"], idle=(0.75, 0.75, 0.75))
HH_PAL = [(0.12, 0.47, 0.71), (1.0, 0.50, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16), (0.58, 0.40, 0.74),
          (0.55, 0.34, 0.29), (0.89, 0.47, 0.76), (0.50, 0.50, 0.50), (0.74, 0.74, 0.13), (0.09, 0.75, 0.81)]


# ---------------------------------------------------------------------------------------------------------
def boxes_mesh(cx, cy, cz, L, D, H, ang, col):
    """Vectorised oriented boxes (24 vertices each, flat normals). ang = rotation of the length axis."""
    n = len(cx)
    if n == 0:
        return None
    # unit cube faces: 6 faces x 4 corners, local coords in [-0.5, 0.5]
    F = np.array([
        [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],      # top
        [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]],  # bottom
        [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]],      # +x
        [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]],  # -x
        [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]],      # +y
        [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]],  # -y
    ], float) * 0.5
    N = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)
    loc = F.reshape(24, 3)
    nl = np.repeat(N, 4, axis=0)
    s = np.stack([L, D, H], 1)[:, None, :]                       # n,1,3
    p = loc[None] * s                                            # n,24,3
    ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
    x = p[..., 0] * ca - p[..., 1] * sa + cx[:, None]
    y = p[..., 0] * sa + p[..., 1] * ca + cy[:, None]
    z = p[..., 2] + cz[:, None]
    V = np.stack([x, y, z], -1).reshape(-1, 3)
    nx = nl[None, :, 0] * ca - nl[None, :, 1] * sa
    ny = nl[None, :, 0] * sa + nl[None, :, 1] * ca
    nz = np.broadcast_to(nl[None, :, 2], nx.shape)
    NV = np.stack([nx, ny, nz], -1).reshape(-1, 3)
    q = np.array([[0, 1, 2], [0, 2, 3]])
    T = (np.arange(6)[:, None, None] * 4 + q[None]).reshape(-1, 3)   # 12,3
    T = (T[None] + (np.arange(n) * 24)[:, None, None]).reshape(-1, 3)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T.astype(np.int32)))
    m.vertex_normals = o3d.utility.Vector3dVector(NV)
    m.vertex_colors = o3d.utility.Vector3dVector(np.repeat(np.asarray(col, float), 24, axis=0))
    return m


def ring_arrays(cx, cy, z0, z1, r_out, r_in, seg=72):
    """Closed annulus (top + outer + inner wall) as vertex/triangle arrays."""
    a = np.linspace(0, 2 * np.pi, seg + 1)[:-1]
    ca, sa = np.cos(a), np.sin(a)
    V, T = [], []
    def quad_strip(r0, za, r1, zb):
        base = sum(len(v) for v in V)
        p0 = np.stack([cx + r0 * ca, cy + r0 * sa, np.full(seg, za)], 1)
        p1 = np.stack([cx + r1 * ca, cy + r1 * sa, np.full(seg, zb)], 1)
        V.append(np.vstack([p0, p1]))
        i = np.arange(seg); j = (i + 1) % seg
        T.append(np.concatenate([np.stack([base + i, base + j, base + seg + j], 1),
                                 np.stack([base + i, base + seg + j, base + seg + i], 1)]))
    quad_strip(r_in, z1, r_out, z1)
    quad_strip(r_out, z0, r_out, z1)
    if r_in > 0.05:
        quad_strip(r_in, z1, r_in, z0)
    return np.vstack(V), np.vstack(T)


# ---------------------------------------------------------------------------------------------------------
class Replay:
    """All per-block timings and visual positions for one scenario, at an (x, y) offset."""

    def __init__(self, d, offset=(0.0, 0.0), bearing_deg=None, color="stage"):
        self.dir = d
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.S = self.meta["summary"]
        P = self.meta["params"]
        self.P = P
        self.color = color
        ox, oy = offset
        self.ox, self.oy = ox, oy
        ev = pd.read_csv(os.path.join(d, "events.csv"))
        self.courses = pd.read_csv(os.path.join(d, "courses.csv"))
        self.daily = pd.read_csv(os.path.join(d, "daily_labour.csv"))
        piv = ev.pivot_table(index="block_id", columns="event", values="t_h", aggfunc="first")
        pl = ev[ev.event == "placed"].set_index("block_id").sort_index()
        self.n = len(pl)
        self.T_end = float(pl.t_h.max())
        g = lambda c: piv[c].reindex(pl.index).to_numpy(float)
        self.t_qs, self.t_q, self.t_hs, self.t_arr = g("quarry_start"), g("quarried"), g("haul_start"), g("arrived")
        self.t_ds = piv["dress_start"].reindex(pl.index).to_numpy(float) if "dress_start" in piv else np.full(self.n, np.nan)
        self.t_d, self.t_bs, self.t_p = g("dressed"), g("build_start"), g("placed")
        # undressed masonry: no dress interval
        self.t_ds = np.where(np.isnan(self.t_ds), self.t_d, self.t_ds)
        # placed geometry
        self.px, self.py = pl.x.to_numpy() + ox, pl.y.to_numpy() + oy
        self.pz = pl.z0.to_numpy() + pl.h.to_numpy() / 2
        self.pl_L, self.pl_D, self.pl_H = pl.length.to_numpy(), pl.depth.to_numpy(), pl.h.to_numpy()
        self.pang = pl.theta.to_numpy() + np.pi / 2
        self.course = pl.course.to_numpy().astype(int)
        self.tower = pl.tower.to_numpy().astype(int)
        self.hh = pl.lead_household.to_numpy().astype(int)
        vol = pl.vol_m3.to_numpy()
        s = np.cbrt(vol / 0.6)                      # loose-block display size (keeps volume, 1 : 1 : 0.6)
        self.bL, self.bD, self.bH = s, s, 0.6 * s
        # placed colour: stone, slightly varied by course and block (stage mode) or by lead household
        rng = np.random.default_rng(7)
        if color == "crew":
            pc = np.array([HH_PAL[h % len(HH_PAL)] for h in self.hh])
        else:
            kmax = max(1, self.course.max())
            shade = 0.88 + 0.16 * (self.course / kmax)
            pc = np.array(C["placed"])[None] * shade[:, None]
        self.pcol = np.clip(pc * rng.uniform(0.9, 1.08, (self.n, 1)), 0, 1)
        # site extent, quarry and yard positions (visual)
        tw = self.meta["towers"]
        self.site_r = max(math.hypot(t["cx"], t["cy"]) + t["R0"] for t in tw)
        self.H = max(t["H"] for t in tw)
        b = math.radians(bearing_deg if bearing_deg is not None else P.get("quarry_bearing_deg", 135.0))
        self.u = np.array([math.cos(b), math.sin(b)])
        self.v = np.array([-self.u[1], self.u[0]])
        self.haul_m = float(P["haul_m"])
        self.q_dist = self.site_r + float(np.clip(self.haul_m, 12.0, 34.0))
        self.qc = np.array([ox, oy]) + self.u * self.q_dist
        self.yc = np.array([ox, oy]) + self.u * (self.site_r + 4.5)
        # slot allocation for piles (free list): quarry pile [t_qs, move start], yard [arrive at yard, t_bs]
        self.f_move = 0.55   # ASSUMPTION (visual): loaded leg = first 55% of the round trip
        self.t_yard = self.t_hs + self.f_move * (self.t_arr - self.t_hs)
        self.q_slot = self._slots(self.t_qs, self.t_hs)
        self.y_slot = self._slots(self.t_yard, self.t_bs)
        self.core_meshes = self._core_arrays()
        self.max_crew_hh = self.hh.max()

    @staticmethod
    def _slots(t_in, t_out):
        order = np.argsort(t_in, kind="stable")
        evs = sorted([(t_in[i], 1, i) for i in order] + [(t_out[i], 0, i) for i in order])
        free, nxt, slot = [], 0, np.zeros(len(t_in), int)
        import heapq
        for t, kind, i in evs:
            if kind == 0:
                heapq.heappush(free, slot[i])
            else:
                if free:
                    slot[i] = heapq.heappop(free)
                else:
                    slot[i] = nxt; nxt += 1
        return slot

    def _pile_xy(self, centre, slot, cols=10, rows=6, sp=1.15):
        per = cols * rows
        layer = slot // per
        k = slot % per
        c, r = k % cols, k // cols
        off_v = (c - (cols - 1) / 2) * sp
        off_u = (r - (rows - 1) / 2) * sp
        xy = centre[None] + off_u[:, None] * self.u[None] + off_v[:, None] * self.v[None]
        return xy, layer

    def _core_arrays(self):
        tw = {t["tid"]: t for t in self.meta["towers"]}
        out = []
        for r in self.courses.itertuples():
            t = tw[int(r.tower)]
            if r.core_r_out > r.core_r_in + 0.05:
                V, T = ring_arrays(t["cx"] + self.ox, t["cy"] + self.oy, r.z0, r.z1 - 0.02, r.core_r_out, r.core_r_in)
                out.append((r.done_t_h, V, T))
        return out

    # -----------------------------------------------------------------------------------------------------
    def frame(self, t):
        """Return (box mesh, core mesh, status dict) at time t (working hours)."""
        cx, cy, cz, L, D, H, A, col = [], [], [], [], [], [], [], []
        def add(mask, x, y, z, l, d, h, a, c):
            if mask.any():
                cx.append(x[mask]); cy.append(y[mask]); cz.append(z[mask]); L.append(l[mask]); D.append(d[mask])
                H.append(h[mask]); A.append(np.broadcast_to(a, mask.shape)[mask])
                col.append(np.broadcast_to(np.asarray(c, float), (mask.size, 3))[mask] if np.ndim(c) == 1 else c[mask])
        ua = math.atan2(self.u[1], self.u[0])
        # placed (scaled 0.94 for visible joints)
        m = self.t_p <= t
        add(m, self.px, self.py, self.pz, self.pl_L * 0.94, self.pl_D * 0.94, self.pl_H * 0.96, self.pang, self.pcol)
        # being set: at the slot, rising from 1 m below to its course (visual)
        m = (self.t_bs <= t) & (self.t_p > t)
        if m.any():
            fr = np.clip((t - self.t_bs) / np.maximum(self.t_p - self.t_bs, 1e-6), 0, 1)
            add(m, self.px, self.py, self.pz + 0.6 * (1 - fr), self.pl_L * 0.94, self.pl_D * 0.94, self.pl_H * 0.96,
                self.pang, C["setting"] if self.color == "stage" else (1.0, 1.0, 1.0))
        # yard: from end of loaded leg to build start
        m = (self.t_yard <= t) & (self.t_bs > t)
        if m.any():
            xy, layer = self._pile_xy(self.yc + self.u * 3.5, self.y_slot, cols=14, rows=6)
            z = layer * 0.75 + self.bH / 2
            c = np.where(((self.t_ds <= t) & (self.t_d > t))[:, None], np.array(C["dressing"])[None],
                         np.where((self.t_d <= t)[:, None], np.array(C["dressed"])[None], np.array(C["yard"])[None]))
            add(m, xy[:, 0], xy[:, 1], z, self.bL, self.bD, self.bH, ua, c)
        # hauling (loaded leg)
        m = (self.t_hs <= t) & (self.t_yard > t)
        if m.any():
            fr = np.clip((t - self.t_hs) / np.maximum(self.t_yard - self.t_hs, 1e-6), 0, 1)
            p0 = self.qc - self.u * 3.0
            p1 = self.yc + self.u * 3.5
            xy = p0[None] + fr[:, None] * (p1 - p0)[None]
            lane = ((np.arange(self.n) % 3) - 1) * 1.3
            xy = xy + lane[:, None] * self.v[None]
            add(m, xy[:, 0], xy[:, 1], self.bH / 2 + 0.15, self.bL, self.bD, self.bH, ua, C["haul"])
        # quarry pile: being cut or waiting for a sledge crew
        m = (self.t_qs <= t) & (self.t_hs > t)
        if m.any():
            xy, layer = self._pile_xy(self.qc, self.q_slot, cols=10, rows=5)
            z = layer * 0.75 + self.bH / 2
            cut = (self.t_q > t)
            c = np.where(cut[:, None], np.array(C["quarry"])[None] * 0.8, np.array(C["quarry"])[None])
            add(m, xy[:, 0], xy[:, 1], z, self.bL, self.bD, self.bH, ua, c)
        mesh = None
        if cx:
            mesh = boxes_mesh(*(np.concatenate(v) for v in (cx, cy, cz, L, D, H, A)), np.concatenate(col))
        # rubble core of completed courses
        core = None
        parts = [(V, T) for (td, V, T) in self.core_meshes if td <= t]
        if parts:
            Vs, Ts, base = [], [], 0
            for V, T in parts:
                Vs.append(V); Ts.append(T + base); base += len(V)
            core = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.vstack(Vs)),
                                             o3d.utility.Vector3iVector(np.vstack(Ts).astype(np.int32)))
            core.compute_vertex_normals()
            core.paint_uniform_color(C["core"])
        placed = int((self.t_p <= t).sum())
        cur_course = int(self.course[self.t_p <= t].max()) + 1 if placed else 0
        n_courses = int(self.courses.course.max()) + 1 if self.S["towers"] == 1 else None
        day = int(min(t, self.T_end) // self.P["hours_per_day"]) + 1
        st = dict(placed=placed, n=self.n, course=cur_course, n_courses=n_courses, day=day,
                  season=(day - 1) // self.P["season_days"] + 1, sday=(day - 1) % self.P["season_days"] + 1,
                  done=t >= self.T_end, tonnes=float(self.S["tonnes"]))
        return mesh, core, st

    def static_geoms(self):
        """Quarry outcrop and sledge track."""
        g = []
        ua = math.atan2(self.u[1], self.u[0])
        rock = boxes_mesh(np.array([self.qc[0] + self.u[0] * 7]), np.array([self.qc[1] + self.u[1] * 7]),
                          np.array([1.2]), np.array([6.0]), np.array([16.0]), np.array([2.4]), np.array([ua]),
                          np.array([C["rock"]]))
        g.append(("rock", rock))
        p0, p1 = self.qc - self.u * 3.0, self.yc + self.u * 3.5
        mid, ln = (p0 + p1) / 2, float(np.linalg.norm(p1 - p0))
        track = boxes_mesh(np.array([mid[0]]), np.array([mid[1]]), np.array([0.02]), np.array([ln]),
                           np.array([4.5]), np.array([0.04]), np.array([ua]), np.array([C["track"]]))
        g.append(("track", track))
        return g


# ---------------------------------------------------------------------------------------------------------
class Renderer:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.r = rendering.OffscreenRenderer(W, H)
        sc = self.r.scene
        sc.set_background([0.80, 0.86, 0.93, 1.0])
        sc.scene.set_sun_light([-0.45, 0.35, -0.82], [1.0, 0.97, 0.9], 95000)
        sc.scene.enable_sun_light(True)
        sc.scene.set_indirect_light_intensity(30000)
        sc.view.set_post_processing(False)
        try:
            sc.view.set_shadowing(True, rendering.View.ShadowType.PCF)
        except Exception:
            pass
        self.mat = rendering.MaterialRecord(); self.mat.shader = "defaultLit"
        self.mat.base_roughness = 0.9
        self.dyn = []

    def add_static(self, name, geom):
        self.r.scene.add_geometry(name, geom, self.mat)

    def set_dynamic(self, geoms):
        for n in self.dyn:
            self.r.scene.remove_geometry(n)
        self.dyn = []
        for i, g in enumerate(geoms):
            if g is not None:
                n = f"dyn{i}"
                self.r.scene.add_geometry(n, g, self.mat)
                self.dyn.append(n)

    def render(self, center, eye):
        self.r.setup_camera(38.0, center, eye, [0, 0, 1])
        return np.asarray(self.r.render_to_image())


def ground(cx, cy, size):
    return boxes_mesh(np.array([cx]), np.array([cy]), np.array([-0.05]), np.array([size]), np.array([size]),
                      np.array([0.1]), np.array([0.0]), np.array([C["ground"]]))


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


def draw_bar(dr, x, y, w, h, row, title):
    tot = sum(row[k] for k, _ in STAGE_ORDER) or 1.0
    dr.text((x, y - 18), title, fill=(30, 30, 30), font=font(13))
    xx = x
    for k, _ in STAGE_ORDER:
        ww = w * row[k] / tot
        dr.rectangle([xx, y, xx + ww, y + h], fill=tuple(int(255 * c) for c in BAR_C[k]))
        xx += ww
    dr.rectangle([x, y, x + w, y + h], outline=(60, 60, 60))


def legend(dr, x, y, color_mode):
    items = [("quarry pile", C["quarry"]), ("sledge haul", C["haul"]), ("yard, unworked", C["yard"]),
             ("being dressed", C["dressing"]), ("dressed, waiting", C["dressed"]), ("being set", C["setting"] if color_mode == "stage" else (1.0, 1.0, 1.0)),
             ("placed" if color_mode == "stage" else "placed: colour = lead household", C["placed"] if color_mode == "stage" else HH_PAL[2]),
             ("rubble core", C["core"])]
    f = font(13)
    for i, (lab, c) in enumerate(items):
        yy = y + i * 19
        dr.rectangle([x, yy, x + 13, yy + 13], fill=tuple(int(255 * v) for v in c), outline=(50, 50, 50))
        dr.text((x + 19, yy - 1), lab, fill=(25, 25, 25), font=f)


def bar_row(rp, day):
    d = rp.daily
    r = d[d.day == min(day, int(d.day.max()))]
    return r.iloc[0].to_dict() if len(r) else {k: 0.0 for k, _ in STAGE_ORDER}


def ffmpeg_writer(path, W, H, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                             "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                            stdin=subprocess.PIPE)


# ---------------------------------------------------------------------------------------------------------
def render_single(d, W, H, fps, secs, color, out_dir):
    rp = Replay(d, color=color)
    name = rp.S["scenario"]
    R = Renderer(W, H)
    R.add_static("ground", ground(0, 0, 700))
    for n, g in rp.static_geoms():
        R.add_static(n, g)
    nf = int(fps * secs)
    hold = int(fps * 2.5)
    times = list(np.linspace(0, rp.T_end, nf)) + [rp.T_end] * hold
    stills = {int(round(f * (nf - 1))): f for f in (0.15, 0.4, 0.7, 1.0)}
    suffix = "" if color == "stage" else "_crew"
    mp4 = os.path.join(out_dir, f"{name}{suffix}.mp4")
    proc = ffmpeg_writer(mp4, W, H, fps)
    dist = 0.85 * rp.q_dist + 1.6 * rp.site_r + 22
    centre = np.array([0.0, 0.0, rp.H * 0.35]) + np.r_[rp.u * (0.38 * rp.q_dist), 0]
    a0 = math.atan2(rp.u[1], rp.u[0]) - math.radians(110)   # start looking across the haul line
    t0 = time.time()
    for i, t in enumerate(times):
        mesh, core, st = rp.frame(t)
        R.set_dynamic([mesh, core])
        a = a0 + math.radians(60) * i / len(times)              # slow orbit, 60 degrees over the clip
        el = math.radians(24)
        eye = centre + dist * np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
        img = Image.fromarray(R.render(centre, eye))
        overlay(img, rp, st, t, color)
        proc.stdin.write(img.tobytes())
        if i in stills:
            img.save(os.path.join(out_dir, f"{name}{suffix}_{int(stills[i] * 100):03d}pct.png"))
    proc.stdin.close(); proc.wait()
    return mp4, time.time() - t0, len(times)


def overlay(img, rp, st, t, color, x0=18, compact=False):
    dr = ImageDraw.Draw(img, "RGBA")
    W, H = img.size
    dr.rectangle([0, 0, W, 92], fill=(255, 255, 255, 190))
    dr.text((x0, 8), rp.S["label"], fill=(20, 20, 20), font=font(22, True))
    tw = f"{rp.S['towers']} towers, " if rp.S["towers"] > 1 else "single tower, "
    dr.text((x0, 38), f"{tw}{st['n']} blocks, {st['tonnes']:,.0f} t; haul {rp.haul_m:,.0f} m; "
                      f"{rp.S['builders']} builders", fill=(40, 40, 40), font=font(15))
    course = f"course {st['course']}/{st['n_courses']}" if st["n_courses"] else f"course {st['course']} (keep first)"
    dr.text((x0, 60), f"Working day {st['day']}  (season {st['season']}, day {st['sday']} of {rp.P['season_days']})"
                      f"   |   placed {st['placed']}/{st['n']}   |   {course}" + ("   |   DONE" if st["done"] else ""),
            fill=(20, 20, 20), font=font(16, True))
    draw_bar(dr, W - 330, 40, 300, 16, bar_row(rp, st["day"]), "labour today: quarry / haul / dress / set / idle")
    dr.rectangle([0, H - 172, 230, H], fill=(255, 255, 255, 170))
    legend(dr, 12, H - 162, color)
    dr.text((W - 520, H - 22), "Prototype ABM (Repast4py) + Open3D. Quarry and yard positions not to scale.",
            fill=(30, 30, 30), font=font(12))


def render_compare(dirs, W, H, fps, secs, out_dir):
    spacing = 34.0
    rps = []
    for i, d in enumerate(dirs):
        rps.append(Replay(d, offset=((i - (len(dirs) - 1) / 2) * spacing, 0.0), bearing_deg=90.0))
    R = Renderer(W, H)
    R.add_static("ground", ground(0, 30, 700))
    for i, rp in enumerate(rps):
        for n, g in rp.static_geoms():
            R.add_static(f"{n}{i}", g)
    T = max(rp.T_end for rp in rps)
    nf = int(fps * secs)
    hold = int(fps * 2.5)
    times = list(np.linspace(0, T, nf)) + [T] * hold
    mp4 = os.path.join(out_dir, "comparison_common_clock.mp4")
    proc = ffmpeg_writer(mp4, W, H, fps)
    centre = np.array([0.0, 8.0, 5.0])
    eye = np.array([0.0, -92.0, 40.0])
    stills = {int(round(f * (nf - 1))): f for f in (0.1, 0.3, 1.0)}
    t0 = time.time()
    for i, t in enumerate(times):
        geoms, sts = [], []
        for rp in rps:
            mesh, core, st = rp.frame(t)
            geoms += [mesh, core]; sts.append(st)
        R.set_dynamic(geoms)
        img = Image.fromarray(R.render(centre, eye))
        dr = ImageDraw.Draw(img, "RGBA")
        dr.rectangle([0, 0, W, 40], fill=(255, 255, 255, 200))
        day = int(t // rps[0].P["hours_per_day"]) + 1
        dr.text((16, 8), f"Same clock: working day {day}   (one tower, 1,350 t, Webster 1991 stage labour; "
                         f"only the workforce differs)", fill=(20, 20, 20), font=font(18, True))
        colw = W / len(rps)
        for k, (rp, st) in enumerate(zip(rps, sts)):
            x = int(k * colw) + 12
            dr.rectangle([x - 6, 48, x + colw - 18, 128], fill=(255, 255, 255, 185))
            dr.text((x, 52), rp.S["label"], fill=(20, 20, 20), font=font(15, True))
            fin = f"finished day {rp.S['working_days']}" if st["done"] else f"course {st['course']}/{st['n_courses']}"
            dr.text((x, 74), f"placed {st['placed']}/{st['n']}   {fin}", fill=(30, 30, 30), font=font(14))
            draw_bar(dr, x, 106, colw - 40, 12, bar_row(rp, min(day, rp.S["working_days"])), "")
        dr.rectangle([0, H - 172, 230, H], fill=(255, 255, 255, 170))
        legend(dr, 12, H - 162, "stage")
        proc.stdin.write(img.tobytes())
        if i in stills:
            img.save(os.path.join(out_dir, f"comparison_{int(stills[i] * 100):03d}pct.png"))
    proc.stdin.close(); proc.wait()
    return mp4, time.time() - t0, len(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--color", choices=["stage", "crew"], default="stage")
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--secs", type=float, default=24.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")
    os.makedirs(out, exist_ok=True)
    if a.compare:
        mp4, dt, n = render_compare(a.dirs, a.w, a.h, a.fps, a.secs, out)
    else:
        mp4, dt, n = render_single(a.dirs[0], a.w, a.h, a.fps, a.secs, a.color, out)
    print(json.dumps(dict(video=mp4, frames=n, render_s=round(dt, 1), s_per_frame=round(dt / n, 3))))


if __name__ == "__main__":
    main()
