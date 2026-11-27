"""Macro-to-micro: Sardinia in the MR_P10 island run (seed 1) -> zoom onto one nuraghe -> block-level build.

  ./o3d_env.sh .venv/bin/python zoom_island.py [--gid 4362]   -> videos/zoom_island_to_site.mp4

Island: Copernicus DEM GLO-30 read decimated (450 m cells), hillshade-tinted, 1x vertical; every nuraghe of the
island run (Nurnet's data) appears when it starts (orange) and when it is finished (dark), by the run's own
per-site start/finish days (90 working days = 1 season = 1 year). The camera pauses at a year when the chosen site
is being built, zooms down onto its terrain window, and cuts into the block-level re-run at the matching progress.
"""
from __future__ import annotations
import argparse, math, os, time
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from PIL import Image, ImageDraw
import open3d as o3d

import render_v2 as v2
from render_v2 import Batch, Rz, font, ease, Player, frame_plan, setup_scene, ffmpeg_pipe, card_text

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(v2.ROOT, "runs/2026-11-13-help-started/identity/parts_off/alliance_MOST_REALISTIC_AUDITED_LIT_P10/"
                            "ab2056235a88/seed_0001.sites.csv.gz")
SCEN = "Scenario: MR_P10 (most realistic, 10% cohorts), seed 1 - island run MOST_REALISTIC_AUDITED_LIT_P10"


def island_mesh(X0, Y0, z0, hole=2400.0, factor=15):
    with rasterio.open(v2.DEM) as r:
        h, w = r.height // factor, r.width // factor
        dem = r.read(1, out_shape=(h, w), resampling=Resampling.average).astype(float)
        b = r.bounds
    cell = (b.right - b.left) / w
    sea = dem < -1000
    dem[sea] = 0.0
    xs = b.left + (np.arange(w) + 0.5) * cell - X0
    ys = b.top - (np.arange(h) + 0.5) * cell - Y0
    XX, YY = np.meshgrid(xs, ys)
    Z = np.where(sea, -z0 - 30.0, dem - z0 - 2.0)
    gy, gx = np.gradient(dem, cell)
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    az, alt = math.radians(315), math.radians(40)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs = np.clip(hs, 0, 1)
    e = np.clip(dem / 1200.0, 0, 1)[..., None]
    low, high = np.array([0.50, 0.53, 0.34]), np.array([0.58, 0.50, 0.40])
    col = (low * (1 - e) + high * e) * (0.55 + 0.6 * hs[..., None])
    col[sea] = np.array([0.18, 0.32, 0.50])
    V = np.stack([XX.ravel(), YY.ravel(), Z.ravel()], 1)
    i, j = np.meshgrid(np.arange(w - 1), np.arange(h - 1))
    a = (j * w + i).ravel(); bb = a + 1; c = a + w; d = c + 1
    T = np.concatenate([np.stack([a, d, bb], 1), np.stack([a, c, d], 1)])
    cen = V[T].mean(1)
    keep = ~((np.abs(cen[:, 0]) < hole) & (np.abs(cen[:, 1]) < hole))
    allsea = sea.ravel()[T].all(1)
    keep &= ~allsea
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T[keep].astype(np.int32)))
    m.vertex_colors = o3d.utility.Vector3dVector(np.clip(col.reshape(-1, 3), 0, 1))
    m.compute_vertex_normals()
    ctr = np.array([(b.left + b.right) / 2 - X0, (b.top + b.bottom) / 2 - Y0, 0.0])
    return m, ctr, (b.right - b.left, b.top - b.bottom)


def sea_plane(z0):
    g = o3d.geometry.TriangleMesh.create_box(1.2e6, 1.2e6, 1.0).translate([-6e5, -6e5, -z0 - 30.5])
    g.compute_vertex_normals(); g.paint_uniform_color([0.18, 0.32, 0.50])
    return g


class Island:
    def __init__(self, S, gid):
        self.S = S
        h = pd.read_csv(v2.SITES_HAUL)
        run = pd.read_csv(RUN)[["gid", "start_day", "finish_day", "TWR_N"]]
        h["gid"] = h.index
        self.s = h.merge(run, on="gid", suffixes=("", "_r"))
        self.lx = self.s.x.to_numpy() - S.ctx["X"]; self.ly = self.s.y.to_numpy() - S.ctx["Y"]
        self.sd = self.s.start_day.to_numpy(float); self.fd = self.s.finish_day.to_numpy(float)
        self.tw = self.s.TWR_N.to_numpy()
        self.gid = gid

    def markers(self, day, size, hide_r=0.0):
        B = Batch()
        started = (self.sd <= day)
        done = self.fd <= day
        near = np.hypot(self.lx, self.ly) < hide_r
        for mask, col, hmul in ((started & ~done & ~near, np.array([0.95, 0.50, 0.10]), 1.0),
                                (done & ~near, np.array([0.22, 0.20, 0.18]), 1.0)):
            n = mask.sum()
            if n:
                sz = size * (0.8 + 0.25 * np.minimum(self.tw[mask], 5))
                B.add(np.c_[self.lx[mask], self.ly[mask], sz * 0.5 * hmul], Rz(np.zeros(n)), np.c_[sz, sz, sz * hmul], col)
        return B.mesh(), int((started & ~done).sum()), int(done.sum())

    def highlight(self, size):
        B = Batch()
        a = np.linspace(0, 2 * np.pi, 48)[:-1]
        r = size * 6
        B.add(np.c_[r * np.cos(a), r * np.sin(a), np.full(len(a), size)], Rz(a + np.pi / 2),
              np.c_[np.full(len(a), r * 0.15), np.full(len(a), size * 0.8), np.full(len(a), size * 0.8)], np.array([0.85, 0.08, 0.06]))
        return B.mesh()


def end_card(W, H, S):
    img = Image.new("RGB", (W, H), (28, 30, 34))
    d = ImageDraw.Draw(img)
    d.text((40, 22), "Sources and status of what you saw", fill=(240, 240, 240), font=font(24, True))
    refs = [
        "Sites, tower counts, types, building stone: Nurnet's data (Nurnet GeoPortal, geo.nurnet.net)",
        "Terrain: Copernicus DEM GLO-30, 30 m (ESA & Airbus 2022); a surface model; 1x vertical",
        "Island run: MOST_REALISTIC_AUDITED_LIT_P10 (MR_P10, 10% cohorts), seed 1 - AIDI paper, Appendix S1",
        "Stage labour: Webster 1991 (Antiquity), Table 1; quarrying and friction: Boswinkel 2021; lift rule: Laner 1999",
        "Block-level model: SCOPE_v0 one-nuraghe rules; SPEC_PROTOCOL v1.10 (frozen) A4.3, A6.2, A6.3, A6.6, B16.6",
    ]
    y = 64
    for r_ in refs:
        d.text((52, y), "- " + r_, fill=(220, 220, 220), font=font(13)); y += 20
    sourced, conj, show = card_text(S.rp, S.ctx)
    y += 10
    for title, items, c in (("SOURCED", sourced, (140, 200, 140)), ("CONJECTURE", conj, (235, 195, 110)),
                            ("FOR SHOW", show + ["Island view: markers sized for visibility; hillshade tint",
                                                 "Zoom path and pause year chosen for the story"], (150, 180, 230))):
        d.text((40, y), title, fill=c, font=font(16, True)); y += 24
        for it in items:
            d.text((56, y), "- " + it, fill=(225, 225, 225), font=font(12)); y += 17
        y += 6
    return img


def render(gid, W, H, fps, out_dir):
    t0 = time.time()
    d = os.path.join(HERE, "output", f"site_gid{gid}")
    S, R = setup_scene(d, W, H)
    z0 = S.T.z_site_m
    im, ictr, (iw, ih) = island_mesh(S.ctx["X"], S.ctx["Y"], z0)
    R.add_static("island", im)
    R.add_static("sea", sea_plane(z0))
    I = Island(S, gid)
    rp = S.rp
    mp4 = os.path.join(out_dir, "zoom_island_to_site.mp4")
    proc = ffmpeg_pipe(mp4, W, H, fps)
    stills = os.path.join(out_dir, "zoom_island_to_site")
    # opening card
    img = Image.new("RGB", (W, H), (28, 30, 34)); dd = ImageDraw.Draw(img)
    dd.text((40, 250), "Building the nuraghi of Sardinia, then one of them", fill=(240, 240, 240), font=font(30, True))
    dd.text((40, 300), SCEN, fill=(210, 210, 210), font=font(16))
    dd.text((40, 326), "Each mark is a nuraghe of Nurnet's data: orange while the model builds it, dark when finished.",
            fill=(210, 210, 210), font=font(16))
    dd.text((40, 352), "1 year = one 90-day building season (spec). A model run, not a chronology.", fill=(210, 210, 210), font=font(16))
    for _ in range(int(5 * fps)):
        proc.stdin.write(img.tobytes())
    # island phase
    target_day = S.island_start_day + 0.42 * (S.island_finish_day - S.island_start_day)
    t_site = (target_day - S.island_start_day) * rp.P["hours_per_day"]
    year_t = target_day / 90.0
    c0 = ictr.copy(); c0[2] = 0
    c0 = c0 + np.array([0.0, 15000.0, 0.0])
    e0 = c0 + np.array([-25000.0, -250000.0, 300000.0])
    def overlay_island(img, day, n_build, n_done, msg=None):
        dr = ImageDraw.Draw(img, "RGBA")
        dr.rectangle([0, 0, W, 64], fill=(250, 248, 242, 210))
        dr.text((14, 8), SCEN, fill=(20, 20, 20), font=font(15, True))
        dr.text((14, 32), f"Year {int(day // 90) + 1}:  {n_done:,} nuraghi finished, {n_build:,} being built "
                          f"(of {len(I.sd):,} sites in Nurnet's data)", fill=(20, 20, 20), font=font(16, True))
        dr.rectangle([0, H - 30, W, H], fill=(250, 248, 242, 200))
        dr.text((14, H - 24), "Terrain: Copernicus DEM GLO-30 (ESA 2022), 450 m cells here, 1x vertical; sites: Nurnet's data; "
                              "build dates: MR_P10 seed 1. Marks enlarged for visibility.", fill=(30, 30, 30), font=font(12))
        if msg:
            tw_ = dr.textlength(msg, font=font(18, True))
            dr.rectangle([W / 2 - tw_ / 2 - 12, 80, W / 2 + tw_ / 2 + 12, 112], fill=(255, 255, 255, 220))
            dr.text((W / 2 - tw_ / 2, 85), msg, fill=(150, 20, 10), font=font(18, True))
    n_isl = int(12 * fps)
    S.frame(t_site, 0.0)   # sets neighbour mesh
    k = 0
    for i in range(n_isl):
        f = i / (n_isl - 1)
        day = target_day * (f ** 1.6)
        mk, nb_, nd_ = I.markers(day, 900.0)
        R.set_dynamic([mk])
        img = Image.fromarray(R.render(c0, e0, fov=40.0, near=500.0, far=2e6))
        img = img.copy(); img = Image.fromarray(np.asarray(img))
        overlay_island(img, day, nb_, nd_)
        proc.stdin.write(img.tobytes()); k += 1
        if i == n_isl // 2:
            img.save(stills + "_island_mid.png")
    # pause on the chosen site
    msg = f"Year {int(year_t) + 1}: {S.ctx['name']} ({S.ctx['comune']}), {S.ctx['twr_n']} towers - under construction"
    for i in range(int(3.5 * fps)):
        mk, nb_, nd_ = I.markers(target_day, 900.0)
        R.set_dynamic([mk, I.highlight(900.0 * (1 + 0.15 * math.sin(i / 3)))])
        img = Image.fromarray(R.render(c0, e0, fov=40.0, near=500.0, far=2e6))
        overlay_island(img, target_day, nb_, nd_, msg)
        proc.stdin.write(img.tobytes())
        if i == int(2 * fps):
            img.save(stills + "_island_pause.png")
    # zoom: log-distance interpolation from the island view to the site view
    P = Player(S, R, fps)
    st = {}
    c1, e1 = v2.camera(S, "site", 0.0, t_site, st)
    d0, d1 = np.linalg.norm(e0 - c0), np.linalg.norm(e1 - c1)
    u0, u1 = (e0 - c0) / d0, (e1 - c1) / d1
    n_zoom = int(8 * fps)
    for i in range(n_zoom):
        f = ease(i / (n_zoom - 1))
        fc = 1 - (1 - f) ** 3
        c = c0 * (1 - fc) + c1 * fc
        dist = math.exp(math.log(d0) * (1 - f) + math.log(d1) * f)
        u = u0 * (1 - f) + u1 * f; u /= np.linalg.norm(u)
        e = c + u * dist
        mark = 900.0 * dist / d0 * 1.0
        mk, nb_, nd_ = I.markers(target_day, max(mark, 25.0), hide_r=2500.0 if dist < 25000 else 0.0)
        mesh, core, labels, stats = S.frame(t_site, anim=i / fps)
        R.set_dynamic([mesh, core, S._nmesh, mk] + ([I.highlight(max(mark, 4.0))] if dist > 3000 else []))
        img = Image.fromarray(R.render(c, e, fov=40.0, near=max(0.5, dist * 0.002), far=max(8000.0, dist * 8)))
        if dist > 6000:
            overlay_island(img, target_day, nb_, nd_, msg)
        else:
            v2.overlay(img, S, R, "zoom", t_site, False, labels, stats, None)
        proc.stdin.write(img.tobytes())
        if i == n_zoom // 2:
            img.save(stills + "_zoom_mid.png")
    # into the block-level build: site orbit, eye-level walk, wall, to completion
    P.prev = (c1, e1); P.last_phase = "site"; P.blend = ((c1, e1), 0)
    phases = [("site", 6, False), ("walk", 10, True), ("wall", 5, True), ("site3", 7, False), ("hold", 3, None)]
    plan = frame_plan(S, fps, phases=phases, t0=t_site)
    shot = set()
    for (ph, f, t, slow) in plan:
        pil = P.render_frame(ph, f, t, slow)
        proc.stdin.write(pil.tobytes())
        if ph not in shot and f > 0.5:
            shot.add(ph); pil.save(stills + f"_{ph}.png")
    ec = end_card(W, H, S); ec.save(stills + "_endcard.png")
    for _ in range(int(12 * fps)):
        proc.stdin.write(ec.tobytes())
    proc.stdin.close(); proc.wait()
    return mp4, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gid", type=int, default=4362)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    a = ap.parse_args()
    out = os.path.join(HERE, "videos")
    mp4, dt = render(a.gid, a.w, a.h, a.fps, out)
    print(dict(video=mp4, wall_s=round(dt, 1)))


if __name__ == "__main__":
    main()
