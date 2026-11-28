"""Export one mid-build moment of the Nuraghe Attentu run (site_gid4362, MR_P10 seed 1) for the Blender pass.

Reuses the prototype's replay (render_v2.Scene2 / render3d.Replay) without changing it: picks a moment when the
keep stands at ~half its height, then records what render_v2 would draw at that moment (placed blocks, rubble core,
people with their pose parameters, sledges, ropes, levers, yard and quarry piles, neighbouring nuraghi) and the DEM
terrain window. Output: blender/data/scene_t.npz + scene_t.json.

  cd viz3d_prototype && ./o3d_env.sh .venv/bin/python -B blender/export_scene_data.py [--keep-frac 0.5]
"""
from __future__ import annotations
import argparse, inspect, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.dirname(HERE)
sys.path.insert(0, PROTO)
sys.dont_write_bytecode = True

import render_v2 as v2  # noqa: E402


def pick_time(S, lo, hi):
    """Same scoring as cover.pick_time, window on the keep's height fraction."""
    rp = S.rp
    keep = rp.meta["towers"][0]
    k = rp.tower == 0
    ztop = rp.pz[k] + rp.pl_H[k] / 2
    tk = rp.t_p[k]
    o = np.argsort(tk); zmax = np.maximum.accumulate(ztop[o])
    t_lo = tk[o][np.searchsorted(zmax, lo * keep["H"])]
    t_hi = tk[o][np.searchsorted(zmax, hi * keep["H"])]
    best, bt = -1, t_lo
    for t in np.arange(t_lo, t_hi, 0.05):
        build = ((rp.t_bs <= t) & (rp.t_p > t)).sum()
        fr = np.clip((t - rp.t_hs) / np.maximum(rp.t_yard - rp.t_hs, 1e-6), 0, 1)
        haul = ((rp.t_hs <= t) & (rp.t_yard > t) & (fr > 0.6)).sum()
        dress = ((rp.t_ds <= t) & (rp.t_d > t)).sum()
        score = min(build, 4) * 3 + min(haul, 3) * 4 + min(dress, 8)
        if score > best:
            best, bt = score, t
    return float(bt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-frac", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = os.path.join(PROTO, "output", "site_gid4362")
    S = v2.Scene2(d, 640, 360)
    rp = S.rp
    t = pick_time(S, a.keep_frac - 0.06, a.keep_frac + 0.06)

    # FOR SHOW (same as cover.py): stagger each course's ring start by the golden angle above 2 m so the courses
    # do not share one vertical joint. Course contents are unchanged.
    for tw in rp.meta["towers"]:
        m = (rp.tower == tw["tid"]) & (rp.pz - rp.pl_H / 2 >= 2.0)
        off = rp.course[m] * 2.39996
        dx, dy = rp.px[m] - tw["cx"], rp.py[m] - tw["cy"]
        rp.px[m] = tw["cx"] + dx * np.cos(off) - dy * np.sin(off)
        rp.py[m] = tw["cy"] + dx * np.sin(off) + dy * np.cos(off)
        rp.pang[m] = rp.pang[m] + off

    # static() is needed for the village positions; capture its village hut calls are not used here
    S.static()

    # record people instead of drawing them; tag by the frame() section that called figures()
    src = inspect.getsource(v2.Scene2.frame).splitlines()
    first = v2.Scene2.frame.__code__.co_firstlineno
    marks = []
    for i, line in enumerate(src):
        s = line.strip()
        for key in ("# ---- quarry", "# ---- haul", "# ---- yard", "# ---- setting", "# ---- idle"):
            if s.startswith(key):
                marks.append((first + i, key.split()[-1]))
    people = []

    def rec_figures(B, feet, yaw, lean=None, stride=None, reach=None, cloth=None, skin=None, ids=None, kneel=None):
        feet = np.atleast_2d(np.asarray(feet, float)); n = len(feet)
        if n == 0:
            return
        ln = inspect.currentframe().f_back.f_lineno
        role = "other"
        for l0, r in marks:
            if ln >= l0:
                role = r
        z = np.zeros(n)
        bc = lambda x, dflt: np.broadcast_to(np.asarray(dflt if x is None else x, float), (n,) + np.shape(dflt)).copy()
        people.append(dict(feet=feet, yaw=bc(yaw, 0.0), lean=bc(lean, 0.0), stride=bc(stride, 0.0),
                           reach=bc(reach, 0.0), cloth=np.broadcast_to(np.asarray(cloth, float), (n, 3)).copy(),
                           skin=np.broadcast_to(np.asarray(skin, float), (n, 3)).copy(),
                           kneel=bc(kneel, 0.0), role=np.array([role] * n)))
    v2.figures = rec_figures

    cones = []
    orig_cone = v2.truncated_cone

    def rec_cone(cx, cy, z, r0, r1, h, col, seg=28):
        cones.append([cx, cy, z, r0, r1, h, *col])
        return orig_cone(cx, cy, z, r0, r1, h, col, seg)
    v2.truncated_cone = rec_cone

    batches = []
    orig_mesh = v2.Batch.mesh

    def rec_mesh(self):
        batches.append(self)
        return orig_mesh(self)
    v2.Batch.mesh = rec_mesh

    mesh, core, labels, stats = S.frame(t, anim=1.3)
    B = batches[-1]
    # part 0 = placed blocks (handled separately below); the rest = boxes (stone, wood, rope, mauls, stair steps)
    C = np.concatenate([p[0] for p in B.parts[1:]]); R = np.concatenate([p[1] for p in B.parts[1:]])
    Sz = np.concatenate([p[2] for p in B.parts[1:]]); col = np.concatenate([p[3] for p in B.parts[1:]])
    wood = np.array(v2.WOOD); rope = np.array(v2.ROPE)
    kind = np.full(len(C), "stone", dtype=object)
    kind[np.all(np.isclose(col, wood, atol=1e-3), 1) | np.all(np.isclose(col, wood * 1.15, atol=1e-3), 1)] = "wood"
    kind[np.all(np.isclose(col, rope, atol=1e-3), 1)] = "rope"
    kind[np.all(np.isclose(col, [0.45, 0.44, 0.42], atol=1e-3), 1)] = "maul"

    m = rp.t_p <= t
    P = {k: np.concatenate([p[k] for p in people]) if people else np.zeros(0) for k in
         ("feet", "yaw", "lean", "stride", "reach", "cloth", "skin", "kneel", "role")}
    if core is not None:
        cV, cT = np.asarray(core.vertices), np.asarray(core.triangles)
    else:
        cV, cT = np.zeros((0, 3)), np.zeros((0, 3), int)

    # terrain on a variable grid: 0.5 m near the site, then 2 / 10 / 40 m (heights from render_v2.Terrain, which
    # holds the Copernicus GLO-30 window, cubic-resampled, with the levelled platform)
    T = S.T
    ax = np.concatenate([np.arange(-2500, -900, 40.0), np.arange(-900, -220, 10.0), np.arange(-220, -110, 2.0),
                         np.arange(-110, 110.01, 0.5), np.arange(112, 220.01, 2.0), np.arange(230, 900.01, 10.0),
                         np.arange(940, 2500.01, 40.0)])
    XX, YY = np.meshgrid(ax, ax)
    Z = T.h(XX, YY)

    np.savez_compressed(
        os.path.join(a.out, "scene_t.npz"),
        blk_xyz=np.c_[rp.px[m], rp.py[m], rp.pz[m]], blk_ldh=np.c_[rp.pl_L[m], rp.pl_D[m], rp.pl_H[m]],
        blk_ang=rp.pang[m], blk_course=rp.course[m], blk_tower=rp.tower[m],
        core_V=cV, core_T=cT,
        box_C=C, box_R=R, box_S=Sz, box_col=col, box_kind=kind.astype(str),
        ppl_feet=P["feet"], ppl_yaw=P["yaw"], ppl_lean=P["lean"], ppl_stride=P["stride"], ppl_reach=P["reach"],
        ppl_cloth=P["cloth"], ppl_skin=P["skin"], ppl_kneel=P["kneel"], ppl_role=P["role"].astype(str),
        cones=np.array(cones) if cones else np.zeros((0, 9)),
        ter_ax=ax, ter_Z=Z,
    )
    keep = rp.meta["towers"][0]
    ztop = float((rp.pz[m & (rp.tower == 0)] + rp.pl_H[m & (rp.tower == 0)] / 2).max())
    info = dict(
        t_h=t, day=int(t // rp.P["hours_per_day"]) + 1, placed=int(m.sum()), n_blocks=int(rp.n),
        keep_top_z=ztop, keep_H=keep["H"], keep_frac=ztop / keep["H"],
        courses_keep_placed=int(rp.course[m & (rp.tower == 0)].max()) + 1,
        courses_keep_total=int(math.ceil(keep["H"] / keep["course_h"] - 1e-9)),
        towers=rp.meta["towers"], site_r=rp.site_r, q=S.q.tolist(), u=S.u.tolist(), v=S.v.tolist(),
        yard=S.yard.tolist(), idle_c=S.idle_c.tolist(), stair_ang={str(k): v for k, v in S.stair_ang.items()},
        villages=[np.asarray(x).tolist() for x in S.villages], stone=S.ctx["stone"], stone_rgb=S.stone.tolist(),
        lift=S.ctx["lift"], name=S.ctx["name"], comune=S.ctx["comune"], uid=S.ctx["uid"],
        stats=stats, roles={r: int((P["role"] == r).sum()) for r in set(P["role"].tolist())},
        box_kinds={k: int((kind == k).sum()) for k in set(kind.tolist())}, z_site_m=T.z_site_m,
    )
    json.dump(info, open(os.path.join(a.out, "scene_t.json"), "w"), indent=1, default=float)
    print(json.dumps({k: info[k] for k in ("t_h", "day", "placed", "keep_top_z", "keep_frac", "courses_keep_placed",
                                           "courses_keep_total", "roles", "box_kinds", "stone", "lift", "stats")},
                     default=float))


if __name__ == "__main__":
    main()
