"""Methods vignettes: how blocks may have been hauled and lifted, each with an evidence tag.

  ./o3d_env.sh .venv/bin/python methods_v2.py        -> videos/methods_v2.mp4 (+ stills)

Tags (shown on screen and in the README):
  MODEL          the method the model uses (spec rule), with its source
  DEMONSTRATED   shown in a NurTime volunteer demonstration (2023), no measurements
  HYPOTHESIS     proposed in the literature / a literature-family scenario, not used in MR_P10
  WHAT-IF        not attested for Bronze Age Sardinia; shown only as a question
Everything drawn (people, tools, sizes) is FOR SHOW.
"""
from __future__ import annotations
import math, os, time
import numpy as np
from PIL import Image, ImageDraw
import open3d as o3d

from render_v2 import (Batch, figures, instances, CYL, BLOB, Rz, R2, font, CLOTH, SKIN, WOOD, ROPE, ffmpeg_pipe, ease)

HERE = os.path.dirname(os.path.abspath(__file__))
STONE = np.array([0.37, 0.36, 0.35])        # basalt-like (FOR SHOW)
EARTH = np.array([0.50, 0.40, 0.28])
TAGC = {"MODEL": (40, 140, 60), "DEMONSTRATED": (20, 130, 140), "HYPOTHESIS": (210, 120, 20), "WHAT-IF": (190, 40, 40)}

VIGNETTES = [
    ("haul_sledge", ["MODEL"], "Hauling: sledge dragged by a human crew on dry ground",
     "Model rule: crew = 1 person per 100 kg (SCOPE rule 5); MR_P10 friction mu 0.38 on dry ground (spec A6.2; Boswinkel 2021: 124)"),
    ("haul_rollers", ["DEMONSTRATED"], "Hauling: ropes and wooden logs used as rollers",
     "NurTime volunteer trial, Gergei, autumn 2023 (L'Unione Sarda, 13 Nov 2023, p. 21, 'Funi e tronchi per un menhir'); no measurements"),
    ("haul_oxen", ["HYPOTHESIS"], "Hauling: a pair of oxen pulling a sledge",
     "Literature-family scenario S3e_oxen (Boswinkel 2021: 52, 110-112); cattle traction probably uncommon before the Late Bronze Age (S1, rating 2)"),
    ("lift_lever", ["MODEL", "DEMONSTRATED"], "Lifting: block levered up the face, course by course, on timber packing",
     "Model rule for corridor nuraghi: 0.37 ph per block per course (spec A6.6; Boswinkel 2021: 124); levering with wooden poles shown by NurTime, Is Perdas, Gergei, 2023 (no measurements)"),
    ("lift_stair", ["MODEL"], "Lifting: up the intramural stair, the tower as its own ramp; last metre levered",
     "Model rule for other tower types, used for Nuraghe Attentu in MR_P10 (spec A6.6 'stair'; Laner 1999). Cut-away view"),
    ("lift_ramp", ["HYPOTHESIS"], "Lifting: external earth ramp",
     "Literature-family scenario S4b_ramp (Boswinkel 2021: 122-123; Laner 1999): rated 1 - a full-height ramp needs about as much material as the nuraghe (Laner 1999: 30)"),
    ("lift_frame", ["WHAT-IF"], "Lifting: timber frame with a pulley",
     "Not attested for Bronze Age Sardinia: shown only as a 'what if', never used by the model"),
]


def wall_arc(B, r0=6.0, r1=4.6, courses=8, a0=-1.3, a1=1.3, ch=0.5, cut=False, col=STONE, seed=0, hollow=False):
    """A curved wall section of a tower (outer and inner faces + fill), FOR SHOW."""
    rng = np.random.default_rng(seed)
    for k in range(courses):
        z = k * ch + ch / 2
        taper = 1 - 0.18 * k * ch / 14
        rings = (r0 * taper - 0.4, r1 * taper + 0.4) if hollow else (r0 * taper - 0.4, r1 * taper + 0.4, (r0 + r1) / 2 * taper)
        for r in rings:
            n = int((a1 - a0) * r / 0.95)
            a = a0 + (np.arange(n) + 0.5 + 0.5 * (k % 2)) * (a1 - a0) / n
            a = a[a < a1]
            B.add(np.c_[r * np.cos(a), r * np.sin(a), np.full(len(a), z)], Rz(a + np.pi / 2),
                  np.c_[np.full(len(a), 0.9), np.full(len(a), 0.72), np.full(len(a), ch * 0.96)],
                  col[None] * rng.uniform(0.85, 1.1, (len(a), 1)))
    return courses * ch


def crew_pull(B, front, fwd, n, anim, lean=0.32, start=1.4, ids0=0):
    fwd = np.asarray(fwd, float) / np.linalg.norm(fwd)
    v = np.array([-fwd[1], fwd[0]])
    k = np.arange(n)
    dist = start + (k // 2) * 0.95
    side = np.where(k % 2 == 0, 0.45, -0.45)
    xy = front[None, :2] + dist[:, None] * fwd[None] + side[:, None] * v[None]
    z = np.full(n, front[2] if len(front) > 2 else 0.0)
    figures(B, np.c_[xy, z], np.full(n, math.atan2(fwd[1], fwd[0])), lean=np.full(n, lean),
            stride=np.sin(anim * 2.2 + k), reach=np.full(n, 0.45), cloth=np.array(CLOTH)[(k + ids0) % 7],
            skin=np.array(SKIN)[(k + ids0) % 4], ids=k + ids0)
    last = front[:2] + fwd * dist[-1]
    for sgn in (1, -1):
        B.seg(np.r_[front[:2] + v * 0.2 * sgn, z[0] + 0.35][None], np.r_[last + v * 0.32 * sgn, z[0] + 1.0][None], 0.035, ROPE)


def sledge(B, c, yaw, L=1.6, z=0.0):
    fwd = np.array([math.cos(yaw), math.sin(yaw)]); v = np.array([-fwd[1], fwd[0]])
    for sgn in (1, -1):
        B.add([[c[0] + v[0] * 0.42 * sgn, c[1] + v[1] * 0.42 * sgn, z + 0.09]], Rz([yaw]), [[L + 0.3, 0.12, 0.18]], WOOD)
    B.add([[c[0], c[1], z + 0.22]], Rz([yaw]), [[L, 1.05, 0.08]], np.array(WOOD) * 1.15)


def vignette(name, f, anim):
    """Dynamic geometry and camera for one vignette at progress f (0..1)."""
    B = Batch(); extra = []
    blk = np.array([1.1, 0.8, 0.6])
    if name == "haul_sledge":
        x = -8 + 14 * f
        sledge(B, (x, 0), 0.0)
        B.add([[x, 0, 0.26 + 0.3]], Rz([0.0]), [blk], STONE)
        crew_pull(B, np.array([x + 0.8, 0, 0]), (1, 0), 6, anim)
        cam = (np.array([x + 2, 0, 0.8]), np.array([x - 2, -9, 3.5]))
    elif name == "haul_rollers":
        x = -8 + 12 * f
        logs = np.array([-1.0, 0.0, 1.0]) + x
        rot = -(x * 2.5)
        for lx in logs:
            B.add([[lx, 0, 0.13]], np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]) @ Rz(rot), [[0.26, 0.26, 2.6]], np.array(WOOD) * 0.9)
        B.add([[x, 0, 0.26 + 0.4]], Rz([0.0]), [[1.8, 1.0, 0.8]], STONE)
        crew_pull(B, np.array([x + 0.9, 0, 0]), (1, 0), 8, anim)
        # one person carries the freed rear log to the front
        figures(B, [[x - 2.0 + 3.5 * ((f * 6) % 1), 1.3, 0]], [0.0], stride=[math.sin(anim * 3)], reach=[0.3],
                cloth=np.array([CLOTH[3]]), skin=np.array([SKIN[1]]), ids=np.array([5]))
        cam = (np.array([x + 1.5, 0, 0.6]), np.array([x - 2, -8, 5.0]))
    elif name == "haul_oxen":
        x = -8 + 12 * f
        sledge(B, (x, 0), 0.0)
        B.add([[x, 0, 0.26 + 0.3]], Rz([0.0]), [blk], STONE)
        ox = np.array([x + 4.2, x + 4.2]); oy = np.array([0.7, -0.7])
        for i in range(2):
            B.add([[ox[i], oy[i], 1.0]], Rz([0.0]), [[2.1, 0.75, 0.85]], np.array([0.45, 0.33, 0.22]))
            B.add([[ox[i] + 1.15, oy[i], 1.25]], Rz([0.0]), [[0.5, 0.42, 0.45]], np.array([0.38, 0.28, 0.19]))
            for dx in (-0.75, 0.75):
                for dy in (-0.25, 0.25):
                    B.add([[ox[i] + dx, oy[i] + dy, 0.33]], Rz([0.0]), [[0.13, 0.13, 0.66]], np.array([0.30, 0.22, 0.15]))
            B.seg(np.array([[ox[i] + 1.2, oy[i] - 0.25, 1.6]]), np.array([[ox[i] + 1.2, oy[i] + 0.25, 1.6]]), 0.05, (0.85, 0.8, 0.7))
        B.seg(np.array([[x + 5.25, -1.0, 1.45]]), np.array([[x + 5.25, 1.0, 1.45]]), 0.12, WOOD)        # yoke
        B.seg(np.array([[x + 0.8, 0, 0.35]]), np.array([[x + 5.25, 0, 1.4]]), 0.09, WOOD)               # pole
        figures(B, [[x + 4.5, -1.8, 0], [x + 1.5, 1.4, 0]], [0.0, 0.0], stride=np.sin([anim * 2, anim * 2 + 1]),
                cloth=np.array(CLOTH)[[0, 4]], skin=np.array(SKIN)[[2, 0]], ids=np.array([0, 2]))
        cam = (np.array([x + 3, 0, 1.0]), np.array([x - 1, -10, 3.5]))
    elif name in ("lift_lever", "lift_stair", "lift_ramp", "lift_frame"):
        cut = name == "lift_stair"
        if cut:
            h = wall_arc(B, r0=6.6, r1=4.2, a0=0.35, a1=1.9, courses=8, hollow=True)
        else:
            h = wall_arc(B, a0=-1.2, a1=1.2, courses=8)
        a = 0.0
        ro = 6.0 * (1 - 0.18 * h / 14) - 0.4
        if name == "lift_lever":
            steps = 8
            k = min(steps, int(f * (steps + 1)))
            z = k * 0.5 + 0.3
            x = ro + 0.95
            B.add([[x, 0, z]], Rz([np.pi / 2]), [blk], STONE * 1.05)
            for j in range(k):   # timber packing under the block (FOR SHOW)
                B.add([[x + 0.1, 0.4 * (-1) ** j, j * 0.5 + 0.25]], Rz([0.0]), [[0.9, 0.16, 0.16]], np.array(WOOD) * 0.95)
                B.add([[x + 0.1, -0.4 * (-1) ** j, j * 0.5 + 0.25]], Rz([0.0]), [[0.9, 0.16, 0.16]], np.array(WOOD) * 0.95)
            wob = 0.15 * math.sin(anim * 4)
            for j, yy in enumerate((-0.9, 0.9)):
                feet = np.array([[ro - 0.2, yy, h], [x + 1.6, yy * 1.5, 0]])
                use = 0 if z > 1.6 else 1
                figures(B, feet[use:use + 1], [math.pi if use == 0 else math.pi], lean=[0.4], reach=[0.8],
                        cloth=np.array([CLOTH[j]]), skin=np.array([SKIN[j]]), ids=np.array([j]))
                hand = feet[use] + np.array([-0.45, 0, 1.1]) if use == 1 else feet[use] + np.array([0.45, 0, 1.1])
                B.seg(hand[None], np.array([[x, yy * 0.3, z - 0.35 + wob]]), 0.07, WOOD)
            cam = (np.array([ro, 0, 2.2]), np.array([ro + 10, -6, 4.5]))
        elif name == "lift_stair":
            # cut-away: stair winding inside the wall, block dragged up step by step
            n_st = 16
            sa = np.linspace(-0.75, 0.95, n_st); rr = 5.4
            for i, aa in enumerate(sa):
                B.add([[rr * math.cos(aa), rr * math.sin(aa), i * 0.125 + 0.06]], Rz([aa + np.pi / 2]), [[0.75, 0.62, i * 0.25 + 0.12]],
                      np.array([0.55, 0.50, 0.42]))
            g = ease(f)
            i = g * (n_st - 1)
            aa = np.interp(i, np.arange(n_st), sa)
            zb = i * 0.25 + 0.25 + 0.3
            bx, by = rr * math.cos(aa), rr * math.sin(aa)
            B.add([[bx, by, zb]], Rz([aa + np.pi / 2]), [blk * 0.85], STONE * 1.05)
            for j in range(3):
                ab = aa + (j + 1) * 0.18
                ib = np.interp(min(n_st - 1, i + (j + 1) * 1.3), np.arange(n_st), np.arange(n_st)) * 0.25 + 0.25
                figures(B, [[rr * math.cos(ab), rr * math.sin(ab), ib]], [ab + np.pi / 2 + np.pi], lean=[0.35], reach=[0.6],
                        cloth=np.array([CLOTH[j]]), skin=np.array([SKIN[j]]), ids=np.array([j]))
            cam = (np.array([4.6, 0.6, 1.6]), np.array([11.5, -8.5, 6.5]))
        elif name == "lift_ramp":
            # earth ramp wedge against the wall (FOR SHOW geometry), sledge pulled up it
            L = h / 0.2
            ang = math.atan2(h, L)
            c = np.array([ro + 0.4 + L / 2, 0, h / 2 - 0.05])
            # build the ramp as stacked slabs
            for s_ in range(12):
                zz = h * (s_ + 0.5) / 12
                ll = L * (1 - (s_ + 0.5) / 12)
                B.add([[ro + 0.4 + ll / 2, 0, zz - h / 24]], Rz([0.0]), [[ll, 3.0, h / 12]], EARTH * (0.95 + 0.05 * (s_ % 2)))
            g = ease(f)
            sx = ro + 0.4 + L * (1 - g) * 0.95
            sz = h * g * 0.95 + 0.05
            sledge(B, (sx, 0), math.pi, z=sz)
            B.add([[sx, 0, sz + 0.56]], Rz([0.0]), [blk], STONE * 1.05)
            crew_pull(B, np.array([sx - 0.8, 0, sz]), (-1, 0), 6, anim, lean=0.45)
            cam = (np.array([ro + L * 0.45, 0, h * 0.5]), np.array([ro + L * 0.5, -16, h + 4]))
        elif name == "lift_frame":
            top = np.array([ro + 0.9, 0, h + 3.2])
            for p in ([ro - 0.5, -1.8, h], [ro - 0.5, 1.8, h], [ro + 3.0, 0.0, 0.0]):
                B.seg(np.array([p]), top[None], 0.16, WOOD)
            extra.append(instances(CYL, np.array([[top[0], -0.12, top[2] - 0.3]]), np.array([[0.6, 0.6, 0.24]]), np.zeros(1),
                                   np.array([0.40, 0.30, 0.20])))
            g = ease(f)
            bz = 0.3 + (h + 0.6) * g
            bx = ro + 0.9
            B.add([[bx, 0, bz]], Rz([np.pi / 2]), [blk], STONE * 1.05)
            B.seg(np.array([[bx, 0, bz + 0.3]]), np.array([[top[0], 0, top[2] - 0.3]]), 0.04, ROPE)
            B.seg(np.array([[top[0] + 0.25, 0, top[2] - 0.3]]), np.array([[ro + 6.0, 0, 1.2]]), 0.04, ROPE)
            k = np.arange(4)
            figures(B, np.c_[ro + 6.0 + k * 0.8, (k % 2 - 0.5) * 0.6, np.zeros(4)], np.full(4, 0.0), lean=np.full(4, -0.35),
                    reach=np.full(4, 0.6), cloth=np.array(CLOTH)[k], skin=np.array(SKIN)[k], ids=k)
            cam = (np.array([ro + 2.5, 0, 2.5]), np.array([ro + 9, -11, 5.5]))
    return B.mesh(), extra, cam


def banner(img, tags, title, src, f):
    d = ImageDraw.Draw(img, "RGBA")
    W, H = img.size
    d.rectangle([0, 0, W, 92], fill=(250, 248, 242, 215))
    x = 14
    for t in tags:
        tw = d.textlength(t, font=font(18, True))
        d.rectangle([x, 10, x + tw + 16, 38], fill=TAGC[t])
        d.text((x + 8, 13), t, fill=(255, 255, 255), font=font(18, True))
        x += tw + 26
    d.text((x + 4, 13), title, fill=(20, 20, 20), font=font(18, True))
    # wrap the source line
    words, line, y = src.split(), "", 48
    for w in words:
        if d.textlength(line + " " + w, font=font(13)) > W - 30:
            d.text((14, y), line, fill=(40, 40, 40), font=font(13)); y += 18; line = w
        else:
            line = (line + " " + w).strip()
    d.text((14, y), line, fill=(40, 40, 40), font=font(13))
    d.rectangle([0, H - 30, W, H], fill=(250, 248, 242, 200))
    d.text((14, H - 24), "Methods vignettes. MODEL = the model's rule; DEMONSTRATED = NurTime 2023, no measurements; "
                         "HYPOTHESIS = literature, not in MR_P10; WHAT-IF = not attested. People and tools: FOR SHOW.",
           fill=(30, 30, 30), font=font(12))


def card(W, H):
    img = Image.new("RGB", (W, H), (28, 30, 34))
    d = ImageDraw.Draw(img)
    d.text((40, 28), "How were the blocks moved and lifted? Methods and their evidence", fill=(240, 240, 240), font=font(26, True))
    y = 84
    for name, tags, title, src in VIGNETTES:
        x = 40
        for t in tags:
            tw = d.textlength(t, font=font(14, True))
            d.rectangle([x, y, x + tw + 10, y + 20], fill=TAGC[t]); d.text((x + 5, y + 2), t, fill=(255, 255, 255), font=font(14, True))
            x += tw + 18
        d.text((x + 6, y + 1), title, fill=(230, 230, 230), font=font(15, True))
        d.text((58, y + 24), src[:150] + ("..." if len(src) > 150 else ""), fill=(190, 190, 190), font=font(12))
        y += 58
    d.text((40, y + 10), "The main build videos show only the MODEL methods. People, clothing, tools and sizes are FOR SHOW.",
           fill=(200, 200, 160), font=font(14))
    return img


def main(W=1280, H=720, fps=24, secs=6.0):
    t0 = time.time()
    R = R2(W, H)
    g = o3d.geometry.TriangleMesh.create_box(400, 400, 0.2).translate([-200, -200, -0.2])
    g.compute_vertex_normals(); g.paint_uniform_color([0.55, 0.55, 0.36])
    R.add_static("ground", g)
    rng = np.random.default_rng(4)
    n = 500
    x, y = rng.uniform(-150, 150, n), rng.uniform(-150, 150, n)
    keep = np.hypot(x, y) > 25
    sz = rng.uniform(1, 3, keep.sum())
    R.add_static("bush", instances(BLOB, np.c_[x[keep], y[keep], 0.3 * sz], np.c_[sz * 1.3, sz * 1.1, sz * 0.8],
                                   np.zeros(keep.sum()), np.array([0.22, 0.30, 0.14])))
    out = os.path.join(HERE, "videos"); os.makedirs(out, exist_ok=True)
    mp4 = os.path.join(out, "methods_v2.mp4")
    proc = ffmpeg_pipe(mp4, W, H, fps)
    c = card(W, H); c.save(os.path.join(out, "methods_v2_card.png"))
    for _ in range(int(9 * fps)):
        proc.stdin.write(c.tobytes())
    k = 0
    for name, tags, title, src in VIGNETTES:
        nf = int(secs * fps)
        for i in range(nf):
            f = i / (nf - 1)
            mesh, extra, (cc, ee) = vignette(name, f, k / fps)
            R.set_dynamic([mesh, *extra])
            img = Image.fromarray(R.render(cc, ee, fov=45.0))
            banner(img, tags, title, src, f)
            proc.stdin.write(img.tobytes())
            if i == int(nf * 0.6):
                img.save(os.path.join(out, f"methods_v2_{name}.png"))
            k += 1
    proc.stdin.close(); proc.wait()
    print(dict(video=mp4, frames=k + int(9 * fps), wall_s=round(time.time() - t0, 1)))


if __name__ == "__main__":
    main()
