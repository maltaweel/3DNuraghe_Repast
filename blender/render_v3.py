"""Driver for the combined_v3 3D frames: runs Blender (anim_v3.py) on the next missing frames, in the foreground,
for at most --budget seconds per call (resume by calling again). Logs wall time and peak RSS per Blender process.

  python3 -I blender/render_v3.py --step 2 --budget 540          # draft: every 2nd frame (12 fps), 720p

The Blender executable is taken from the BLENDER environment variable (default: `blender` on PATH).
"""
import argparse, json, os, resource, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER", "blender")   # Blender 5.2.5 executable; set BLENDER=/path/to/blender if not on PATH
ap = argparse.ArgumentParser()
ap.add_argument("--step", type=int, default=2)
ap.add_argument("--budget", type=float, default=540)
ap.add_argument("--segs", default="ZSM")
ap.add_argument("--outdir", default=os.path.join(HERE, "out", "v3_frames"))
ap.add_argument("--samples", default="Z:5,S:5,M:6")
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--w", type=int, default=1280)
ap.add_argument("--h", type=int, default=720)
ap.add_argument("--final", action="store_true", help="accurate denoising (prefilter ACCURATE) instead of FAST")
a = ap.parse_args()
samples = dict(x.split(":") for x in a.samples.split(","))
idx = json.load(open(os.path.join(HERE, "data", "v3", "index.json")))
logf = os.path.join(a.outdir, "render_log.txt")
os.makedirs(a.outdir, exist_ok=True)
t0 = time.time()
total_left = 0
for seg in a.segs:
    n = idx[seg]["n"]
    missing = [f for f in range(0, n, a.step) if not os.path.exists(os.path.join(a.outdir, seg, f"f{f:04d}.png"))]
    total_left += len(missing)
for seg in a.segs:
    n = idx[seg]["n"]
    missing = [f for f in range(0, n, a.step) if not os.path.exists(os.path.join(a.outdir, seg, f"f{f:04d}.png"))]
    if not missing:
        continue
    left = a.budget - (time.time() - t0)
    if left < 90:
        break
    cmd = [BLENDER, "-b", "-t", str(a.threads), "-P", os.path.join(HERE, "anim_v3.py"), "--", "--seg", seg,
           "--start", str(missing[0]), "--step", str(a.step), "--outdir", a.outdir, "--samples", samples[seg],
           *([] if a.final else ["--fast-denoise"]), "--budget", str(left - 25), "--w", str(a.w), "--h", str(a.h)]
    ts = time.time()
    with open(os.path.join(a.outdir, f"blender_{seg}.log"), "a") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=left + 60)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    done = sum(1 for f in missing if os.path.exists(os.path.join(a.outdir, seg, f"f{f:04d}.png")))
    msg = (f"{time.strftime('%H:%M:%S')} seg {seg} rc {rc} frames {done} wall {time.time() - ts:.0f}s "
           f"({(time.time() - ts) / max(done, 1):.1f} s/frame incl. setup) peak RSS so far {ru.ru_maxrss / 1048576:.2f} GB")
    print(msg, flush=True)
    open(logf, "a").write(msg + "\n")
left = 0
for seg in a.segs:
    n = idx[seg]["n"]
    left += sum(1 for f in range(0, n, a.step) if not os.path.exists(os.path.join(a.outdir, seg, f"f{f:04d}.png")))
print(f"frames still missing: {left}", flush=True)
