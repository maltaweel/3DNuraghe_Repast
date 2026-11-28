"""Run a command, report wall time and peak RSS of the child (stand-in for /usr/bin/time -v, absent here).
  python3 -I blender/timed.py <log> <cmd...>"""
import resource, subprocess, sys, time
log = sys.argv[1]; t0 = time.time()
with open(log, "w") as f:
    rc = subprocess.call(sys.argv[2:], stdout=f, stderr=subprocess.STDOUT)
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
msg = f"exit {rc}  wall {time.time() - t0:.1f} s  user {ru.ru_utime:.0f} s  peak RSS {ru.ru_maxrss / 1024 / 1024:.2f} GB"
open(log, "a").write("\n" + msg + "\n"); print(msg)
sys.exit(rc)
