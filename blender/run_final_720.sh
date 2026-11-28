#!/usr/bin/env bash
# Final 720p render, 32 samples, accurate denoise. Even frames first (step 2), then the rest.
# Run from anywhere; works in the repository root (the parent of blender/).
# Environment: BLENDER (Blender executable, default `blender`), THREADS (Cycles threads, default 10),
#              OUTDIR (frame folder, default blender/out/v3_final_720), BUDGET (seconds per render_v3 call, default 1200).
# Pause: touch PAUSE in the outdir (checked between slices). Stop: touch STOP.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
O=${OUTDIR:-blender/out/v3_final_720}; mkdir -p "$O"
THREADS=${THREADS:-10}; BUDGET=${BUDGET:-1200}
echo $$ > "$O/run.pid"
for STEP in 2 1; do
  while true; do
    [ -f "$O/STOP" ] && { echo "$(date +%T) stop flag" >> "$O/run_driver.log"; exit 0; }
    while [ -f "$O/PAUSE" ]; do sleep 60; done
    out=$(python3 -I blender/render_v3.py --step $STEP --budget "$BUDGET" --samples Z:32,S:32,M:32 --threads "$THREADS" --final --outdir "$O" 2>&1 | tail -3)
    echo "$(date +%T) step $STEP: $out" >> "$O/run_driver.log"
    left=$(python3 - <<PY
import json,os
O="$O"; idx=json.load(open("blender/data/v3/index.json"))
print(sum(1 for s in "ZSM" for f in range(0,idx[s]["n"],$STEP) if not os.path.exists(os.path.join(O,s,f"f{f:04d}.png"))))
PY
)
    echo "$(date +%T) step $STEP left $left" >> "$O/run_driver.log"
    [ "$left" = 0 ] && break
  done
done
echo "$(date +%T) ALL DONE" >> "$O/run_driver.log"
