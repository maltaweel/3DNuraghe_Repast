#!/usr/bin/env bash
# Prototype pipeline: model runs (Repast4py) -> event logs -> Open3D replays (MP4 + PNG stills).
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
for s in webster coop_h3 ugas_h6; do $PY nuraghe_abm.py --scenario "$s"; done
# zoom-in examples: block-level re-runs of two sites of the island run (seed 1)
$PY nuraghe_abm.py --site-gid 1961     # single tower, NID1504100
$PY nuraghe_abm.py --site-gid 4362     # three towers, NID0643800
R="./o3d_env.sh $PY render3d.py"
for s in webster coop_h3 ugas_h6 site_gid1961 site_gid4362; do $R "output/$s"; done
$R output/webster --color crew
$R --compare output/webster output/coop_h3 output/ugas_h6
# v2: real terrain, workers, tools, villages, methods vignettes, island zoom
./o3d_env.sh $PY render_v2.py output/site_gid4362
./o3d_env.sh $PY render_v2.py output/webster
./o3d_env.sh $PY methods_v2.py
./o3d_env.sh $PY zoom_island.py --gid 4362
