#!/usr/bin/env bash
# Headless Open3D: Mesa EGL (libegl1 + libegl-mesa0 from Debian, extracted into .venv/egl; nothing installed
# system-wide) on the llvmpipe software rasteriser. Usage: ./o3d_env.sh <command...>
HERE="$(cd "$(dirname "$0")" && pwd)"
EGL="$HERE/.venv/egl"
export LD_LIBRARY_PATH="$EGL/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_DIRS="$EGL/usr/share/glvnd/egl_vendor.d"
export EGL_PLATFORM=surfaceless
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/o3d-xdg-$$}"; mkdir -p "$XDG_RUNTIME_DIR"; chmod 700 "$XDG_RUNTIME_DIR"
export LP_NUM_THREADS="${LP_NUM_THREADS:-8}"
exec "$@"
