#!/bin/bash
# The scenario suite on the lab PC, in a container (podman, image mana-sim-b15g), through the lab's
# Gazebo slot lock:
#   NAME=night CASES="glass_night corridor_night" REPS=3 \
#     bash ~/sim/scripts/gz_slot.sh bash ~/sim/g4_repo/tools/scenarios/lab.sh
# Env: REPO (~/sim/g4_repo: src and tools/scenarios), WS (~/sim/ws_g4_$NAME), OUT (~/sim/g4_out/$NAME),
# CASES, REPS, EXTRAS, STAIRS_ROI (the stairs classifiers' reach: 5.0; the game's 0), GPU (1: Gazebo renders on the GPU, EGL; 0: on the CPU), CPUS (6),
# DOMAIN (ROS_DOMAIN_ID, 64), PART (GZ_PARTITION, g4).
set -u
REPO=${REPO:-$HOME/sim/g4_repo}; NAME=${NAME:-x}; WS=${WS:-$HOME/sim/ws_g4_$NAME}
OUT=${OUT:-$HOME/sim/g4_out/$NAME}
mkdir -p "$WS/build" "$WS/install" "$WS/log" "$OUT"
cp "$REPO/commit.txt" "$OUT/commit.txt" 2>/dev/null
NV_ARGS=""
if [ "${GPU:-1}" = 1 ] && [ -f "$HOME/sim/scripts/b15g_nv.sh" ]; then
  source "$HOME/sim/scripts/b15g_nv.sh"
fi
exec nice -n 10 podman run --rm --name "g4_suite_$NAME" --cpus "${CPUS:-6}" --shm-size 1g \
  $NV_ARGS -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=2 \
  -e ROS_DOMAIN_ID="${DOMAIN:-64}" -e GZ_PARTITION="${PART:-g4}_$NAME" -e GZ_IP=127.0.0.1 \
  -e CASES="${CASES:-}" -e REPS="${REPS:-3}" -e EXTRAS="${EXTRAS:-true}" -e STAIRS_ROI="${STAIRS_ROI:-5.0}" -e UP_S="${UP_S:-45}" \
  -e PYTHONUNBUFFERED=1 \
  -v "$REPO/src:/ws/src:ro" -v "$WS/build:/ws/build" -v "$WS/install:/ws/install" \
  -v "$WS/log:/ws/log" -v "$OUT:/ws/out" -v "$REPO/tools/scenarios:/suite:ro" \
  -v "$HOME/sim/b12w_models:/models:ro" -v "$HOME/mana_live_assets:/assets:ro" \
  -v "$HOME/b3d_data/weights/weights:/weights:ro" \
  -v "$HOME/MANA/.venv/lib/python3.12/site-packages:/venv_sp:ro" \
  mana-sim-b15g bash /suite/suite.sh
