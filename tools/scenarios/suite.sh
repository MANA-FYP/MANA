#!/bin/bash
# The scenario suite inside a ROS 2 Jazzy + Gazebo container (the lab's mana-sim-b15g image): build,
# then each case REPS times: launch the SAHARA campus stack headless, drive the case
# (run_case.py), stop. Results in /ws/out/<case>_r<k>/, the report in /ws/out/report.md.
#   env: CASES (default: all, cases.py ORDER), REPS (3), EXTRAS (true), UP_S (45: Gazebo's start)
# Mounts (lab.sh): /ws/src (the repo's src, read-only), /ws/{build,install,log}, /ws/out, /suite
# (this folder), /models (campus models), /assets (stairs and glass weights), /weights (detector),
# /venv_sp (torch).
ros_source() { case $- in *u*) set +u; source "$1"; set -u ;; *) source "$1" ;; esac; }
OUT=/ws/out; SUM=$OUT/summary.txt; touch "$SUM"
ros_source /opt/ros/jazzy/setup.bash
cd /ws && colcon build --packages-up-to mana_sim mana_perception sahara_bringup > "$OUT/build.log" 2>&1 \
  || { echo "FAIL build" | tee -a "$SUM"; tail -30 "$OUT/build.log"; exit 1; }
ros_source /ws/install/setup.bash
CASES=${CASES:-$(python3 -c 'import sys; sys.path.insert(0, "/suite"); from cases import ORDER; print(" ".join(ORDER))')}
PIDS=()
stop_all() {
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null; done
  sleep 3
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null; done
  wait 2>/dev/null; PIDS=()
}
trap stop_all EXIT
start() { local o=$1; shift; setsid "$@" >"$o" 2>&1 & PIDS+=($!); }
WEIGHTS=""
# the stairs classifiers: stairs_plain.pt at 2 % or rgb_mend_s2.pt at 10 %
# (src/mana_sim/docs/sahara_mana.md, "Stairs weights"); stairs_plain.pt alone without the second
if [ -f /assets/stairs_plain.pt ] && [ -f /assets/rgb_mend_s2.pt ]; then
  WEIGHTS="stairs_weights:=/assets/stairs_plain.pt@0.02,/assets/rgb_mend_s2.pt@0.10 torch_path:=/venv_sp"
elif [ -f /assets/stairs_plain.pt ]; then
  WEIGHTS="stairs_weights:=/assets/stairs_plain.pt torch_path:=/venv_sp"
fi
[ -f /weights/yolo26n.pt ] && WEIGHTS="$WEIGHTS detector_weights:=/weights/yolo26n.pt"
[ -f /assets/glass_seg.pt ] && WEIGHTS="$WEIGHTS glass_weights:=/assets/glass_seg.pt"
for rep in $(seq 1 "${REPS:-3}"); do
  for c in $CASES; do
    R=$OUT/${c}_r$rep
    [ -f "$R/result.json" ] && continue  # done in an earlier pass
    mkdir -p "$R"
    read -r WORLD X Y Z YAW LIGHT LIMIT TRAFFIC < <(python3 /suite/cases.py "$c")
    # no_yield: the cars are moved by a traffic node told of no robot, so they never stop for it
    TR=true; [ "$TRAFFIC" = no_yield ] && TR=false
    start "$R/sim.log" ros2 launch mana_sim sahara_campus.launch.py world:="$WORLD" \
      x:="$X" y:="$Y" z:="$Z" yaw:="$YAW" light:="$LIGHT" extras:="${EXTRAS:-true}" \
      traffic:="$TR" stairs_roi_m:="${STAIRS_ROI:-5.0}" models:=/models $WEIGHTS report_log:="$R/reports.csv"
    [ "$TRAFFIC" = no_yield ] && start "$R/traffic.log" python3 -m mana_sim.campus_traffic nobody
    sleep "${UP_S:-45}"
    timeout 14400 python3 /suite/run_case.py --case "$c" --out "$R" --limit "$LIMIT" \
      --extras "${EXTRAS:-true}" > "$R/run.log" 2>&1
    echo "${c}_r$rep $(grep -m1 RESULT "$R/run.log" | cut -c1-400 || tail -2 "$R/run.log")" | tee -a "$SUM"
    grep -i -m5 "traceback\|error" "$R/sim.log" | cut -c1-200 > "$R/errors.txt"
    stop_all; sleep 4
  done
done
python3 /suite/report.py "$OUT" > "$OUT/report.md"
echo done > "$OUT/done.txt"
