#!/bin/bash
# The whole city route in automatic mode (#382): brings up the world, SAHARA, the core and
# Nav2, waits until the wheel controller is really active (relaunching up to three times, the
# controller spawner can lose its race on a loaded laptop), then drives the legs given, or all.
# bring up the city + SAHARA + core + nav2, gate on the controllers, then drive the legs given
# usage: tools/run_city_route.sh OUTDIR [legs...]
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-48} GZ_PARTITION=${GZ_PARTITION:-mana_city_run}
OUT=$1; shift
LEGS=("$@")
mkdir -p "runs/$OUT"
python3 -m mana_sim.city --start street > /tmp/city382.sdf

GROUPS_=()  # the process groups this run started (setsid): only these are ever killed
start() {  # start "$@" in a process group of its own, in the background, and remember it
  setsid "$@" &
  GROUPS_+=($!)
}
down() {
  # killing the launch is not enough: a launch that dies mid-teardown orphans its nodes, and
  # a second odometry or tf publisher tears Nav2's tf tree apart (seen on this route). The
  # orphans keep their process group, so killing each group this run started takes them too,
  # and nothing of another session on a shared machine is touched
  for g in "${GROUPS_[@]}"; do kill -- "-$g" 2>/dev/null; done
  sleep 2
  for g in "${GROUPS_[@]}"; do kill -9 -- "-$g" 2>/dev/null; done
  GROUPS_=()
}

up() {
  start ros2 launch mana_sim world.launch.py world:=/tmp/city382.sdf chair:=sahara driver:=true headless:=true > "runs/$OUT/world.log" 2>&1
  for i in $(seq 1 24); do
    sleep 5
    if timeout 10 ros2 control list_controllers 2>/dev/null | grep -q "wheel_controller.*active"; then
      return 0
    fi
    if grep -q "Failed to activate controller" "runs/$OUT/world.log"; then
      return 1
    fi
  done
  return 1
}

ok=1
for try in 1 2 3; do
  if up; then ok=0; break; fi
  echo "bring-up try $try failed; relaunching" >> "runs/$OUT/world.log"
  down
  sleep 8
done
if [ $ok -ne 0 ]; then echo "BRINGUP FAILED after 3 tries"; exit 2; fi
echo "bring-up ok on try $try"

[ -f runs/city.yaml ] || python3 -m mana_sim.city_map --out runs/city
start ros2 run mana_core core_node --ros-args --params-file "/tmp/mana_sim_$(id -u)/core_sahara.yaml" > "runs/$OUT/core.log" 2>&1
start ros2 launch mana_sim autopilot.launch.py params:=$(ros2 pkg prefix mana_sim)/share/mana_sim/config/nav2_sahara.yaml map:=runs/city.yaml > "runs/$OUT/nav2.log" 2>&1
start ros2 topic echo --csv /ground > "runs/$OUT/ground.csv" 2>&1
timeout 14400 python3 -u tools/route_drive.py --out "runs/$OUT/trace.json" ${LEGS:+--legs "${LEGS[@]}"} > "runs/$OUT/drive.log" 2>&1
R=$?
echo "runner exit $R"
down
exit $R
