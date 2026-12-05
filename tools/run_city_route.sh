#!/bin/bash
# The whole city route in automatic mode (#382): brings up the world, SAHARA, the core and
# Nav2, waits until the wheel controller is really active (relaunching up to three times, the
# controller spawner can lose its race on a loaded laptop), then drives the legs given, or all.
# bring up the city + SAHARA + core + nav2, gate on the controllers, then drive the legs given
# usage: run382.sh OUTDIR [legs...]
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-48} GZ_PARTITION=${GZ_PARTITION:-mana_city_run}
OUT=$1; shift
LEGS=("$@")
mkdir -p "runs/$OUT"
python3 -m mana_sim.city --start street > /tmp/city382.sdf

down() {
  # killing the launch is not enough: a launch that dies mid-teardown orphans its nodes, and
  # a second odometry or tf publisher tears Nav2's tf tree apart (seen on this route)
  pkill -f "gz sim.*sahara_" 2>/dev/null
  pkill -f "ros2 launch mana_sim" 2>/dev/null
  pkill -f "install/mana_sim/lib|install/mana_perception/lib|install/mana_core/lib|install/sahara_bringup/lib" 2>/dev/null
  pkill -f "ros_gz_bridge|robot_state_publisher|static_transform_publisher" 2>/dev/null
}

up() {
  ros2 launch mana_sim world.launch.py world:=/tmp/city382.sdf chair:=sahara driver:=true headless:=true > "runs/$OUT/world.log" 2>&1 &
  W=$!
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
  kill $W 2>/dev/null
  sleep 2
  down
  sleep 8
done
if [ $ok -ne 0 ]; then echo "BRINGUP FAILED after 3 tries"; exit 2; fi
echo "bring-up ok on try $try"

ros2 run mana_core core_node --ros-args --params-file /tmp/mana_sim_1000/core_sahara.yaml > "runs/$OUT/core.log" 2>&1 &
C=$!
ros2 launch mana_sim autopilot.launch.py params:=$(ros2 pkg prefix mana_sim)/share/mana_sim/config/nav2_sahara.yaml map:=runs/city.yaml > "runs/$OUT/nav2.log" 2>&1 &
N=$!
ros2 topic echo --csv /ground > "runs/$OUT/ground.csv" 2>&1 &
E=$!
timeout 14400 python3 -u tools/route_drive.py --out "runs/$OUT/trace.json" ${LEGS:+--legs "${LEGS[@]}"} > "runs/$OUT/drive.log" 2>&1
R=$?
echo "runner exit $R"
kill $E $N $C $W 2>/dev/null
sleep 4
down
exit 0
