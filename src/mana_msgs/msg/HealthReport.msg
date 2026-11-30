# Battery and drive -> decision core: whether the device can still be driven (the plan's battery,
# actuator and system health). A fault or overcurrent stops it; a hot motor or a nearly flat
# battery slows it. The hardware e-stop is not part of this.
std_msgs/Header header  # stamp: when it was measured
float32 trust           # 0.0 (ignore) to 1.0 (fully trusted)

float32 battery         # charge left, 0.0 to 1.0; read only when battery_known
bool battery_known     # false (the default): battery was not measured, so it is not read as empty
bool actuator_fault     # a motor or its driver reports a fault
bool motor_hot          # a motor is over its temperature limit
bool overcurrent        # a motor draws more than its limit (overload, a jam)
