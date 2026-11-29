# ESP32 stand-in motor controller (HIL stage 1)

**Untested sketch.** It has not been compiled, flashed or run. It is the starting point for stage 1 of
`docs/hil-plan.md`, which says what it must prove and how it is measured.

What it does: receives the host's wheel and track commands over micro-ROS, echoes them as simulated
feedback, and switches a `MOTORS_ON` pin off when the heartbeat or the commands stop for 0.2 s. It publishes `/hil/status` at 20 Hz from a timer, with or without commands, and ignores a command whose sequence number (`linear.z`) is not above the last accepted one on that topic (a replay). Limit: the numbers are forgotten when the watchdog trips (the bridge starts again from 1), so one old command still in flight after a trip is accepted once; it cannot turn the motors on, since re-arming needs zero commands, but a non-zero one keeps the board in the re-arm state.

## Needs

- An ESP32 board that the micro-ROS component supports (ESP32, S2, S3, C3 or C6; the team has C6 boards).
- ESP-IDF v5.4 or v5.5 (the component's README names these), on a PC that is not the laptop:
  the lab PC, or a podman container with the Espressif IDF image.
- The micro-ROS component for ROS 2 Jazzy: its `jazzy` branch, not `rolling`.
- A 10 kohm pull-down from GPIO 2 to ground, so a reset or an unpowered board reads "off". GPIO 2 is not a strapping pin of the ESP32-C6 (GPIO 4, 5, 8, 9 and 15 are, per the ESP-IDF GPIO reference); if you move `MOTORS_ON`, avoid those, GPIO 12 and 13 (USB), 16 and 17 (UART0) and 24 to 30 (flash).

## Build and flash

```
. $IDF_PATH/export.sh
cd firmware/esp32_hil
git clone -b jazzy https://github.com/micro-ROS/micro_ros_espidf_component components/micro_ros_espidf_component
idf.py set-target esp32c6          # or the board you have
idf.py menuconfig                  # micro-ROS Settings: Wi-Fi name and password, agent IP, port 8888
idf.py build flash monitor
```

`components/` is not committed. If `idf.py build` fails on a missing header or helper, compare
`main/main.c` with the component's `examples/int32_publisher`.

## Run the agent on the PC

```
podman run -it --rm --net=host microros/micro-ros-agent:jazzy udp4 --port 8888 -v6
```

The image tag is a guess: use the tag the micro-ROS agent project publishes for Jazzy. With
`--net=host` the agent shares the PC's network. Then `ros2 topic list` should show `/hil/status` and
the two feedback topics.

## Not in this sketch

- The PC side (bridge node and test script): see "PC side" in `docs/hil-plan.md`.
- Serial transport (`int32_publisher_custom_transport` in the component shows how). Use it to tell
  the Wi-Fi delay from the rest of the path.
- A real motor driver. `MOTORS_ON` only drives an LED or a logic analyser input at this stage.
