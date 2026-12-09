# M1 Vision -> decision core: the ground ahead, as seen by one source.
# Every module report starts with the same two fields: when it was measured, and how far to trust it.
std_msgs/Header header  # stamp: when it was measured; frame_id: the sensor frame
float32 trust           # 0.0 (ignore) to 1.0 (fully trusted)

uint8 CAMERA=0
uint8 DEPTH_CAMERA=1
uint8 CLASSIFIER=3        # ground classifier on the camera image
uint8 DETECTOR=4          # object detector on the camera image
uint8 CLIFF=7             # downward time-of-flight beams at the device's end (a cliff sensor):
                          # FLAT, or DROP with its depth for the floor going down just ahead (a
                          # step down too: never CURB, a step up to the core), needing no light
uint8 source

uint8 FLAT=0
uint8 RAMP=1
uint8 STAIRS_UP=2
uint8 STAIRS_DOWN=3
uint8 CURB=4
uint8 DROP=5
uint8 UNKNOWN=255
uint8 ground

float32 distance_m      # distance to where the ground changes; NaN when it does not change
float32 step_height_m   # height of the step or drop; NaN when not measured
float32 seen_to_m       # how far ahead ground was measured, from the sensor; NaN when unknown

bool behind             # true: seen behind the device (distances go backwards from the sensor),
                        # read while it reverses (core_node rear_sensors); false: ahead

# 3D camera: how far ahead, from the sensor, the device's whole width is seen clear, every strip
# across it seen through and nothing standing in it (mana_perception structure.clear_m); 0 when
# not measured. Ground seen_to_m reads through a gap narrower than the device; this does not
float32 clear_m
