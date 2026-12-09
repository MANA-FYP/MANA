# M1 Vision -> decision core: the nearest obstacle in the path, as seen by one source.
std_msgs/Header header  # stamp: when it was measured; frame_id: the sensor frame
float32 trust           # 0.0 (ignore) to 1.0 (fully trusted)

uint8 CAMERA=0
uint8 DEPTH_CAMERA=1
uint8 LIDAR=2
uint8 CLASSIFIER=3        # ground classifier on the camera image
uint8 DETECTOR=4          # object detector on the camera image
uint8 SURROUND=5          # all round the footprint: a host's side 3D cameras and lidar, fused by its
                          # adapter; distance_m from the device's front (label "close beside": alongside)
uint8 STAIR_REAR=6        # behind a stair climber in its climbing posture: the sensors it has for that
                          # (SAHARA's backrest 3D camera and levelled lidar), fused by its adapter;
                          # distance_m from the device's end, as SURROUND's
uint8 CLIFF=7             # ground only (GroundReport.CLIFF); listed so the codes stay one list
uint8 ULTRASONIC=8        # an ultrasonic ring: the nearest echo in a cone, glass included (the 3D
                          # camera and the lidar see through glass); distance_m from its sensor
uint8 source

string label            # detector class, for example "person"; empty when the type is unknown
float32 distance_m
float32 bearing_rad     # angle from straight ahead, positive to the left (REP 103)
bool behind             # true: behind the device, as in GroundReport
# how long the straight face is that the nearest return lies on (a wall, the wall beside a door
# frame), as its 3D camera or lidar measured it; 0 when not on one or not measured (a person, a pole)
float32 surface_m
