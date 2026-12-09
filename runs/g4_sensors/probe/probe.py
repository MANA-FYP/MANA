import struct
import time

from gz.msgs10.image_pb2 import Image
from gz.msgs10.laserscan_pb2 import LaserScan
from gz.transport13 import Node

got = {}


def img(name):
    def cb(m):
        n = m.width * m.height
        v = struct.unpack(f"{n}f", m.data[: 4 * n])
        got[name] = round(v[(m.height // 2) * m.width + m.width // 2], 2)

    return cb


node = Node()
node.subscribe(Image, "/p/dmask", img("depth_with_mask"))
node.subscribe(Image, "/p/dplain", img("depth_no_mask"))
node.subscribe(Image, "/p/rgbd/depth_image", img("rgbd_depth_with_mask"))
node.subscribe(
    LaserScan, "/p/lmask", lambda m: got.__setitem__("lidar_with_mask", round(m.ranges[1], 2))
)
t = time.time()
while len(got) < 4 and time.time() - t < 120:
    time.sleep(0.5)
print("PROBE", got, "(glass at 2 m, wall at 4.9 m)")
