# Decision core -> host: what the host's own controller should do.
std_msgs/Header header

uint8 WHEELS=0
uint8 TRACKS=1
uint8 mode

bool stop               # true overrides mode and speed
float32 speed_limit     # 0.0 to 1.0 of the host's top speed
string reason           # short, for the log and the screen, for example "stairs ahead"

# the way around something in the path (mana_core.steer): a host that steers itself moves over to
# this side, a person hears it. Advice only: stop and speed_limit above still hold
int8 STEER_RIGHT=-1
int8 STEER_NONE=0
int8 STEER_LEFT=1
int8 steer
float32 steer_m         # how far over to that side, in metres, from the 3D camera; 0: not known

# decided for driving backwards, from the sensors behind (core_node rear_sensors); false: forward.
# Do not apply a request decided for one way to a command for the other
bool behind false

# with stop: stand still, without the turn on the spot or the slow reverse a host may allow after a
# stop: what stopped the device is beside or behind it, in the way of those (decision.STILL_LABELS)
bool still false

# the user's own choices as the core holds them (decision.on_command): automatic mode or manual,
# and for manual mode the undercarriage (WHEELS or TRACKS) and the speed (0.25 to 1.0 of the top
# speed). A driver that changes them for a while, as go_to does in a stairwell, puts them back
bool automatic true
uint8 user_mode 0
float32 user_speed 1.0
