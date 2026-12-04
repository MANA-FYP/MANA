# Audio sensors -> decision core: a siren or a horn heard (#47).
# A sound has no distance, and one sound alone is no proof of danger, so this never stops the
# device: the core only slows down while no other rule is acting, and says what it heard.
std_msgs/Header header  # stamp: the end of the window it was heard over
float32 trust           # 0.0 (ignore) to 1.0 (fully trusted): the sensor, as for every report

uint8 SIREN=0           # an emergency vehicle's siren
uint8 HORN=1            # a vehicle horn
uint8 kind

float32 confidence      # the tagger's score for this kind, 0 to 1; the core has a floor for each
float32 bearing_rad     # 0 ahead, positive to the left; NaN when the source's direction is unknown
