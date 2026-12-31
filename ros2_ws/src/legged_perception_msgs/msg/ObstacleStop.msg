# Advisory only. Treat a missing or old message exactly like stop = true.
std_msgs/Header header        # stamp of the depth image that was used
bool stop                     # true: do not move forward
bool valid                    # false: the sensor data cannot be trusted (stop is then always true)
float32 nearest_distance      # metres from the robot's front, inf if nothing was found
float32 stop_distance         # metres, the distance at which stop is requested
string reason                 # clear, obstacle, dropoff, unseen, blind_latch, releasing, invalid_*
