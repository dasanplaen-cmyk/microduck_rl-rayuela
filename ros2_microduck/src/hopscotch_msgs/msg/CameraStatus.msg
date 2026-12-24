# Calibration of the board camera, worked out by vision_node.
string SEARCHING=searching    # no calibration yet
string CALIBRATED=calibrated
string MOVING=moving          # it moved: waiting for it to stop
string LOST=lost              # it cannot be calibrated from this view

std_msgs/Header header
string state
string[] visible_fiducials    # in the last image
string[] used_fiducials       # the calibration is based on these
float32 error_px              # largest reprojection error of a fiducial
float32 duck_error_m          # duck seen vs reported position; NaN if not seen
geometry_msgs/Pose pose       # optical frame in the world, when calibrated
uint32 calibrations           # how many times it has been calibrated
