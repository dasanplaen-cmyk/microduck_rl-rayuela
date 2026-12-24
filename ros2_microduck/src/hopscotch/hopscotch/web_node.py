"""Control panel for the browser: buttons to send the duck to a square or home,
the camera, and the state of its calibration.

It only publishes the topics the keyboard teleop and ``ros2 topic pub`` use, so
it can be left out (``enable_web:=false``). The HTTP part is in web_server.py.
"""

import math
from pathlib import Path
import random
import threading

from ament_index_python.packages import get_package_share_directory
import cv2
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Empty, Int32, String

from hopscotch import board_geometry, ros_utils
from hopscotch.web_server import VIEWS, WebServer
from hopscotch_msgs.msg import CameraStatus

JPEG_WIDTH = 960
JPEG_QUALITY = 80
# Older than this, a value is not shown as current.
STALE_S = 1.5
# The kick tables are measured from HOME, facing down the board.
KICK_FROM_HOME_M = 0.12
KICK_FROM_HOME_RAD = math.radians(20.0)
# Kicked the moment it gets home, still swaying from the walk, the duck sent 8
# of 12 balls to the wrong square; after standing for a second, 1 of 16.
KICK_SETTLE_S = 1.0
# How far "bump the camera" moves it (simulation): m, and rad about its own
# x right, y up, z back.
BUMP_M = (0.12, 0.10, 0.10)
BUMP_RAD = (0.04, 0.04, 0.08)


class HopscotchWebNode(Node):
    def __init__(self):
        super().__init__("hopscotch_web_node")
        host = self.declare_parameter("host", "127.0.0.1").value
        port = self.declare_parameter("port", 8080).value

        # Written by the ROS thread, read by the HTTP ones.
        self._lock = threading.Lock()
        self._latest: dict = {}  # name -> (time received, message)
        self._jpegs: dict = {}   # view -> (message it was made from, bytes)
        self._standing_since: float | None = None

        self.go_pub = self.create_publisher(Int32, "/hopscotch/go_to_square", 10)
        self.home_pub = self.create_publisher(Bool, "/hopscotch/go_home", 10)
        self.behavior_pub = self.create_publisher(String, "/hopscotch/behavior_cmd", 10)
        self.recalibrate_pub = self.create_publisher(Empty, "/hopscotch/recalibrate", 10)
        self.camera_offset_pub = self.create_publisher(Twist, "/hopscotch/sim/camera_offset", 10)

        self._listen("pose", PoseStamped, "/hopscotch/duck_pose", 10)
        self._listen("policy", String, "/hopscotch/current_policy", 10)
        self._listen("ball", PointStamped, "/hopscotch/ball/position", 10)
        self._listen("activity", String, "/hopscotch/activity", ros_utils.latched_qos())
        self._listen("camera", CameraStatus, "/hopscotch/camera_status", ros_utils.latched_qos())
        for view in VIEWS:
            self._listen(view, Image, f"/hopscotch/{view}_camera/image_raw", qos_profile_sensor_data)

        page = Path(get_package_share_directory("hopscotch")) / "web"
        try:
            self._server = WebServer(self, page, host, port)
        except OSError as error:
            raise SystemExit(f"Control panel: cannot use {host}:{port} ({error.strerror}). "
                             f"Choose another with web_port:=N") from error
        shown = "localhost" if host in ("127.0.0.1", "0.0.0.0", "") else host
        self.get_logger().info(f"Control panel: http://{shown}:{self._server.port}")
        if host not in ("127.0.0.1", "localhost", "::1"):
            self.get_logger().warn("Anybody on this network can open the panel and move the duck")

    def _listen(self, name: str, msg_type, topic: str, qos) -> None:
        def store(msg) -> None:
            now = self._now()
            with self._lock:
                self._latest[name] = (now, msg)
                if name == "policy":
                    if msg.data != "standing":
                        self._standing_since = None
                    elif self._standing_since is None:
                        self._standing_since = now
        self.create_subscription(msg_type, topic, store, qos)

    def _now(self) -> float:
        return ros_utils.seconds(self.get_clock().now())

    def _get(self, name: str, max_age: float = math.inf):
        with self._lock:
            stamp, msg = self._latest.get(name, (-math.inf, None))
        return msg if self._now() - stamp <= max_age else None

    # ── web_server.Backend ───────────────────────────────────────────────────

    def board(self) -> dict:
        cx, cy = board_geometry.SKY_CENTER
        return {
            "squares": [
                {"id": n, "x": [x0, x1], "y": [y0, y1]}
                for n, x0, x1, y0, y1 in board_geometry.SQUARES
            ],
            "sky": {"id": board_geometry.SKY_ID, "x": cx, "y": cy,
                    "radius": board_geometry.SKY_RADIUS},
            "home": list(board_geometry.HOME_POSITION),
            "fiducials": [
                {"name": name, "x": x, "y": y, "rgb": list(rgb)}
                for name, (x, y, rgb) in board_geometry.FIDUCIALS.items()
            ],
        }

    def state(self) -> dict:
        pose = self._get("pose", STALE_S)
        ball = self._get("ball", STALE_S)
        activity = self._get("activity")
        policy = self._get("policy", STALE_S)
        duck = None
        if pose is not None:
            p, q = pose.pose.position, pose.pose.orientation
            duck = {"x": p.x, "y": p.y, "yaw": ros_utils.yaw_from_quat(q.x, q.y, q.z, q.w)}
        return {
            "duck": duck,
            "ball": None if ball is None else {"x": ball.point.x, "y": ball.point.y},
            "activity": None if activity is None else activity.data,
            "policy": None if policy is None else policy.data,
            "kick": self._kick_readiness(duck),
            "camera": self._camera_state(),
            # Only the simulator's bridge listens to this one.
            "simulated": self.camera_offset_pub.get_subscription_count() > 0,
        }

    def _kick_readiness(self, duck: dict | None) -> str:
        """away: not at home, facing the board; settling: just got there; ready."""
        if (duck is None
                or math.dist((duck["x"], duck["y"]), board_geometry.HOME_POSITION) > KICK_FROM_HOME_M
                or abs(duck["yaw"]) > KICK_FROM_HOME_RAD):
            return "away"
        since = self._standing_since
        if since is None or self._now() - since < KICK_SETTLE_S:
            return "settling"
        return "ready"

    def _camera_state(self) -> dict | None:
        status = self._get("camera")
        if status is None or self._get("angled", STALE_S) is None:
            return None
        p = status.pose.position

        def number(value: float) -> float | None:
            return float(value) if math.isfinite(value) else None

        return {
            "state": status.state,
            "visible": list(status.visible_fiducials),
            "used": list(status.used_fiducials),
            "error_px": number(status.error_px),
            "duck_error_m": number(status.duck_error_m),
            "position": [p.x, p.y, p.z],
            "calibrations": status.calibrations,
        }

    def jpeg(self, view: str) -> bytes | None:
        msg = self._get(view, STALE_S)
        if msg is None or msg.encoding != "rgb8":
            return None
        with self._lock:
            made_from, data = self._jpegs.get(view, (None, b""))
        if made_from is msg:
            return data
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        if msg.width > JPEG_WIDTH:
            height = round(msg.height * JPEG_WIDTH / msg.width)
            rgb = cv2.resize(rgb, (JPEG_WIDTH, height), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return None
        with self._lock:
            self._jpegs[view] = (msg, encoded.tobytes())
            return self._jpegs[view][1]

    def command(self, request: dict) -> str:
        action = request.get("action")
        if action in ("go_to_square", "kick_to_square"):
            square = request.get("square")
            # bool is an int in Python: true would be square 1.
            if type(square) is not int or not 1 <= square <= board_geometry.SKY_ID:
                raise ValueError(f"There is no square {square!r}")
            if action == "go_to_square":
                self.go_pub.publish(Int32(data=square))
                return f"Going to square {square}"
            readiness = self.state()["kick"]
            if readiness == "away":
                raise ValueError("The duck kicks from home: send it home first")
            if readiness == "settling":
                raise ValueError("The duck is not steady yet: try again in a second")
            self.behavior_pub.publish(String(data=f"kick_square:{square}"))
            return f"Kicking the ball to square {square}"
        if action == "go_home":
            self.home_pub.publish(Bool(data=True))
            return "Going home"
        if action == "stop":
            self.behavior_pub.publish(String(data="stop"))
            return "Stopped"
        if action == "recalibrate":
            self.recalibrate_pub.publish(Empty())
            return "Calibrating the camera again"
        if action in ("bump_camera", "restore_camera"):
            offset = Twist()
            if action == "bump_camera":
                p, r = offset.linear, offset.angular
                p.x, p.y, p.z = (random.uniform(-1.0, 1.0) * m for m in BUMP_M)
                r.x, r.y, r.z = (random.uniform(-1.0, 1.0) * m for m in BUMP_RAD)
            self.camera_offset_pub.publish(offset)
            return "Camera bumped" if action == "bump_camera" else "Camera put back"
        raise ValueError(f"Unknown action {action!r}")

    def destroy_node(self) -> bool:
        self._server.close()
        return super().destroy_node()


def main(args=None):
    ros_utils.spin_node(HopscotchWebNode, args)


if __name__ == "__main__":
    main()
