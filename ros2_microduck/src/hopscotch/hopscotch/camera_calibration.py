"""Where the board camera is, worked out from what it sees, and re-worked out
every time somebody moves it. ROS-free (numpy + OpenCV).

Two sources, both with known world positions:

* the four coloured fiducials (board_geometry.FIDUCIALS), flat on the floor;
* the duck, whose position the robot reports. Its orange feet are easy to find
  in the image.

Four fiducials give the camera pose with redundancy, so a wrong match shows up
as reprojection error. A knock easily pushes one of them out of the image, and
three points admit up to four camera poses: the duck tells which one is real,
because only there it appears where the robot says it is. If two still fit, the
one nearest to where the camera was before wins (a knock moves it by
centimetres, the false poses are 0.3 m away or more), and the duck keeps
checking it as it walks. With fewer than three fiducials there is no
calibration, and nothing here pretends otherwise.

``CalibrationMonitor`` runs on every frame and is what notices the movement.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import combinations, product
import math

import cv2
import numpy as np

from hopscotch import board_geometry

# Fiducial detection: any saturated colourful blob, then classified by nearest
# RGB match against board_geometry.FIDUCIALS. The mask excludes the board's
# near-white/gray lines and plate (low saturation).
FIDUCIAL_HSV_LOW = np.array([0, 100, 100])
FIDUCIAL_HSV_HIGH = np.array([180, 255, 255])
FIDUCIAL_RADIUS_M = 0.025
# The simulated discs are 4 mm thick, and part of their rim is in view. Taking
# them as flat shifts the far end of the board by 8 mm. Set it to 0 for printed
# markers.
FIDUCIAL_HEIGHT_M = 0.003
FIDUCIAL_MIN_AREA = 20
# The discs are 5 cm wide: 60-700 px at this camera's distances. The ceiling
# keeps coloured scenery (a wall, the grass) from standing in for one.
FIDUCIAL_MAX_AREA = 3000
# Reject ambiguous colour matches (e.g. the orange ball or the light-purple
# home marker): the 4 fiducial colours are far apart in RGB, so a real match is
# always well under this.
FIDUCIAL_MATCH_MAX_DIST = 80.0
# Scenery can share a fiducial's colour, so keep a few candidates per colour
# and let the geometry choose.
MAX_CANDIDATES = 3

# A pose is accepted when every fiducial lands this close to where it was seen,
# and its blob is as big as a disc would look from there. The size is what
# catches a disc half hidden under the duck, whose centroid is off.
MAX_REPROJECTION_PX = 3.0
AREA_RATIO_RANGE = (0.6, 1.6)
# Four that agree on a pose are hardly a coincidence, and from afar a disc is a
# few pixels, so its area says less.
AREA_RATIO_RANGE_FOUR = (0.4, 2.0)
MIN_CAMERA_HEIGHT_M = 0.3

# The duck's feet and beak. The ball is the same orange, but round and convex.
ORANGE_HSV_LOW = np.array([5, 120, 120])
ORANGE_HSV_HIGH = np.array([25, 255, 255])
DUCK_MIN_AREA = 15
# The feet are up to this far from the point under the trunk.
DUCK_MATCH_M = 0.09
# A calibration on three fiducials is dropped when the duck stays this far from
# where the robot says it is, for this long: it was the wrong pose.
DUCK_WRONG_M = 0.20
DUCK_WRONG_S = 2.0
# Two poses closer than this are the same one.
SAME_CAMERA_M = 0.03

# The camera has moved when the fiducials are, on the median, this far from
# where the calibration puts them, for this many frames in a row. The median
# lets one of them be covered or mistaken.
MOVED_PX = 2.5
MOVED_FRAMES = 3
# It has stopped when no fiducial moves more than this for this long.
STILL_PX = 1.0
STILL_S = 0.5
STILL_MIN_FRAMES = 4
# Nothing to see at all for this long: covered, or pointing elsewhere.
BLIND_S = 1.0

SEARCHING, CALIBRATED, MOVING, LOST = "searching", "calibrated", "moving", "lost"


@dataclass
class Intrinsics:
    """Pinhole camera, with an optional plumb-bob distortion."""

    k: np.ndarray
    d: np.ndarray = field(default_factory=lambda: np.zeros(5))

    @classmethod
    def simulated(cls) -> Intrinsics:
        fx, fy, cx, cy = board_geometry.camera_intrinsics()
        return cls(np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]))

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        return cv2.undistort(frame, self.k, self.d) if np.any(self.d) else frame


@dataclass
class Blob:
    centre: tuple[float, float]
    area: float


@dataclass
class Calibration:
    """World -> camera (optical axes: x right, y down, z forward)."""

    rotation: np.ndarray
    translation: np.ndarray
    k: np.ndarray
    fiducials: tuple[str, ...]
    error_px: float
    # Distance between where the camera sees the duck and where the robot says
    # it is; NaN when the duck was not found.
    duck_error_m: float = math.nan

    @property
    def position(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in -self.rotation.T @ self.translation)

    @property
    def quaternion(self) -> tuple[float, float, float, float]:
        """Orientation of the optical frame in the world, (x, y, z, w)."""
        rotvec = cv2.Rodrigues(self.rotation.T)[0].ravel()
        angle = float(np.linalg.norm(rotvec))
        if angle < 1e-9:
            return 0.0, 0.0, 0.0, 1.0
        x, y, z = rotvec / angle * math.sin(angle / 2.0)
        return float(x), float(y), float(z), math.cos(angle / 2.0)

    def project(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) world points to (N, 2) pixels."""
        camera = np.asarray(points, dtype=float) @ self.rotation.T + self.translation
        pixels = camera @ self.k.T
        return pixels[:, :2] / pixels[:, 2:]

    def ground_point(self, u: float, v: float) -> tuple[float, float]:
        """The floor point seen at a pixel."""
        x, y, w = np.linalg.solve(self._ground_to_image(), [u, v, 1.0])
        return float(x / w), float(y / w)

    def _ground_to_image(self) -> np.ndarray:
        return self.k @ np.column_stack((self.rotation[:, 0], self.rotation[:, 1], self.translation))

    def canvas_homography(self) -> np.ndarray:
        """Image pixels -> top-down canvas pixels (board_geometry.world_to_canvas)."""
        x0, y0 = board_geometry.canvas_to_world(0.0, 0.0)
        step = 1.0 / board_geometry.TOPDOWN_PIXELS_PER_METER
        canvas_to_ground = np.array([[step, 0.0, x0], [0.0, -step, y0], [0.0, 0.0, 1.0]])
        h = np.linalg.inv(self._ground_to_image() @ canvas_to_ground)
        return h / h[2, 2]


def find_fiducials(frame_bgr: np.ndarray) -> dict[str, list[Blob]]:
    """Candidate blobs for each fiducial colour, best colour match first."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, FIDUCIAL_HSV_LOW, FIDUCIAL_HSV_HIGH)
    # RETR_LIST, not RETR_EXTERNAL: if the ground around the board is itself
    # saturated (grass), the discs sit in a hole of that blob, and EXTERNAL
    # does not report what is inside a hole.
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    found: dict[str, list[tuple[float, Blob]]] = {}
    for contour in contours:
        area = cv2.contourArea(contour)
        if not FIDUCIAL_MIN_AREA <= area <= FIDUCIAL_MAX_AREA:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue  # cut by the edge of the image: its centre is not visible
        blob_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(blob_mask, [contour], -1, 255, -1, offset=(-x, -y))
        b, g, r, _ = cv2.mean(frame_bgr[y:y + h, x:x + w], mask=blob_mask)
        name, dist = min(
            ((n, math.dist((r, g, b), rgb)) for n, (_, _, rgb) in board_geometry.FIDUCIALS.items()),
            key=lambda match: match[1],
        )
        if dist < FIDUCIAL_MATCH_MAX_DIST:
            m = cv2.moments(contour)
            blob = Blob((m["m10"] / m["m00"], m["m01"] / m["m00"]), area)
            found.setdefault(name, []).append((dist, blob))
    return {
        name: [blob for _, blob in sorted(blobs, key=lambda b: b[0])[:MAX_CANDIDATES]]
        for name, blobs in found.items()
    }


def find_orange(frame_bgr: np.ndarray) -> list[tuple[float, float]]:
    """Centres of everything duck-orange (the ball included)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, ORANGE_HSV_LOW, ORANGE_HSV_HIGH)
    count, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    return [tuple(centres[i]) for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= DUCK_MIN_AREA]


def _duck_error(calibration: Calibration, duck_xy, orange) -> float:
    """How far (m, on the floor) the nearest orange blob is from the duck."""
    if duck_xy is None or not orange:
        return math.nan
    return min(math.dist(calibration.ground_point(*centre), duck_xy) for centre in orange)


def _poses(world: np.ndarray, pixels: np.ndarray, k: np.ndarray):
    """Every camera pose that explains three or four fiducials."""
    if len(world) == 3:
        _, rotations, translations = cv2.solveP3P(world, pixels, k, None, cv2.SOLVEPNP_P3P)
    else:
        # IPPE wants the points at z = 0. Even 3 mm above it returns nonsense, so
        # solve for a world whose floor is at the height of the discs.
        up = np.array([0.0, 0.0, world[0, 2]])
        flat = world - up
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            flat, pixels, k, None, flags=cv2.SOLVEPNP_IPPE)
        refined = [cv2.solvePnPRefineLM(flat, pixels, k, None, r, t)
                   for r, t in zip(rotations, translations)]
        rotations = [r for r, _ in refined]
        translations = [np.ravel(t) - cv2.Rodrigues(r)[0] @ up for r, t in refined]
    for rotation, translation in zip(rotations, translations):
        yield cv2.Rodrigues(rotation)[0], np.ravel(translation)


def _looks_right(calibration: Calibration, blobs: list[Blob]) -> bool:
    """Is the camera above the floor, and every blob the size of a disc?"""
    if calibration.position[2] < MIN_CAMERA_HEIGHT_M:
        return False
    low, high = AREA_RATIO_RANGE_FOUR if len(blobs) == 4 else AREA_RATIO_RANGE
    for name, blob in zip(calibration.fiducials, blobs):
        x, y, _ = board_geometry.FIDUCIALS[name]
        if (calibration.rotation @ [x, y, FIDUCIAL_HEIGHT_M] + calibration.translation)[2] <= 0.0:
            return False  # behind the camera
        r = FIDUCIAL_RADIUS_M
        ring = [(x + r * math.cos(a), y + r * math.sin(a), FIDUCIAL_HEIGHT_M)
                for a in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)]
        expected = cv2.contourArea(calibration.project(np.array(ring)).astype(np.float32))
        if not low <= blob.area / max(expected, 1e-6) <= high:
            return False
    return True


def calibrate(
    fiducials: dict[str, list[Blob]],
    intrinsics: Intrinsics,
    duck_xy: tuple[float, float] | None = None,
    orange: list[tuple[float, float]] = (),
    previous: tuple[float, float, float] | None = None,
) -> Calibration | None:
    """Camera pose from one view of the board, or None if it is not certain.

    All four fiducials if they agree; otherwise three of them and the duck.
    ``previous`` is where the camera was, to settle a draw.
    """
    names = [name for name in board_geometry.FIDUCIALS if fiducials.get(name)]
    for size in (4, 3):
        candidates = []
        for subset in combinations(names, size):
            world = np.array([(*board_geometry.FIDUCIALS[n][:2], FIDUCIAL_HEIGHT_M) for n in subset])
            for blobs in product(*(fiducials[n] for n in subset)):
                pixels = np.array([blob.centre for blob in blobs])
                for rotation, translation in _poses(world, pixels, intrinsics.k):
                    calibration = Calibration(rotation, translation, intrinsics.k, subset, 0.0)
                    if not _looks_right(calibration, list(blobs)):
                        continue
                    errors = np.linalg.norm(calibration.project(world) - pixels, axis=1)
                    calibration.error_px = float(errors.max())
                    if calibration.error_px <= MAX_REPROJECTION_PX:
                        calibration.duck_error_m = _duck_error(calibration, duck_xy, orange)
                        candidates.append(calibration)
        if not candidates:
            continue
        if size == 4:
            return min(candidates, key=lambda c: c.error_px)
        # Three points fit several poses exactly. Only the duck can choose.
        candidates = [c for c in candidates if c.duck_error_m <= DUCK_MATCH_M]
        if not candidates:
            return None
        if previous is not None:
            return min(candidates, key=lambda c: math.dist(c.position, previous))
        best = min(candidates, key=lambda c: c.duck_error_m)
        if all(math.dist(c.position, best.position) < SAME_CAMERA_M for c in candidates):
            return best
    return None


class CalibrationMonitor:
    """Keeps a calibration valid: notices that the camera moved, waits for it
    to stop, and calibrates again.

    ``calibration`` is None whenever the current one cannot be trusted, so a
    moving camera never yields a ball position.
    """

    def __init__(self, intrinsics: Intrinsics):
        self.intrinsics = intrinsics
        self.calibration: Calibration | None = None
        self.state = SEARCHING
        self.visible: tuple[str, ...] = ()
        self.count = 0              # calibrations so far
        self._previous: tuple[float, float, float] | None = None
        self._duck_ok: float | None = None  # last time the duck agreed
        self._moved_frames = 0
        self._last_seen: float | None = None
        self._history: deque = deque()  # (time, fiducials) while uncalibrated

    def restart(self) -> None:
        """Forget the calibration, and where the camera was, and start over."""
        self._previous = None
        self._drop(SEARCHING)

    def _drop(self, state: str) -> None:
        self.calibration = None
        self.state = state
        self._moved_frames = 0
        self._history.clear()

    def update(
        self, frame_bgr: np.ndarray, now: float, duck_xy: tuple[float, float] | None = None
    ) -> bool:
        """Process one (undistorted) frame. True if it was just calibrated."""
        fiducials = find_fiducials(frame_bgr)
        self.visible = tuple(n for n in board_geometry.FIDUCIALS if n in fiducials)
        if self._last_seen is None or fiducials:
            self._last_seen = now
        if self.calibration is not None:
            if self._has_moved(fiducials):
                self._drop(MOVING)
            elif now - self._last_seen > BLIND_S:
                self._drop(LOST)
            elif self._is_wrong(frame_bgr, now, duck_xy):
                self.restart()
            elif len(self.calibration.fiducials) == 3 and len(fiducials) == 4:
                # The missing one is back: worth calibrating again with it, but
                # the current calibration is good until then.
                return self._collect(frame_bgr, fiducials, now, duck_xy)
            else:
                self._history.clear()
                return False
        return self._collect(frame_bgr, fiducials, now, duck_xy)

    def _collect(self, frame_bgr, fiducials, now: float, duck_xy) -> bool:
        """Calibrate once the view has been still for a while."""
        self._history.append((now, fiducials))
        if len(self._history) > 1 and not _same_view(self._history[0][1], fiducials):
            self._history.clear()
            self._history.append((now, fiducials))
        if now - self._history[0][0] < STILL_S or len(self._history) < STILL_MIN_FRAMES:
            return False

        self._history.clear()
        orange = find_orange(frame_bgr) if duck_xy is not None else []
        calibration = calibrate(fiducials, self.intrinsics, duck_xy, orange, self._previous)
        if calibration is None:
            if self.calibration is None:
                self.state = LOST
            return False
        if self.calibration is not None and len(calibration.fiducials) == 3:
            return False  # no better than the one in use
        self.calibration = calibration
        self._previous = calibration.position
        self._duck_ok = now
        self.state = CALIBRATED
        self.count += 1
        return True

    def _is_wrong(self, frame_bgr: np.ndarray, now: float, duck_xy) -> bool:
        """Does the duck contradict a calibration made on three fiducials?"""
        if len(self.calibration.fiducials) == 4 or duck_xy is None:
            return False
        error = _duck_error(self.calibration, duck_xy, find_orange(frame_bgr))
        if not error > DUCK_WRONG_M:  # agrees, or is out of sight (NaN)
            self._duck_ok = now
        return now - self._duck_ok > DUCK_WRONG_S

    def _has_moved(self, fiducials: dict[str, list[Blob]]) -> bool:
        offsets = []
        for name, blobs in fiducials.items():
            x, y, _ = board_geometry.FIDUCIALS[name]
            expected = self.calibration.project(np.array([(x, y, FIDUCIAL_HEIGHT_M)]))[0]
            offsets.append(min(math.dist(expected, blob.centre) for blob in blobs))
        # One blob alone may be scenery showing where a covered disc was.
        moved = len(offsets) >= 2 and float(np.median(offsets)) > MOVED_PX
        self._moved_frames = self._moved_frames + 1 if moved else 0
        return self._moved_frames >= MOVED_FRAMES


def _same_view(a: dict[str, list[Blob]], b: dict[str, list[Blob]]) -> bool:
    """Do two frames show the same fiducials in the same place?"""
    return a.keys() == b.keys() and all(
        math.dist(a[name][0].centre, b[name][0].centre) <= STILL_PX for name in a
    )
