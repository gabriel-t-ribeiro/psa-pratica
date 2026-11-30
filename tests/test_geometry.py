"""Unit tests for the geometry that drives the pan-tilt camera.

These cover ``PersonTracker._get_movement_vector`` (the polar vector sent to
the actuator over MQTT) and ``PersonTracker._pick_target`` (sticky target
selection). Both are pure functions, so no camera or model is needed.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visao"))

from person_tracker import PersonTracker  # noqa: E402

W, H = 640, 480
FRAME = np.zeros((H, W, 3), dtype=np.uint8)


class FakeBoxes:
    """Minimal stand-in for ``ultralytics.engine.results.Boxes``."""

    def __init__(self, xywh, conf=None, ids=None):
        self.xywh = np.asarray(xywh, dtype=float).reshape(-1, 4)
        self.conf = np.asarray(conf if conf is not None else [0.9] * len(self.xywh), dtype=float)
        self.id = None if ids is None else np.asarray(ids)

    def __len__(self):
        return len(self.xywh)


def box_aiming_at(x, y, box_h=100.0, box_w=40.0):
    """Box whose aim point (30% below the top edge) lands on pixel (x, y)."""
    return [x, y + 0.2 * box_h, box_w, box_h]


def vector_to(x, y):
    return PersonTracker._get_movement_vector(FRAME, FakeBoxes([box_aiming_at(x, y)]))


def test_no_boxes_returns_none():
    assert PersonTracker._get_movement_vector(FRAME, None) is None
    assert PersonTracker._get_movement_vector(FRAME, FakeBoxes(np.empty((0, 4)))) is None


def test_target_at_centre_gives_zero_magnitude():
    magnitude, _ = vector_to(W / 2, H / 2)
    assert magnitude == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("corner", [(0, 0), (W, 0), (0, H), (W, H)])
def test_target_at_corner_gives_unit_magnitude(corner):
    magnitude, _ = vector_to(*corner)
    assert magnitude == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    "point, expected_angle",
    [((W, H / 2), 0.0), ((W / 2, H), 90.0), ((W / 2, 0), -90.0), ((0, H / 2), 180.0)],
)
def test_angle_convention_image_axes(point, expected_angle):
    # 0 deg = right, 90 deg = down (image y grows downwards), -90 deg = up.
    _, angle = vector_to(*point)
    # Compare on the circle so that +180 and -180 count as the same direction.
    wrapped = (angle - expected_angle + 180.0) % 360.0 - 180.0
    assert wrapped == pytest.approx(0.0, abs=1e-6)


def test_aim_point_is_30_percent_below_box_top():
    # Box centred in the frame: aim point = centre_y - 0.2 * h, i.e. straight up.
    box_h = 200.0
    vec = PersonTracker._get_movement_vector(FRAME, FakeBoxes([[W / 2, H / 2, 50, box_h]]))
    half_diag = math.hypot(W / 2, H / 2)
    assert vec[0] == pytest.approx(0.2 * box_h / half_diag, abs=1e-3)
    assert vec[1] == pytest.approx(-90.0, abs=1e-6)


def test_polar_to_cartesian_round_trip_is_isotropic():
    # The actuator decomposes dx = m cos(theta), dy = m sin(theta). Because both
    # axes are divided by the same half-diagonal R, dx * R and dy * R recover the
    # pixel offsets exactly: one pixel means the same error on both axes.
    half_diag = math.hypot(W / 2, H / 2)
    for x, y in [(400, 100), (50, 300), (639, 479), (321, 241)]:
        m, theta = vector_to(x, y)
        dx_px = m * math.cos(math.radians(theta)) * half_diag
        dy_px = m * math.sin(math.radians(theta)) * half_diag
        assert dx_px == pytest.approx(x - W / 2, abs=1.0)
        assert dy_px == pytest.approx(y - H / 2, abs=1.0)


def test_index_selects_which_person_is_followed():
    boxes = FakeBoxes([box_aiming_at(W, H / 2), box_aiming_at(0, H / 2)])
    assert PersonTracker._get_movement_vector(FRAME, boxes, 0)[1] == pytest.approx(0.0, abs=1e-6)
    assert abs(PersonTracker._get_movement_vector(FRAME, boxes, 1)[1]) == pytest.approx(180.0, abs=1e-6)


def test_pick_target_locks_on_most_confident_first():
    index, track_id = PersonTracker._pick_target([7, 3, 9], [0.4, 0.9, 0.6], None)
    assert (index, track_id) == (1, 3)


def test_pick_target_is_sticky_while_id_visible():
    # ID 7 is less confident now but still visible: keep following it.
    index, track_id = PersonTracker._pick_target([3, 7], [0.95, 0.5], 7)
    assert (index, track_id) == (1, 7)


def test_pick_target_switches_when_id_leaves():
    index, track_id = PersonTracker._pick_target([3, 9], [0.5, 0.8], 7)
    assert (index, track_id) == (1, 9)


def test_pick_target_without_track_ids():
    index, track_id = PersonTracker._pick_target([None, None], [0.2, 0.7], None)
    assert (index, track_id) == (1, None)
