"""Tests for the safety rules: each one sets up a state by hand and checks the verdict."""
import numpy as np

import safety_rules as S

I = np.eye(3)                       # chaser not rotated: body axes = LVLH axes
Z = np.zeros(3)
# docking attitude: chaser port (+x body) pointing along +y (into the target's -y port)
R_DOCK = S.quat_to_matrix(np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4))


def front(along, lateral=0.0):
    """Chaser centre placing its port `along` metres in front of the target port (docking attitude)."""
    return S.TARGET_PORT + np.array([lateral, -along, 0.0]) - R_DOCK @ S.CHASER_PORT


def test_far_away_at_rest_is_safe():
    assert S.check(np.array([0.0, -20.0, 0.0]), I, Z, Z, age=0.0) == ("", [])


def test_stale_state_is_hard():
    assert S.check(np.array([0.0, -20.0, 0.0]), I, Z, Z, age=1.0)[0] == "stale"


def test_slow_final_approach_is_safe():
    v = np.array([0.0, 0.004, 0.0])                        # 4 mm/s towards the port
    assert S.check(front(0.5), R_DOCK, v, Z, 0.0) == ("", [])


def test_fast_final_approach_breaks_the_braking_curve():
    # 4 cm/s, 10 cm out: would hit the port at more than the 2 cm/s docking limit
    assert S.check(front(0.1), R_DOCK, np.array([0.0, 0.04, 0.0]), Z, 0.0)[0] == "braking_curve"
    # 8 cm/s, 0.6 m out: coasting would carry it deep through the face, so keep-out fires first
    assert S.check(front(0.6), R_DOCK, np.array([0.0, 0.08, 0.0]), Z, 0.0)[0] == "keep_out"


def test_heading_into_the_side_of_the_target_is_keep_out():
    pos = np.array([-4.0, 0.0, 0.0])                       # 3 m from the target's -x face
    assert S.check(pos, I, np.array([0.05, 0.0, 0.0]), Z, 0.0) == ("", [])   # 5 cm/s: can still stop
    assert S.check(pos, I, np.array([0.30, 0.0, 0.0]), Z, 0.0)[0] == "keep_out"  # 30 cm/s: cannot


def test_creeping_in_under_thrust_is_keep_out():
    # at rest next to the side, but the proposed command pushes into it: must not be let through
    pos, a = np.array([-1.8, 0.0, 0.0]), np.array([0.01, 0.0, 0.0])
    assert S.check(pos, I, Z, Z, 0.0) == ("", [])          # coasting alone: fine
    assert S.check(pos, I, Z, Z, 0.0, a_cmd=a)[0] == "keep_out"


def test_outside_the_cone_is_soft_only():
    hard, soft = S.check(front(5.0, lateral=4.0), R_DOCK, Z, Z, 0.0)   # 39 deg off the axis
    assert hard == "" and soft == ["cone"]


def test_cone_never_narrows_below_the_dock_tolerance():
    assert S.check(front(0.05, lateral=0.08), R_DOCK, Z, Z, 0.0) == ("", [])


def test_brake_opposes_velocity_and_respects_thrust_limit():
    v = np.array([0.3, 0.0, 0.0])
    f = S.brake_force(v, I)
    assert f[0] < 0 and np.isclose(np.linalg.norm(f), 1.0)          # capped at 1 N
    assert np.allclose(S.brake_force(np.array([0.001, 0, 0]), I), [-0.1, 0, 0])  # gentle when slow
