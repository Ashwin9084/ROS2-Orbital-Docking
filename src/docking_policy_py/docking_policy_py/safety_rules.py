"""Safety rules for the final approach: (Thank you claude!) plain numpy, no ROS, so they can be tested exhaustively.

Deliberately INDEPENDENT of the RL training code: a runtime-assurance monitor must not share
code (or bugs) with the thing it is checking. The numbers are the rules the agent trained
under (Docking6dofEnv eval settings), written out again here.

Geometry (LVLH frame; the target is held still at the origin):
  target: 2 m cube, docking port at (0, -1, 0), pointing along -y
  chaser: 1.0 x 0.8 x 0.8 m box, docking port at (0.5, 0, 0) in its body frame
"""
from dataclasses import dataclass

import numpy as np

TARGET_HALF = np.array([1.0, 1.0, 1.0])          # [m] target box half-sizes
TARGET_PORT = np.array([0.0, -1.0, 0.0])         # [m] target port, LVLH
TARGET_AXIS = np.array([0.0, -1.0, 0.0])         # target port's outward axis
CHASER_PORT = np.array([0.5, 0.0, 0.0])          # [m] chaser port, chaser body frame
CHASER_MASS = 100.0                              # [kg]
CHASER_REACH = float(np.linalg.norm([0.5, 0.4, 0.4]))   # [m] chaser bounding radius (0.76)


@dataclass
class Limits:
    rule_zone: float = 10.0       # [m] cone + glide slope apply in front of the port, closer than this
    cone_deg: float = 30.0        # approach cone half-angle around the port axis
    dock_pos_tol: float = 0.10    # [m] the cone never narrows below this (that is the dock itself)
    glide_v0: float = 0.005       # [m/s] glide slope: speed <= v0 + c * (distance along the axis)
    glide_c: float = 0.002        # [1/s]
    max_age: float = 0.5          # [s] state older than this (sim time) is stale
    dock_speed: float = 0.02      # [m/s] closing faster than this at contact is a crash, not a dock
    a_brake: float = 0.005        # [m/s^2] braking we count on: HALF the thrusters' 0.01 (margin)
    react: float = 2.0            # [s] reaction time: up to one 1 s control step, plus margin


def quat_to_matrix(w, x, y, z):
    """Body -> LVLH rotation from a unit quaternion (Hamilton, scalar first)."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def port_state(pos, R, v, w_body):
    """Chaser port position and velocity relative to the (still) target port, LVLH."""
    arm = R @ CHASER_PORT                                     # chaser centre -> chaser port, LVLH
    r = pos + arm - TARGET_PORT
    v_port = v + R @ np.cross(w_body, CHASER_PORT)            # v + w x arm (w in body frame)
    return r, v_port


def hits_body(c):
    """True if a chaser centred at c (LVLH) overlaps the target, except face-on at the port.
    Same test as the env's keep-out: sphere of radius CHASER_REACH against the target box."""
    gap = np.linalg.norm(np.maximum(np.abs(c) - TARGET_HALF, 0.0))
    ahead = c @ TARGET_AXIS
    beside = np.linalg.norm(c - ahead * TARGET_AXIS)
    face_on = ahead > TARGET_HALF[1] and beside < TARGET_HALF.min()
    return gap < CHASER_REACH and not face_on


def check(pos, R, v, w_body, age, a_cmd=np.zeros(3), lim=Limits()):
    """Check one state. Returns (hard, soft):
      hard: '' or the first HARD rule broken -> the monitor overrides the command with a brake.
            Both motion rules ask "could we still stop in time?", because the thrusters are weak
            (1 N on 100 kg: stopping from 0.4 m/s takes about 8 m):
              keep_out:      ACCEPTING the command for the reaction time, then coasting until we could
                             have stopped, would we touch the target's body?
              braking_curve: in front of the port, after accepting the command for the reaction
                             time, could we still slow to dock_speed before the face?
            a_cmd is the proposed command's acceleration (LVLH). Predicting with it, not just
            coasting, stops "chattering": brake to a stop, let the bad command through, creep in.
      soft: list of approach-quality rules broken (cone, glide slope) -> reported, not enforced,
            because the agent was trained with them as soft penalties (SCoCaT) and crosses them
            on most successful approaches (measured in MuJoCo)."""
    if age > lim.max_age:
        return "stale", []
    # keep-out: follow the command for the reaction time, then coast for as long as stopping
    # would take (sampled every 0.5 s); any touch of the target's body (not face-on) is a breach
    T = lim.react
    p1, v1 = pos + v * T + 0.5 * a_cmd * T * T, v + a_cmd * T
    path = [pos + v * t + 0.5 * a_cmd * t * t for t in np.arange(0.0, T, 0.5)]
    path += [p1 + v1 * t for t in np.arange(0.0, np.linalg.norm(v1) / lim.a_brake + 0.5, 0.5)]
    if any(hits_body(c) for c in path):
        return "keep_out", []
    r, v_port = port_state(pos, R, v, w_body)
    along = r @ TARGET_AXIS                                   # distance in front of the port face
    dist = np.linalg.norm(r)
    if along <= 0.0 or dist >= lim.rule_zone:
        return "", []                                         # outside the approach zone
    # closing speed towards the port face after following the command for the reaction time
    closing = -(v_port @ TARGET_AXIS) - (a_cmd @ TARGET_AXIS) * lim.react
    # braking curve: the fastest closing speed from which braking at a_brake still arrives at
    # the face no faster than dock_speed:  v^2 = dock_speed^2 + 2 a (along - react * v)
    room = max(along - lim.react * max(closing, 0.0), 0.0)
    if closing > np.sqrt(lim.dock_speed ** 2 + 2 * lim.a_brake * room):
        return "braking_curve", []
    soft = []
    lateral = np.linalg.norm(r - along * TARGET_AXIS)
    if lateral > max(np.tan(np.radians(lim.cone_deg)) * along, lim.dock_pos_tol):
        soft.append("cone")
    if np.linalg.norm(v_port) > lim.glide_v0 + lim.glide_c * along:
        soft.append("glide_slope")
    return "", soft


def brake_force(v, R, mass=CHASER_MASS, f_max=1.0, t_stop=1.0):
    """Body-frame force that cancels the velocity v (LVLH) in about t_stop seconds,
    capped at the thrusters' limit (u_max * mass = 1 N)."""
    f_lvlh = -mass * v / t_stop
    n = np.linalg.norm(f_lvlh)
    if n > f_max:
        f_lvlh *= f_max / n
    return R.T @ f_lvlh