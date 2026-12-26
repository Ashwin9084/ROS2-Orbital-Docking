
"""A super simple and straightforward Episode manager for testing: runs the Gazebo evaluation, one start after another, and scores each one.

For each seed it:
  1. makes the start exactly as the MuJoCo evaluation does (Docking6dofEnv.reset(seed)),
  2. teleports the chaser there, at rest (/chaser/reset -> OrbitalDynamics plugin),
  3. lets the policy and the safety monitor fly; once per SIMULATED second (the env's step)
     it judges the state with the env's own outcome rules: docked, crash, out of bounds, timeout,
  4. writes one CSV row (outcome, time, fuel, miss at contact, monitor overrides), next seed.
The policy and monitor nodes keep running across episodes; they hold no episode state.
"""
import csv
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Pose, Wrench
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

from rl_docking import attitude as att
from rl_docking.docking6_env import Docking6dofEnv


class EpisodeManager(Node):
    def __init__(self):
        super().__init__("episode_manager")
        run = Path(self.declare_parameter(
            "run_dir", "../Orbital-Inspection-and-Docking-RL/"
                       "results/runs/allaround_scocat_from_cat_sd0").value)
        self.seed0 = self.declare_parameter("seed0", 80000).value
        self.n = self.declare_parameter("episodes", 50).value
        self.out = Path(self.declare_parameter("out", "results/gazebo_eval.csv").value)

        cfg = yaml.safe_load(open(run / "config.yaml"))
        self.env = Docking6dofEnv(**cfg["eval_env_kwargs"])        # starts + outcome rules only
        self.mass = self.env.sim.chaser_mass

        self.odom, self.rows, self.k, self.last_force = None, [], 0, 0.0
        self.create_subscription(Odometry, "/chaser/odom", lambda m: setattr(self, "odom", m), 10)
        self.create_subscription(Wrench, "/chaser/cmd", self.on_cmd, 10)          # after the monitor
        self.create_subscription(String, "/safety/status", self.on_status, 10)
        self.reset_pub = self.create_publisher(Pose, "/chaser/reset", 10)
        self.create_timer(1.0, self.tick)                       # sim time: one env step per tick
        self.episode = -1
        self.settle = 0                                         # ticks to wait after a reset

    # --- bookkeeping from the other nodes -----------------------------------------------------
    def on_cmd(self, w):                                        # the command Gazebo now holds
        self.last_force = np.linalg.norm([w.force.x, w.force.y, w.force.z])

    def on_status(self, s):
        if self.settle == 0 and self.episode >= 0 and not s.data.startswith("hard=ok"):
            self.overrides += 1

    # --- episodes ----------------------------------------------------------------------------
    def start_next(self):
        self.episode += 1
        if self.episode >= self.n:
            self.finish()
            return
        seed = self.seed0 + self.episode
        self.env.reset(seed=seed)                               # the same start as in MuJoCo
        s = self.env.sim
        p, q = s.pos, s.q_c                                     # q: w, x, y, z
        msg = Pose()
        msg.position.x, msg.position.y, msg.position.z = map(float, p)
        msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z = map(float, q)
        self.reset_pub.publish(msg)
        self.reset_msg = msg                                    # re-sent on the next tick: the first
        self.r_prev, _ = self.env._rel_port()                   # message on a new publisher can be lost
        self.steps, self.fuel, self.overrides, self.settle = 0, 0.0, 0, 2
        self.last_force = 0.0                                   # the plugin clears the command on reset
        self.get_logger().info(f"episode {self.episode + 1}/{self.n}: seed {seed}, "
                               f"{np.linalg.norm(self.r_prev):.1f} m out")

    def tick(self):
        if self.episode < 0:
            if self.odom is not None:                           # Gazebo is up: begin
                self.start_next()
            return
        # time and fuel count from the reset, as in MuJoCo; fuel = the held thrust per second
        # (delta-v, like env.fuel), so a missed or extra command message cannot skew it
        self.steps += 1
        self.fuel += self.last_force / self.mass * 1.0
        if self.settle > 0:                                     # let the teleport take effect
            if self.settle == 2:
                self.reset_pub.publish(self.reset_msg)
            self.settle -= 1
            return
        # copy Gazebo's state into the env (same conversions as the policy node)
        m = self.odom
        p, q = m.pose.pose.position, m.pose.pose.orientation
        q_c = np.array([q.w, q.x, q.y, q.z])
        R = att.quat_to_matrix(q_c)
        t = m.twist.twist
        v = R @ np.array([t.linear.x, t.linear.y, t.linear.z])
        w = np.array([t.angular.x, t.angular.y, t.angular.z])
        e = self.env
        e.sim.set_state(np.array([p.x, p.y, p.z]), v, q_c, w, inertial=False)

        # the env's outcome rules (Docking6dofEnv.step, "outcomes")
        r_g, v_g = e._rel_port()
        dist, lateral, closing = np.linalg.norm(r_g), np.linalg.norm(r_g[1:]), v_g[0]
        contact = bool(self.r_prev[0] < 0.0 <= r_g[0])
        hit_body = False
        if e.keep_out:
            contact = contact and lateral < e.sim.target_half.min()
            hit_body = e._hits_body(r_g)
        err = att.attitude_error_angle(att.IDENTITY, e._att_error())
        spin = np.linalg.norm(e._omega_rel())
        docked_ok = (lateral < e.dock_pos_tol and closing < e.dock_speed
                     and err < e.dock_att and spin < e.dock_omega)
        self.r_prev = r_g

        outcome = None
        if contact and docked_ok and not hit_body:
            outcome = "docked"
        elif (contact and not docked_ok) or hit_body:
            outcome = "crash"
        elif dist > e.max_dist:
            outcome = "out_of_bounds"
        elif self.steps >= e.max_steps:
            outcome = "timeout"
        if outcome:
            self.rows.append(dict(seed=self.seed0 + self.episode, outcome=outcome, time_s=self.steps,
                                  fuel_cm_s=round(100 * self.fuel, 2), lateral_cm=round(100 * lateral, 2),
                                  closing_cm_s=round(100 * closing, 3), overrides=self.overrides))
            self.get_logger().info(f"  -> {outcome} after {self.steps} s")
            self.start_next()

    def finish(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            wr.writeheader()
            wr.writerows(self.rows)
        docked = sum(r["outcome"] == "docked" for r in self.rows)
        self.get_logger().info(f"DONE: docked {docked}/{len(self.rows)}, results in {self.out}")
        raise SystemExit


def main():
    rclpy.init()
    node = EpisodeManager()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    rclpy.shutdown()


if __name__ == "__main__":
    main()
