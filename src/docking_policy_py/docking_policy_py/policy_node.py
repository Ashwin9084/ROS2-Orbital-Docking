from pathlib import Path

import numpy as np
import rclpy
import torch
import yaml
from geometry_msgs.msg import Wrench
from nav_msgs.msg import Odometry
from rclpy.node import Node

from rl_docking.algos.ppo import PPOAgent
from rl_docking.docking6_env import Docking6dofEnv
from rl_docking import attitude as att

## mostly the same logic from the mujuco repo, fitted onto the ros2 pipeline
## Two things to be careful of, Ros2 needs quaternion in (x,y,z,w) whereas in mujuco I kept w first
## Also another caveat is that ros2 expects velocity wrt chaser frame and not the global (LVLH) frame, have to be careful of this conversion  

class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy")
        run = Path(self.declare_parameter(
            "run_dir", "../Orbital-Inspection-and-Docking-RL/"
                       "results/runs/allaround_scocat_from_cat_sd0").value)
        self.dt = self.declare_parameter("control_dt", 1.0).value      # [s] sim time, as in training

        # the training env, used only as the observation model (never stepped)
        cfg = yaml.safe_load(open(run / "config.yaml"))
        self.env = Docking6dofEnv(**cfg["eval_env_kwargs"])
        self.env.reset(seed=0)                                         # initialises its fields

        # the trained agent: 20 observations -> 6 actions in [-1, 1]
        self.agent = PPOAgent(20, 6, cfg, "cpu")
        self.agent.load_state_dict(torch.load(run / "agent.pt", map_location="cpu"))
        self.agent.eval()

        self.odom = None
        self.create_subscription(Odometry, "/chaser/odom", self.on_odom, 10)
        ## the policy publises to the raw topic and the safety monitor picks up these values and actually drives the chaser
        ## the topic driving the chaser directly is /cmd and not /cmd_raw
        self.pub = self.create_publisher(Wrench, "/chaser/cmd_raw", 10)
        # a timer on the node's clock: with use_sim_time=true it ticks in SIMULATED seconds
        self.create_timer(self.dt, self.tick)
        self.steps = 0
        self.get_logger().info(f"agent loaded from {run.name}")

    def on_odom(self, msg):
        self.odom = msg                       # keep only the latest state

    def tick(self):
        if self.odom is None:
            return                            # no state yet (Gazebo not running, or paused at start)
        m = self.odom
        p, q = m.pose.pose.position, m.pose.pose.orientation
        q_c = np.array([q.w, q.x, q.y, q.z])                   # MuJoCo / attitude.py order: w first!
        R = att.quat_to_matrix(q_c)                            # chaser body -> LVLH
        v_body = np.array([m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z])
        w_body = np.array([m.twist.twist.angular.x, m.twist.twist.angular.y, m.twist.twist.angular.z])

        # Gazebo: pose in LVLH, velocities in the chaser BODY frame. MuJoCo stores the linear
        # velocity in LVLH and the angular rate in the body frame (relative to LVLH, as here).
        self.env.sim.set_state(np.array([p.x, p.y, p.z]), R @ v_body, q_c, w_body, inertial=False)
        obs = self.env._obs()                                   # the same 20 numbers as in training

        a = np.clip(self.agent.act(obs, deterministic=True), -1.0, 1.0)
        force = a[:3] * self.env.u_max * self.env.sim.chaser_mass   # [N], body frame (env.step)
        torque = a[3:] * self.env.tau_max                           # [N m], body frame



        cmd = Wrench()
        cmd.force.x, cmd.force.y, cmd.force.z = map(float, force)
        cmd.torque.x, cmd.torque.y, cmd.torque.z = map(float, torque)
        self.pub.publish(cmd)

        self.steps += 1
        r_g, v_g = self.env._rel_port()                         # port to port, goal frame
        if self.steps % 10 == 0 or r_g[0] >= 0.0:
            self.get_logger().info(
                f"t={self.steps:4d} s  range {np.linalg.norm(r_g):6.2f} m  "
                f"closing {100 * v_g[0]:5.1f} cm/s  sideways {100 * np.linalg.norm(r_g[1:]):5.1f} cm")


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    rclpy.shutdown()


if __name__ == "__main__":
    main()