"""Safety monitor: sits between the policy and the thrusters (runtime assurance / "simplex").

  policy --/chaser/cmd_raw--> [this node] --/chaser/cmd--> OrbitalDynamics plugin
                                   ^
                    /chaser/odom --+            also publishes /safety/status

For every command the policy proposes, it checks the latest state against the rules in
safety_rules.py:
  hard rule broken (stale state, heading into the target's body, closing too fast at contact)
      -> replace the force with a brake (cancel the velocity), keep the policy's torque
  soft rules broken (approach cone, glide slope) -> pass the command, report them
This actually drives the chaser
"""
import numpy as np
import rclpy
from geometry_msgs.msg import Wrench
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String

import safety_rules as S


class SafetyMonitor(Node):
    def __init__(self):
        super().__init__("safety_monitor")
        self.lim = S.Limits(max_age=self.declare_parameter("max_age", 0.5).value)
        self.odom = None
        self.overrides = 0
        self.create_subscription(Odometry, "/chaser/odom", self.on_odom, 10)
        self.create_subscription(Wrench, "/chaser/cmd_raw", self.on_cmd, 10)
        self.pub = self.create_publisher(Wrench, "/chaser/cmd", 10)
        self.status = self.create_publisher(String, "/safety/status", 10)

    def on_odom(self, msg):
        self.odom = msg

    def on_cmd(self, raw):
        if self.odom is None:
            self.pub.publish(Wrench())                     # no state yet: do nothing (zero thrust)
            return
        m = self.odom
        p, q = m.pose.pose.position, m.pose.pose.orientation
        R = S.quat_to_matrix(q.w, q.x, q.y, q.z)           # body -> LVLH
        t = m.twist.twist
        v = R @ np.array([t.linear.x, t.linear.y, t.linear.z])          # body -> LVLH
        w_body = np.array([t.angular.x, t.angular.y, t.angular.z])
        age = (self.get_clock().now() - Time.from_msg(m.header.stamp)).nanoseconds * 1e-9

        f_raw = np.array([raw.force.x, raw.force.y, raw.force.z])
        a_cmd = R @ f_raw / S.CHASER_MASS                  # proposed command's acceleration, LVLH
        hard, soft = S.check(np.array([p.x, p.y, p.z]), R, v, w_body, age, a_cmd, self.lim)
        out = raw
        if hard:                                           # override: brake, keep the policy's torque
            f = S.brake_force(v, R)
            out = Wrench()
            out.force.x, out.force.y, out.force.z = map(float, f)
            out.torque = raw.torque
            self.overrides += 1
            self.get_logger().warning(f"OVERRIDE ({hard}): braking")
        self.pub.publish(out)
        self.status.publish(String(data=f"hard={hard or 'ok'} soft={','.join(soft) or 'ok'} "
                                        f"overrides={self.overrides}"))


def main():
    rclpy.init()
    rclpy.spin(SafetyMonitor())
    rclpy.shutdown()


if __name__ == "__main__":
    main()