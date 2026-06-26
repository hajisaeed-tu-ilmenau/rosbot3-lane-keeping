#!/usr/bin/env python3
"""Pure MPC tracker for the ROSbot3 (differential drive).

Adapted from the QCar2 Ackermann MPC tracker (Raja Hammad's repo).

Key changes vs the Ackermann version
--------------------------------------
1. Import MPC from rosbot3_autonomy (diff-drive kinematics).
2. Default topics match Husarion official ROS API (namespace /rosbot3/).
3. Removed wheelbase — no longer needed.
4. Command translation: omega is taken DIRECTLY from the MPC plan output.
     Ackermann: raw_omega = v_cmd * tan(steer) / wheelbase
     Diff-drive: omega_cmd = plan[1, k]  (ψ̇ = ω)
5. Publishes geometry_msgs/TwistStamped (required by Husarion diff_drive_controller).

Inputs:
    /rosbot3/odometry/filtered   nav_msgs/Odometry  (EKF-fused, Husarion)
    /mpc/reference_path          nav_msgs/Path, horizon+1 poses
    /mpc/target_speed            std_msgs/Float32

Output:
    /rosbot3/cmd_vel             geometry_msgs/TwistStamped  (Husarion ros2_control)
"""
import math
import threading

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Float32

from rosbot3_autonomy.mpc.cvxpy_mpc import MPC


def yaw_from_quaternion(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class MpcDriveNode(Node):
    def __init__(self):
        super().__init__("mpc_drive_node")

        # Locate config via ament index — no hardcoded paths
        pkg_share = get_package_share_directory("rosbot3_autonomy")
        default_cfg = pkg_share + "/config/mpc.yaml"

        self.declare_parameter("config_path", default_cfg)
        self.declare_parameter("odom_topic", "/rosbot3/odometry/filtered")
        self.declare_parameter("reference_path_topic", "/mpc/reference_path")
        self.declare_parameter("target_speed_topic", "/mpc/target_speed")
        self.declare_parameter("cmd_topic", "/rosbot3/cmd_vel")
        self.declare_parameter("target_speed", 0.35)
        self.declare_parameter("reference_timeout_sec", 0.8)
        self.declare_parameter("publish_rate_hz", 20.0)
        self.declare_parameter("command_smoothing_enabled", True)
        self.declare_parameter("omega_smoothing_alpha", 0.80)
        self.declare_parameter("max_omega_rate_rps2", 5.0)

        self.mpc = MPC(str(self.get_parameter("config_path").value))
        self.dt = self.mpc.dt
        # NOTE: no self.wheelbase — diff drive has no wheelbase concept
        self.target_speed = float(self.get_parameter("target_speed").value)
        self.reference_timeout_sec = max(
            0.1,
            float(self.get_parameter("reference_timeout_sec").value),
        )
        self.publish_rate = max(1.0, float(self.get_parameter("publish_rate_hz").value))
        self.command_smoothing_enabled = bool(
            self.get_parameter("command_smoothing_enabled").value
        )
        self.omega_smoothing_alpha = min(
            1.0,
            max(0.0, float(self.get_parameter("omega_smoothing_alpha").value)),
        )
        self.max_omega_rate = max(
            0.0, float(self.get_parameter("max_omega_rate_rps2").value)
        )

        self.state = None
        self.reference_path = None
        self.reference_time = None
        self.last_cmd_omega = 0.0
        self.last_cmd_time = None

        self._lock = threading.Lock()
        self._plan_u = None
        self._plan_time = None
        self._plan_v0 = 0.0
        self._stop = threading.Event()

        # TwistStamped — required by Husarion diff_drive_controller (use_stamped_vel: true)
        self.cmd_pub = self.create_publisher(
            TwistStamped,
            str(self.get_parameter("cmd_topic").value),
            10,
        )
        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self._on_odom,
            10,
        )
        self.create_subscription(
            Path,
            str(self.get_parameter("reference_path_topic").value),
            self._on_reference_path,
            10,
        )
        self.create_subscription(
            Float32,
            str(self.get_parameter("target_speed_topic").value),
            self._on_target_speed,
            10,
        )

        self.create_timer(1.0 / self.publish_rate, self._publish_tick)
        self.worker = threading.Thread(target=self._solve_loop, daemon=True)
        self.worker.start()

        self.get_logger().info(
            "ROSbot3 diff-drive MPC tracker ready: "
            f"odom={self.get_parameter('odom_topic').value}, "
            f"reference={self.get_parameter('reference_path_topic').value}, "
            f"cmd={self.get_parameter('cmd_topic').value}"
        )

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        v = float(msg.twist.twist.linear.x)
        self.state = np.array([float(p.x), float(p.y), v, yaw], dtype=float)

    def _on_reference_path(self, msg: Path):
        self.reference_path = msg
        self.reference_time = self.get_clock().now()

    def _on_target_speed(self, msg: Float32):
        if math.isfinite(msg.data):
            self.target_speed = max(0.0, float(msg.data))

    def _reference_age_sec(self):
        if self.reference_time is None:
            return math.inf
        return max(
            0.0,
            (self.get_clock().now() - self.reference_time).nanoseconds * 1e-9,
        )

    def _reference_array(self, state):
        msg = self.reference_path
        if msg is None:
            return None
        n = self.mpc.control_horizon + 1
        if len(msg.poses) < n:
            self.get_logger().warn(
                f"Reference path has {len(msg.poses)} poses, need {n}",
                throttle_duration_sec=2.0,
            )
            return None

        ref = np.zeros((4, n), dtype=float)
        for k, stamped in enumerate(msg.poses[:n]):
            pose = stamped.pose
            ref[0, k] = float(pose.position.x)
            ref[1, k] = float(pose.position.y)
            ref[2, k] = self.target_speed
            ref[3, k] = yaw_from_quaternion(pose.orientation)

        ref[3, :] = np.unwrap(ref[3, :])
        while ref[3, 0] - state[3] > math.pi:
            ref[3, :] -= 2.0 * math.pi
        while ref[3, 0] - state[3] < -math.pi:
            ref[3, :] += 2.0 * math.pi
        return ref

    def _clear_plan(self):
        with self._lock:
            self._plan_u = None
            self._plan_time = None
            self._plan_v0 = 0.0
        self.last_cmd_omega = 0.0
        self.last_cmd_time = None

    def _solve_loop(self):
        while not self._stop.is_set() and rclpy.ok():
            if (
                self.state is None
                or self._reference_age_sec() > self.reference_timeout_sec
            ):
                self._clear_plan()
                self._stop.wait(0.05)
                continue

            state = np.array(self.state, dtype=float)
            ref = self._reference_array(state)
            if ref is None:
                self._clear_plan()
                self._stop.wait(0.05)
                continue

            try:
                _, cmd = self.mpc.solve(state, ref, obstacle=None, max_iter=2)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(
                    f"MPC solve error: {exc}",
                    throttle_duration_sec=2.0,
                )
                self._clear_plan()
                self._stop.wait(0.05)
                continue

            with self._lock:
                self._plan_u = None if cmd is None else np.array(cmd)
                self._plan_time = self.get_clock().now()
                self._plan_v0 = float(state[2])

            if cmd is None:
                self.get_logger().warn(
                    "MPC infeasible; publishing stop",
                    throttle_duration_sec=1.0,
                )
            else:
                self.get_logger().info(
                    f"v={state[2]:.2f} target={self.target_speed:.2f} "
                    f"acc={cmd[0, 0]:+.2f} omega={cmd[1, 0]:+.3f} rad/s",
                    throttle_duration_sec=1.0,
                )
            self._stop.wait(max(0.02, self.dt * 0.25))

    def _publish_tick(self):
        if self.state is None:
            return
        with self._lock:
            plan = self._plan_u
            ptime = self._plan_time
            v0 = self._plan_v0

        # TwistStamped (Husarion diff_drive_controller requires use_stamped_vel: true)
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "base_link"

        if plan is None or ptime is None:
            self.cmd_pub.publish(out)
            return

        elapsed = (self.get_clock().now() - ptime).nanoseconds * 1e-9
        k = int(elapsed / self.dt)
        k = max(0, min(k, plan.shape[1] - 1))

        # ---- diff-drive command extraction ----
        # plan[0, k] = acceleration (m/s²)
        # plan[1, k] = angular velocity ω (rad/s)  ← DIRECT, no wheelbase conversion
        omega_cmd = float(plan[1, k])
        v_cmd = float(v0 + np.sum(plan[0, : k + 1]) * self.dt)
        v_cmd = float(np.clip(v_cmd, 0.0, self.mpc.max_speed))

        out.twist.linear.x = v_cmd
        out.twist.angular.z = self._smooth_omega(omega_cmd)
        self.cmd_pub.publish(out)

    def _smooth_omega(self, raw_omega):
        if not self.command_smoothing_enabled:
            self.last_cmd_omega = float(raw_omega)
            self.last_cmd_time = self.get_clock().now()
            return float(raw_omega)

        now = self.get_clock().now()
        if self.last_cmd_time is None:
            self.last_cmd_time = now
            self.last_cmd_omega = float(raw_omega)
            return float(raw_omega)

        dt = (now - self.last_cmd_time).nanoseconds * 1e-9
        if dt <= 1e-4:
            dt = 1.0 / self.publish_rate
        alpha = self.omega_smoothing_alpha
        filtered = (1.0 - alpha) * self.last_cmd_omega + alpha * float(raw_omega)
        smoothed = self._rate_limit(
            filtered, self.last_cmd_omega, self.max_omega_rate, dt
        )
        self.last_cmd_time = now
        self.last_cmd_omega = smoothed
        return smoothed

    @staticmethod
    def _rate_limit(value, previous, max_rate, dt):
        if max_rate <= 0.0 or dt <= 0.0:
            return float(value)
        step = max_rate * dt
        return float(np.clip(value, previous - step, previous + step))

    def destroy_node(self):
        self._stop.set()
        if hasattr(self, "worker") and self.worker.is_alive():
            self.worker.join(timeout=5.0)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MpcDriveNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
