#!/usr/bin/env python3
"""
Lane controller node — P controller with EMA smoothing on BEV offset.

Design decisions:
  - Publishes cmd_vel at a fixed 10 Hz regardless of offset arrival rate,
    so the diff_drive 0.5 s cmd_vel timeout is never hit.
  - Offset is smoothed with an exponential moving average (EMA) to
    suppress BEV measurement noise before it reaches the gain.
  - Derivative term is intentionally omitted — raw BEV derivatives are
    too noisy; a pure P on the smoothed signal is more stable.
  - Dead zone: offsets < dead_zone_m are treated as zero (avoids jitter
    when the robot is already well-centred).
  - Safety: stops if no offset received for timeout_s seconds.
  - invert_steering: flip sign in case left/right is wrong for your setup.

Tuning guide (start here, adjust one at a time):
  1. Keep forward_speed low (0.18 m/s) until steering is stable.
  2. Raise k_p from 1.0 until the robot corrects smoothly — typically 1.0–2.0.
  3. If it overshoots/oscillates, raise ema_alpha toward 0.5 (more smoothing).
  4. Once stable at low speed, raise forward_speed.

Subscribes:
  /rosbot3/lane/center_offset  (std_msgs/Float32)
      Positive  → robot LEFT  of centre → steer right (negative ω)
      Negative  → robot RIGHT of centre → steer left  (positive ω)

Publishes:
  /rosbot3/cmd_vel  (geometry_msgs/TwistStamped)  at 10 Hz
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from geometry_msgs.msg import TwistStamped


class LaneControllerNode(Node):

    def __init__(self):
        super().__init__("lane_controller_node")

        # ---------- parameters ----------
        self.declare_parameter("k_p",            1.0)   # proportional gain
        self.declare_parameter("ema_alpha",       0.3)   # EMA smoothing (0=no update, 1=no filter)
        self.declare_parameter("forward_speed",   0.18)  # m/s
        self.declare_parameter("max_omega",       1.0)   # rad/s clamp
        self.declare_parameter("dead_zone_m",     0.03)  # m — ignore tiny offsets
        self.declare_parameter("timeout_s",       1.0)   # s — stop if lane lost
        self.declare_parameter("invert_steering", False) # flip sign if robot turns wrong way
        # target_offset_m: where in the lane the robot should sit.
        #   0.0  = road centre (between both lines)
        #  -0.3  = right lane centre (right of dashed line) ← use this
        #  +0.3  = left lane centre
        self.declare_parameter("target_offset_m", -0.3)
        self.declare_parameter("cmd_vel_topic",   "/rosbot3/cmd_vel")
        self.declare_parameter("offset_topic",    "/rosbot3/lane/center_offset")

        self._k_p     = self.get_parameter("k_p").value
        self._alpha   = self.get_parameter("ema_alpha").value
        self._speed   = self.get_parameter("forward_speed").value
        self._max_w   = self.get_parameter("max_omega").value
        self._dz      = self.get_parameter("dead_zone_m").value
        self._timeout = self.get_parameter("timeout_s").value
        self._invert  = self.get_parameter("invert_steering").value
        self._target  = self.get_parameter("target_offset_m").value

        # ---------- state ----------
        self._smoothed_offset: float = 0.0
        self._last_offset_time       = None   # rclpy.Time
        self._lane_ok: bool          = False

        # ---------- pub / sub ----------
        qos = rclpy.qos.QoSProfile(depth=1)
        self._pub = self.create_publisher(
            TwistStamped,
            self.get_parameter("cmd_vel_topic").value,
            qos,
        )
        self.create_subscription(
            Float32,
            self.get_parameter("offset_topic").value,
            self._on_offset,
            1,
        )

        # Fixed-rate control loop (10 Hz) — keeps cmd_vel alive
        self.create_timer(0.10, self._control_loop)

        self.get_logger().info(
            f"Lane controller ready — "
            f"k_p={self._k_p}  ema_alpha={self._alpha}  "
            f"v={self._speed} m/s  max_ω={self._max_w} rad/s  "
            f"dead_zone={self._dz} m  invert={self._invert}"
        )

    # ------------------------------------------------------------------
    def _on_offset(self, msg: Float32):
        """Update EMA-smoothed offset whenever a new measurement arrives."""
        raw = msg.data
        # EMA: smooth = alpha * raw + (1 - alpha) * prev_smooth
        self._smoothed_offset = (
            self._alpha * raw + (1.0 - self._alpha) * self._smoothed_offset
        )
        self._last_offset_time = self.get_clock().now()
        self._lane_ok = True

    def _control_loop(self):
        """Publish cmd_vel at 10 Hz using the latest smoothed offset."""
        # Check timeout
        if self._last_offset_time is not None:
            age = (self.get_clock().now() - self._last_offset_time).nanoseconds * 1e-9
            if age > self._timeout:
                if self._lane_ok:
                    self.get_logger().warn("Lane lost — stopping robot")
                    self._lane_ok = False
                self._send(0.0, 0.0)
                return
        else:
            # No offset ever received yet — wait silently
            self._send(0.0, 0.0)
            return

        # Error = how far robot is from its desired lane position
        error = self._smoothed_offset - self._target

        # Dead zone around target
        if abs(error) < self._dz:
            error = 0.0

        # P control
        omega = -self._k_p * error
        if self._invert:
            omega = -omega

        # Clamp
        omega = max(-self._max_w, min(self._max_w, omega))

        # Slow down proportionally when steering hard
        speed = self._speed * (1.0 - 0.3 * abs(omega) / self._max_w)

        self._send(speed, omega)

    def _send(self, v: float, omega: float):
        msg = TwistStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x  = float(v)
        msg.twist.angular.z = float(omega)
        self._pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LaneControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._send(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
