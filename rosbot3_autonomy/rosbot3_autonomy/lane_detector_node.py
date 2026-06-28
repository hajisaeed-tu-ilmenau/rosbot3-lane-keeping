#!/usr/bin/env python3
"""
Lane detector node — sliding window on BEV image.

Pipeline:
  BEV image → grayscale → binary threshold → column histogram
  → sliding windows → 2nd-degree polyfit per lane
  → lateral offset from lane centre published as Float32

Subscribes:
  /rosbot3/debug/camera/bev       (sensor_msgs/Image)

Publishes:
  /rosbot3/lane/center_offset     (std_msgs/Float32)
      Lateral offset of the robot from the lane centre (metres).
      Positive  → robot is to the LEFT  of centre (steer right / negative ω).
      Negative  → robot is to the RIGHT of centre (steer left  / positive ω).

  /rosbot3/debug/lane/detection   (sensor_msgs/Image)
      Debug visualisation: binary BEV + sliding windows + fitted curves +
      centre line + histogram strip at the bottom.

Usage:
  ros2 run rosbot3_autonomy lane_detector_node
"""

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from cv_bridge import CvBridge


# ---------------------------------------------------------------------------
# Sliding window parameters
# ---------------------------------------------------------------------------
N_WINDOWS    = 9    # vertical slices
WINDOW_WIDTH = 35   # half-width of each search window (pixels)
MIN_PIXELS   = 15   # min pixels to re-centre a window

# ---------------------------------------------------------------------------
# BEV physical scale — must match camera_debug_node.py constants
# ---------------------------------------------------------------------------
BEV_FORWARD_M  = 0.9
BEV_SIDE_M     = 1.5   # must match camera_debug_node.py
BEV_OUTPUT_W   = 480
BEV_OUTPUT_H   = 640

# ---------------------------------------------------------------------------
# Lane geometry constraints
# ---------------------------------------------------------------------------
MIN_LANE_WIDTH_M  = 0.18   # narrower than this → both windows on same line
MAX_LANE_WIDTH_M  = 1.20   # wider than this → something is wrong
EXPECTED_LANE_W_M = 0.55   # fallback lane width when one line is missing


class LaneDetectorNode(Node):

    def __init__(self):
        super().__init__("lane_detector_node")

        # Parameters
        self.declare_parameter("bev_topic",              "/rosbot3/debug/camera/bev")
        self.declare_parameter("threshold_value",        150)
        self.declare_parameter("publish_debug",          True)
        # lane_side:
        #   "right" → between centre dashed line and right solid line
        #   "left"  → between left solid line and centre dashed line
        #   "full"  → entire road (left solid to right solid)
        self.declare_parameter("lane_side",              "right")
        # expected_lane_width_m: used for fallback when one line is lost
        self.declare_parameter("expected_lane_width_m",  EXPECTED_LANE_W_M)
        # min_search_sep_m: right search starts this far right of left_base
        self.declare_parameter("min_search_sep_m",       0.15)

        self._bev_topic        = self.get_parameter("bev_topic").value
        self._thresh_val       = self.get_parameter("threshold_value").value
        self._do_debug         = self.get_parameter("publish_debug").value
        self._lane_side        = self.get_parameter("lane_side").value
        self._exp_lane_w_m     = self.get_parameter("expected_lane_width_m").value
        self._min_sep_m        = self.get_parameter("min_search_sep_m").value

        self._bridge    = CvBridge()
        self._px_per_m  = BEV_OUTPUT_W / (2.0 * BEV_SIDE_M)   # 160 px/m

        # Publishers
        qos = rclpy.qos.QoSProfile(depth=1)
        self._pub_offset = self.create_publisher(
            Float32, "/rosbot3/lane/center_offset", qos)
        self._pub_dbg = self.create_publisher(
            Image, "/rosbot3/debug/lane/detection", qos)

        # Subscriber
        self.create_subscription(Image, self._bev_topic, self._on_bev, 1)

        self.get_logger().info(
            f"Lane detector ready\n"
            f"  mode   : {self._lane_side}\n"
            f"  input  : {self._bev_topic}\n"
            f"  offset -> /rosbot3/lane/center_offset\n"
            f"  debug  -> /rosbot3/debug/lane/detection\n"
            f"  px/m={self._px_per_m:.1f}  min_sep={self._min_sep_m:.2f}m  "
            f"exp_lane={self._exp_lane_w_m:.2f}m"
        )

    # ------------------------------------------------------------------
    # Main callback
    # ------------------------------------------------------------------
    def _on_bev(self, msg: Image):
        try:
            bev = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"cv_bridge: {e}")
            return

        h, w = bev.shape[:2]

        # ── 1. Binary threshold on grayscale BEV ─────────────────────────
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        road_mask   = gray > 20
        road_pixels = gray[road_mask]
        if road_pixels.size < 500:
            return
        otsu_thresh = int(np.percentile(road_pixels, 70))
        _, binary   = cv2.threshold(gray, otsu_thresh, 255, cv2.THRESH_BINARY)
        binary[gray < 20] = 0   # blank warp-border black region

        # ── 2. Column histogram over full image ───────────────────────────
        # NOTE: in our BEV, lane markings are only visible in the TOP portion
        # (top = road ahead, bottom = blind spot directly below camera).
        # The standard "bottom half" histogram is wrong for our coordinate system.
        hist       = np.sum(binary, axis=0).astype(np.float32)
        mid        = w // 2
        quarter    = w // 4
        min_sep_px = int(self._min_sep_m * self._px_per_m)

        if self._lane_side == "right":
            # Left boundary = centre dashed line → search middle band
            left_base  = (mid - quarter) + int(
                np.argmax(hist[mid - quarter: mid + quarter]))
            # Right boundary = right solid line
            # KEY FIX: start right search min_sep_px past left_base so both
            # windows cannot lock onto the same (dashed) line.
            rs_start   = min(left_base + min_sep_px, w - 1)
            right_base = rs_start + int(np.argmax(hist[rs_start:]))

        elif self._lane_side == "left":
            left_base  = int(np.argmax(hist[:mid]))
            right_base = (mid - quarter) + int(
                np.argmax(hist[mid - quarter: mid + quarter]))
            rs_start   = left_base + min_sep_px
            if right_base < rs_start:
                right_base = rs_start + int(np.argmax(hist[rs_start:]))

        else:   # "full" — outermost peaks
            left_base  = int(np.argmax(hist[:mid]))
            right_base = mid + int(np.argmax(hist[mid:]))

        # ── 3. Lane width sanity check ────────────────────────────────────
        raw_width_px = right_base - left_base
        raw_width_m  = raw_width_px / self._px_per_m
        base_valid   = (MIN_LANE_WIDTH_M <= raw_width_m <= MAX_LANE_WIDTH_M)
        if not base_valid:
            # Fallback: reposition right_base using expected lane width
            right_base = left_base + int(self._exp_lane_w_m * self._px_per_m)
            right_base = min(right_base, w - 1)

        # ── 4. Sliding window search ──────────────────────────────────────
        win_h    = h // N_WINDOWS
        nzy, nzx = binary.nonzero()

        left_xs, left_ys   = [], []
        right_xs, right_ys = [], []
        left_cur  = left_base
        right_cur = right_base

        dbg = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

        for i in range(N_WINDOWS):
            y_lo = h - (i + 1) * win_h
            y_hi = h - i * win_h

            xl_lo, xl_hi = left_cur  - WINDOW_WIDTH, left_cur  + WINDOW_WIDTH
            xr_lo, xr_hi = right_cur - WINDOW_WIDTH, right_cur + WINDOW_WIDTH

            # Green = confident detection, orange = fallback position
            r_colour = (0, 100, 255) if base_valid else (0, 165, 255)
            cv2.rectangle(dbg, (xl_lo, y_lo), (xl_hi, y_hi), (0, 255, 0),  2)
            cv2.rectangle(dbg, (xr_lo, y_lo), (xr_hi, y_hi), r_colour,     2)

            mask_l = ((nzy >= y_lo) & (nzy < y_hi) &
                      (nzx >= xl_lo) & (nzx < xl_hi))
            mask_r = ((nzy >= y_lo) & (nzy < y_hi) &
                      (nzx >= xr_lo) & (nzx < xr_hi))

            left_xs.extend(nzx[mask_l]);  left_ys.extend(nzy[mask_l])
            right_xs.extend(nzx[mask_r]); right_ys.extend(nzy[mask_r])

            if mask_l.sum() > MIN_PIXELS:
                left_cur = int(np.mean(nzx[mask_l]))
            if mask_r.sum() > MIN_PIXELS:
                right_cur = int(np.mean(nzx[mask_r]))
            else:
                # Right line lost in this slice — track expected separation
                right_cur = left_cur + int(self._exp_lane_w_m * self._px_per_m)

        # ── 5. Polynomial fit ─────────────────────────────────────────────
        left_fit  = self._polyfit(left_xs,  left_ys)
        right_fit = self._polyfit(right_xs, right_ys)

        # ── 6. Compute lateral offset ─────────────────────────────────────
        offset_m      = 0.0
        offset_source = "none"   # "both" | "left_est" | "none"
        # Evaluate polynomial at y = 12% from top (≈ centre of visible lane
        # markings). BEV top = road far ahead (visible); bottom = blind spot.
        y_bot         = float(h * 0.12)

        if left_fit is not None and right_fit is not None:
            x_left  = float(np.polyval(left_fit,  y_bot))
            x_right = float(np.polyval(right_fit, y_bot))
            w_m     = abs(x_right - x_left) / self._px_per_m

            if MIN_LANE_WIDTH_M <= w_m <= MAX_LANE_WIDTH_M:
                lane_cx_px    = (x_left + x_right) / 2.0
                offset_m      = (lane_cx_px - w / 2.0) / self._px_per_m
                offset_source = "both"
                self._draw_lane(dbg, left_fit, right_fit, h, w)
            else:
                right_fit = None   # invalid — fall through to fallback

        if offset_source == "none" and left_fit is not None:
            # Estimate lane centre from left line + half expected lane width
            x_left        = float(np.polyval(left_fit, y_bot))
            lane_cx_px    = x_left + (self._exp_lane_w_m / 2.0) * self._px_per_m
            offset_m      = (lane_cx_px - w / 2.0) / self._px_per_m
            offset_source = "left_est"
            self._draw_single(dbg, left_fit, h, w, (255, 80, 0))

        msg_out      = Float32()
        msg_out.data = float(offset_m)
        self._pub_offset.publish(msg_out)

        # ── 7. Debug annotations ──────────────────────────────────────────
        src_label = {"both": "BOTH", "left_est": "L+EST", "none": "LOST"}
        colour    = {"both": (0, 255, 255), "left_est": (0, 165, 255),
                     "none": (0, 0, 255)}
        cv2.putText(dbg,
                    f"{src_label[offset_source]}  {offset_m:+.3f} m  "
                    f"sep={raw_width_m:.2f}m",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    colour[offset_source], 2)

        # Histogram strip (60 px tall) appended below the BEV debug image
        hist_h   = 60
        hist_img = np.zeros((hist_h, w, 3), dtype=np.uint8)
        h_max    = hist.max() if hist.max() > 0 else 1
        for x_i in range(w):
            bar = int(hist[x_i] / h_max * (hist_h - 2))
            cv2.line(hist_img, (x_i, hist_h - 1),
                     (x_i, hist_h - 1 - bar), (200, 200, 200), 1)
        # Mark bases, midpoint, and right-search start
        rs_start_px = min(left_base + min_sep_px, w - 1)
        cv2.line(hist_img, (left_base,   0), (left_base,   hist_h - 1), (0, 255, 0),     2)
        cv2.line(hist_img, (right_base,  0), (right_base,  hist_h - 1), (0, 100, 255),   2)
        cv2.line(hist_img, (rs_start_px, 0), (rs_start_px, hist_h - 1), (0, 255, 255),   1)  # yellow = search start
        cv2.line(hist_img, (mid,         0), (mid,         hist_h - 1), (100, 100, 100), 1)

        combined = np.vstack([dbg, hist_img])
        self._pub_dbg.publish(
            self._bridge.cv2_to_imgmsg(combined, encoding="bgr8",
                                       header=msg.header))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _polyfit(xs, ys):
        """Fit x = a*y² + b*y + c.  Returns coeffs or None if too few points."""
        if len(xs) < 15:
            return None
        try:
            return np.polyfit(ys, xs, 2)
        except np.linalg.LinAlgError:
            return None

    @staticmethod
    def _draw_lane(img, left_fit, right_fit, h, w):
        """Fill lane region and draw fitted curves + centre line."""
        y_pts     = np.linspace(0, h - 1, 60).astype(int)
        left_pts  = np.clip(np.polyval(left_fit,  y_pts).astype(int), 0, w - 1)
        right_pts = np.clip(np.polyval(right_fit, y_pts).astype(int), 0, w - 1)
        cx_pts    = ((left_pts + right_pts) / 2).astype(int)

        pts_l   = np.column_stack([left_pts,  y_pts])
        pts_r   = np.column_stack([right_pts, y_pts[::-1]])
        overlay = img.copy()
        cv2.fillPoly(overlay, [np.vstack([pts_l, pts_r])], (0, 60, 0))
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)

        for x, y in zip(left_pts,  y_pts):
            cv2.circle(img, (x, y), 3, (255, 80, 0),  -1)
        for x, y in zip(right_pts, y_pts):
            cv2.circle(img, (x, y), 3, (0, 80, 255),  -1)
        for x, y in zip(cx_pts,    y_pts):
            cv2.circle(img, (x, y), 2, (0, 255, 255), -1)

    @staticmethod
    def _draw_single(img, fit, h, w, colour):
        """Draw a single fitted lane line."""
        y_pts = np.linspace(0, h - 1, 60).astype(int)
        x_pts = np.clip(np.polyval(fit, y_pts).astype(int), 0, w - 1)
        for x, y in zip(x_pts, y_pts):
            cv2.circle(img, (x, y), 3, colour, -1)


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetectorNode()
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
