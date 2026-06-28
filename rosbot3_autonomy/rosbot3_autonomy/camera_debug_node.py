#!/usr/bin/env python3
"""Camera debug node for ROSbot3 lane vision.

Publishes three debug image topics:
  ~/raw        — raw RGB feed from OAK-D
  ~/bev        — bird's-eye-view (perspective-warped)
  ~/footprint  — raw image with robot footprint projected in

Usage:
    ros2 run rosbot3_autonomy camera_debug_node

Topics subscribed:
    /rosbot3/oak/rgb/color         (sensor_msgs/Image)
    /rosbot3/oak/camera_info       (sensor_msgs/CameraInfo)

Topics published:
    /rosbot3/debug/camera/raw       (sensor_msgs/Image)
    /rosbot3/debug/camera/bev       (sensor_msgs/Image)
    /rosbot3/debug/camera/footprint (sensor_msgs/Image)
"""

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import tf2_ros
from geometry_msgs.msg import TransformStamped


# ROSbot3 PRO footprint (meters, relative to base_link centre)
#   Width  = 0.230 m  (from controllers.yaml)
#   Length = 0.270 m  (physical chassis)
#   Height = 0.220 m  (approx to top of body)
ROBOT_W = 0.230
ROBOT_L = 0.270
ROBOT_H = 0.220   # used for 3-D corners projection

# BEV warp region (meters, in base_link frame)
# Tune these to control how much road the BEV covers.
# Reduce FORWARD_M if too much sky appears in the BEV top half.
BEV_FORWARD_M  = 0.9   # how far ahead to look (m)
BEV_BACKWARD_M = 0.05  # how far behind robot centre
BEV_SIDE_M     = 1.5   # half-width left/right (m) — wide enough to see both solid lines
BEV_OUTPUT_W   = 480   # output image width  (pixels)
BEV_OUTPUT_H   = 640   # output image height (pixels)


class CameraDebugNode(Node):
    def __init__(self):
        super().__init__("camera_debug_node")

        self.declare_parameter("image_topic",       "/rosbot3/oak/rgb/color")
        # Use stereo/camera_info as fallback — same K matrix as RGB in simulation
        self.declare_parameter("camera_info_topic", "/rosbot3/oak/stereo/camera_info")
        self.declare_parameter("base_frame",        "rosbot3/base_link")
        self.declare_parameter("camera_frame",      "rosbot3/oak_rgb_camera_optical_frame")

        self._img_topic   = self.get_parameter("image_topic").value
        self._info_topic  = self.get_parameter("camera_info_topic").value
        self._base_frame  = self.get_parameter("base_frame").value
        self._cam_frame   = self.get_parameter("camera_frame").value

        self._bridge = CvBridge()
        self._K      = None   # 3×3 camera matrix
        self._H_bev  = None   # 3×3 homography for BEV

        # TF
        self._tf_buf    = tf2_ros.Buffer()
        self._tf_listen = tf2_ros.TransformListener(self._tf_buf, self)

        # Retry BEV homography every second until TF is available
        self._bev_retry_timer = self.create_timer(1.0, self._retry_bev_homography)

        # Publishers
        qos = rclpy.qos.QoSProfile(depth=1)
        self._pub_raw  = self.create_publisher(Image, "/rosbot3/debug/camera/raw",       qos)
        self._pub_bev  = self.create_publisher(Image, "/rosbot3/debug/camera/bev",       qos)
        self._pub_fp   = self.create_publisher(Image, "/rosbot3/debug/camera/footprint", qos)

        # Subscribers
        self.create_subscription(CameraInfo, self._info_topic, self._on_info, 1)
        self.create_subscription(Image,      self._img_topic,  self._on_image, 1)

        self.get_logger().info(
            f"Camera debug node ready\n"
            f"  image  : {self._img_topic}\n"
            f"  info   : {self._info_topic}\n"
            f"  raw    -> /rosbot3/debug/camera/raw\n"
            f"  bev    -> /rosbot3/debug/camera/bev\n"
            f"  footprint -> /rosbot3/debug/camera/footprint"
        )

    # ------------------------------------------------------------------ #
    #  Camera info                                                         #
    # ------------------------------------------------------------------ #
    def _on_info(self, msg: CameraInfo):
        if self._K is not None:
            return   # already initialised
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if K[0, 0] < 1.0:
            return   # zero / uninitialised matrix
        self._K = K
        self._img_w = msg.width
        self._img_h = msg.height
        self.get_logger().info(
            f"Camera intrinsics received: {msg.width}×{msg.height}  "
            f"fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}"
        )
        self._build_bev_homography()

    def _retry_bev_homography(self):
        """Timer callback: retry BEV homography until TF is available."""
        if self._H_bev is not None:
            self._bev_retry_timer.cancel()
            return
        if self._K is None:
            return   # camera info not yet received
        self._build_bev_homography()

    def _build_bev_homography(self):
        """Compute homography from camera image → BEV image.

        We map four ground-plane points (in front of the robot) from
        image-pixel space to a rectified top-down pixel space.
        These are approximate; tune BEV_* constants above.
        """
        if self._K is None:
            return

        # Four corners of the ground region we want to flatten (metres, base_link frame)
        # x = forward, y = left, z = 0 (ground)
        # We'll try to get the camera extrinsics from TF; fall back to a rough estimate.
        try:
            tf: TransformStamped = self._tf_buf.lookup_transform(
                self._cam_frame, self._base_frame, rclpy.time.Time()
            )
            t = tf.transform.translation
            q = tf.transform.rotation
            # Convert quaternion → rotation matrix
            R = self._quat_to_rot(q.x, q.y, q.z, q.w)
            tvec = np.array([[t.x], [t.y], [t.z]])
        except Exception as e:
            # TF not yet available — the retry timer will call us again in 1 s.
            self.get_logger().info(
                f"BEV waiting for TF ({self._cam_frame} → {self._base_frame}): {e}",
                throttle_duration_sec=5.0)
            return

        # Ground-plane corners in base_link (x-forward, y-left, z-up)
        src_m = np.array([
            [ BEV_FORWARD_M,  -BEV_SIDE_M,  0],
            [ BEV_FORWARD_M,   BEV_SIDE_M,  0],
            [-BEV_BACKWARD_M, -BEV_SIDE_M,  0],
            [-BEV_BACKWARD_M,  BEV_SIDE_M,  0],
        ], dtype=np.float64)

        # Project each corner into image pixels using K · [R | t]
        pts_cam = (R @ src_m.T + tvec)  # 3×4
        # camera frame: x-right, y-down, z-forward (optical convention)
        # base_link:    x-forward, y-left, z-up
        # Reorder base_link → optical: x_opt=y_base, y_opt=-z_base, z_opt=x_base?
        # Actually easier to just use the full TF chain.
        # With the fallback, approximate directly:
        pts_img_h = self._K @ pts_cam          # 3×4 homogeneous
        pts_img   = (pts_img_h[:2] / pts_img_h[2]).T  # 4×2

        # Destination corners in BEV pixel space
        # BEV: top = far (forward), bottom = near (behind camera)
        dst_px = np.array([
            [BEV_OUTPUT_W,     0             ],   # far-right
            [0,                0             ],   # far-left
            [BEV_OUTPUT_W,     BEV_OUTPUT_H  ],   # near-right
            [0,                BEV_OUTPUT_H  ],   # near-left
        ], dtype=np.float64)

        H, _ = cv2.findHomography(pts_img.astype(np.float32),
                                   dst_px.astype(np.float32))
        if H is not None:
            self._H_bev = H
            self.get_logger().info("BEV homography computed.")

    # ------------------------------------------------------------------ #
    #  Image callback                                                      #
    # ------------------------------------------------------------------ #
    def _on_image(self, msg: Image):
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"cv_bridge error: {e}")
            return

        stamp = msg.header.stamp

        # 1. Raw --------------------------------------------------------
        self._pub_raw.publish(
            self._bridge.cv2_to_imgmsg(frame, encoding="bgr8",
                                        header=msg.header))

        # 2. BEV --------------------------------------------------------
        if self._H_bev is None:
            blank = np.zeros((BEV_OUTPUT_H, BEV_OUTPUT_W, 3), dtype=np.uint8)
            cv2.putText(blank, "BEV: waiting for TF...",
                        (20, BEV_OUTPUT_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 165, 255), 2)
            self._pub_bev.publish(
                self._bridge.cv2_to_imgmsg(blank, encoding="bgr8", header=msg.header))
        if self._H_bev is not None:
            h = frame.shape[0]
            # Shift homography to look at the lower (road) portion of the frame.
            # crop_y is the row we treat as the new top of the useful image.
            crop_y = int(h * 0.45)
            # Zero out sky above crop_y so any BEV pixel that maps there is black.
            masked = frame.copy()
            masked[:crop_y, :] = 0
            # T_crop shifts pixel coords so the homography looks at rows ≥ crop_y.
            T_crop = np.array([[1, 0, 0], [0, 1, -crop_y], [0, 0, 1]], dtype=np.float64)
            H_adj = self._H_bev @ np.linalg.inv(T_crop)
            bev = cv2.warpPerspective(masked, H_adj,
                                       (BEV_OUTPUT_W, BEV_OUTPUT_H),
                                       borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=(0, 0, 0))
            bev = self._draw_bev_grid(bev)
            self._pub_bev.publish(
                self._bridge.cv2_to_imgmsg(bev, encoding="bgr8", header=msg.header))

        # 3. Footprint = raw camera + ground-plane footprint projected onto it
        fp = self._draw_footprint(frame.copy())
        self._pub_fp.publish(
            self._bridge.cv2_to_imgmsg(fp, encoding="bgr8", header=msg.header))

    # ------------------------------------------------------------------ #
    #  Footprint projection                                                #
    # ------------------------------------------------------------------ #
    def _draw_footprint(self, frame: np.ndarray) -> np.ndarray:
        """Project the robot ground-plane footprint into the camera image.

        Projects the 4 base corners (z=0 in base_link) into the image.
        These appear near the bottom of the forward-facing camera view.
        """
        if self._K is None:
            cv2.putText(frame, "Waiting for camera_info...",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 165, 255), 2)
            return frame

        try:
            tf: TransformStamped = self._tf_buf.lookup_transform(
                self._cam_frame, self._base_frame, rclpy.time.Time()
            )
        except Exception:
            cv2.putText(frame, "Waiting for TF...",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 165, 255), 2)
            return frame

        t = tf.transform.translation
        q = tf.transform.rotation
        R    = self._quat_to_rot(q.x, q.y, q.z, q.w)
        tvec = np.array([t.x, t.y, t.z], dtype=np.float64)

        hw = ROBOT_W / 2
        hl = ROBOT_L / 2

        # Ground plane footprint corners (z=0 in base_link)
        corners_base = np.array([
            [ hl,  hw, 0],   # front-left
            [ hl, -hw, 0],   # front-right
            [-hl, -hw, 0],   # rear-right
            [-hl,  hw, 0],   # rear-left
        ], dtype=np.float64)

        # Also project 1.0 m and 2.0 m ahead as distance markers
        markers_base = np.array([
            [1.0,  0.3, 0],
            [1.0, -0.3, 0],
            [2.0,  0.3, 0],
            [2.0, -0.3, 0],
        ], dtype=np.float64)

        def project(pts):
            cam = (R @ pts.T).T + tvec   # N×3 in camera frame
            visible = cam[:, 2] > 0.02   # in front of camera
            proj_h = (self._K @ cam.T)   # 3×N
            proj   = (proj_h[:2] / proj_h[2]).T.astype(np.int32)  # N×2
            return proj, visible

        h, w = frame.shape[:2]

        def in_frame(pt):
            return 0 <= pt[0] < w and 0 <= pt[1] < h

        # --- Footprint rectangle ---
        pts, vis = project(corners_base)
        order = [0, 1, 2, 3]
        for i in range(4):
            a, b = order[i], order[(i + 1) % 4]
            if vis[a] and vis[b] and in_frame(pts[a]) and in_frame(pts[b]):
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 3)
        for i, pt in enumerate(pts):
            if vis[i] and in_frame(pt):
                cv2.circle(frame, tuple(pt), 5, (0, 255, 0), -1)

        # --- Distance markers + corridor lines ---
        mpts, mvis = project(markers_base)
        for i in range(0, 4, 2):   # pairs: (0,1)=1m, (2,3)=2m
            a, b = i, i + 1
            if mvis[a] and mvis[b] and in_frame(mpts[a]) and in_frame(mpts[b]):
                dist = 1 if i == 0 else 2
                cv2.line(frame, tuple(mpts[a]), tuple(mpts[b]), (0, 165, 255), 2)
                mid = ((mpts[a][0] + mpts[b][0]) // 2,
                       (mpts[a][1] + mpts[b][1]) // 2 - 8)
                cv2.putText(frame, f"{dist}m", mid,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        # Corridor: connect left edges and right edges across distances
        # left: indices 0(1m-left) and 2(2m-left), right: 1 and 3
        for side in [(0, 2), (1, 3)]:
            a, b = side
            if (mvis[a] and mvis[b] and
                    in_frame(mpts[a]) and in_frame(mpts[b])):
                cv2.line(frame, tuple(mpts[a]), tuple(mpts[b]),
                         (0, 165, 255), 1, cv2.LINE_AA)

        cv2.putText(frame, "ROSbot3 footprint",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
        return frame

    # ------------------------------------------------------------------ #
    #  BEV grid overlay                                                    #
    # ------------------------------------------------------------------ #
    def _draw_bev_grid(self, bev: np.ndarray) -> np.ndarray:
        """Draw faint distance grid on the BEV image."""
        total_m  = BEV_FORWARD_M + BEV_BACKWARD_M
        px_per_m = BEV_OUTPUT_H / total_m
        color = (80, 80, 80)
        step_m = 0.5
        step_px = int(px_per_m * step_m)
        for y in range(0, BEV_OUTPUT_H, step_px):
            cv2.line(bev, (0, y), (BEV_OUTPUT_W, y), color, 1)
        for x in range(0, BEV_OUTPUT_W, BEV_OUTPUT_W // 4):
            cv2.line(bev, (x, 0), (x, BEV_OUTPUT_H), color, 1)
        # Centre line
        cx = BEV_OUTPUT_W // 2
        cv2.line(bev, (cx, 0), (cx, BEV_OUTPUT_H), (0, 80, 0), 1)
        # Car rectangle in BEV
        car_w_px = int(ROBOT_W  / (2 * BEV_SIDE_M) * BEV_OUTPUT_W)
        car_h_px = int(ROBOT_L  / total_m * BEV_OUTPUT_H)
        car_x0   = (BEV_OUTPUT_W - car_w_px) // 2
        # car sits at BEV_BACKWARD_M from bottom
        car_y0   = BEV_OUTPUT_H - int(BEV_BACKWARD_M / total_m * BEV_OUTPUT_H) - car_h_px
        cv2.rectangle(bev, (car_x0, car_y0),
                      (car_x0 + car_w_px, car_y0 + car_h_px),
                      (0, 255, 0), 2)
        cv2.putText(bev, "ROSbot3", (car_x0 + 4, car_y0 + car_h_px // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        return bev

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _quat_to_rot(x, y, z, w) -> np.ndarray:
        """Quaternion → 3×3 rotation matrix."""
        return np.array([
            [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
            [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
            [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
        ], dtype=np.float64)


def main(args=None):
    rclpy.init(args=args)
    node = CameraDebugNode()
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
