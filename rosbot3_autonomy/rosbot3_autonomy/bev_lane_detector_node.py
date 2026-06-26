#!/usr/bin/env python3
"""ROSbot3 adapter for the BEV lane detector.

This is a thin wrapper over qcar2_autonomy.bev_lane_detector_node.
The only ROSbot3-specific change is the camera topic default, which is
overridden via the launch file parameter:
    camera_topic: /rosbot3/front_camera/image

All logic (OpenCV BEV pipeline, sliding-window tracking, LaneModel publishing)
is inherited unchanged from the original implementation.
"""
from qcar2_autonomy.bev_lane_detector_node import main  # noqa: F401

__all__ = ["main"]
