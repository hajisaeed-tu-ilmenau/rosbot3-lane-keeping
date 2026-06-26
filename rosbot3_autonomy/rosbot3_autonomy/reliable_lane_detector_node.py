#!/usr/bin/env python3
"""ROSbot3 adapter for the reliable lane detector.

Thin wrapper over qcar2_autonomy.reliable_lane_detector_node.
ROSbot3-specific topic overrides are supplied via the launch file:
    camera_topic: /rosbot3/front_camera/image
    lane_model_topic: /rosbot3/lane/model
"""
from qcar2_autonomy.reliable_lane_detector_node import main  # noqa: F401

__all__ = ["main"]
