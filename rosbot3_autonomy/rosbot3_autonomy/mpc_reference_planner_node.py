#!/usr/bin/env python3
"""ROSbot3 adapter for the MPC reference planner.

Thin wrapper over qcar2_autonomy.mpc_reference_planner_node.
ROSbot3-specific topic and config overrides are supplied via the launch file:
    odom_topic:       /model/rosbot3/odometry
    lane_model_topic: /rosbot3/lane/model
    config_path:      <path to rosbot3_autonomy config/mpc.yaml>
    waypoints_path:   <path to recorded track_waypoints.npy>

The reference planner publishes nav_msgs/Path to /mpc/reference_path and
std_msgs/Float32 to /mpc/target_speed, which the rosbot3_autonomy
mpc_drive_node consumes. The path computation (OvertakePlanner, speed
profiles, lane fusion) is the same for both Ackermann and diff-drive robots.
"""
from qcar2_autonomy.mpc_reference_planner_node import main  # noqa: F401

__all__ = ["main"]
