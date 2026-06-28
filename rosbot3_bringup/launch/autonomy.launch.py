#!/usr/bin/env python3
"""Full autonomy stack: Gazebo world + ROSbot3 + MPC.

Launch sequence:
  1. Gazebo Harmonic with the lab_track SDF world (from qcar2_worlds)
  2. ROSbot3 spawn via Husarion spawn_robot.yaml (ros2_control + EKF + bridge)
  3. MPC autonomy nodes

Usage:
    ros2 launch rosbot3_bringup autonomy.launch.py
    ros2 launch rosbot3_bringup autonomy.launch.py x:=0.0 y:=-6.20 target_speed:=0.30
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.conditions import IfCondition
from launch_ros.actions import Node


def generate_launch_description():
    pkg_autonomy = get_package_share_directory("rosbot3_autonomy")
    pkg_worlds   = get_package_share_directory("qcar2_worlds")
    pkg_gz_spawn = get_package_share_directory("rosbot_gazebo")

    lab_track_sdf  = os.path.join(pkg_worlds, "worlds", "lab_track.sdf")
    solver_cfg     = os.path.join(pkg_autonomy, "config", "mpc.yaml")
    default_wp     = os.path.join(pkg_autonomy, "config", "track_waypoints.npy")

    return LaunchDescription([
        # ---- spawn pose ----
        DeclareLaunchArgument("x",   default_value="0.0"),
        DeclareLaunchArgument("y",   default_value="-6.20"),
        DeclareLaunchArgument("z",   default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),

        # ---- autonomy params ----
        DeclareLaunchArgument("waypoints_path",      default_value=default_wp),
        DeclareLaunchArgument("target_speed",        default_value="0.35"),
        DeclareLaunchArgument("lane_fusion_enabled", default_value="false"),
        DeclareLaunchArgument("start_mpc",           default_value="true",
                              description="Set false to spawn robot only (use for waypoint recording)"),
        DeclareLaunchArgument("start_camera_debug",  default_value="true",
                              description="Launch camera_debug_node (BEV + footprint views)"),
        DeclareLaunchArgument("start_lane_control", default_value="false",
                              description="Launch lane detector only (MPC still drives; lane offset published for fusion)"),

        # These env vars are read by spawn_robot.yaml as argument defaults
        SetEnvironmentVariable("ROBOT_MODEL",     "rosbot"),
        SetEnvironmentVariable("ROBOT_NAMESPACE", "rosbot3"),

        # Make Gazebo aware of the lab_track world and its assets
        SetEnvironmentVariable(
            "GZ_SIM_RESOURCE_PATH",
            os.path.join(pkg_worlds, "worlds") + ":" +
            os.path.join(pkg_worlds, "models") + ":" +
            os.environ.get("GZ_SIM_RESOURCE_PATH", ""),
        ),

        # Make Gazebo find ros2_control system plugin from the ROS install
        SetEnvironmentVariable(
            "GZ_SIM_SYSTEM_PLUGIN_PATH",
            "/opt/ros/jazzy/lib:" +
            os.environ.get("GZ_SIM_SYSTEM_PLUGIN_PATH", ""),
        ),

        # 1. Gazebo Harmonic with the lab_track world
        ExecuteProcess(
            cmd=["gz", "sim", "-r", lab_track_sdf],
            output="screen",
        ),

        # 1b. Clock bridge — must run early so controllers get sim time
        #     spawn_robot.yaml only bridges cmd_vel; /clock needs a separate bridge
        TimerAction(
            period=3.0,
            actions=[
                Node(
                    package="ros_gz_bridge",
                    executable="parameter_bridge",
                    name="gz_clock_bridge",
                    arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
                    output="screen",
                ),
            ],
        ),

        # 2. Spawn ROSbot3 via Husarion's official launch (delayed to let Gazebo start)
        TimerAction(
            period=12.0,
            actions=[
                IncludeLaunchDescription(
                    AnyLaunchDescriptionSource(
                        os.path.join(pkg_gz_spawn, "launch", "spawn_robot.yaml")
                    ),
                    launch_arguments={
                        "robot_model": "rosbot",
                        "namespace":   "rosbot3",
                        "x":    LaunchConfiguration("x"),
                        "y":    LaunchConfiguration("y"),
                        "z":    LaunchConfiguration("z"),
                        "yaw":  LaunchConfiguration("yaw"),
                        "rviz": "False",
                    }.items(),
                ),
            ],
        ),

        # 3. Camera debug node (BEV + footprint views) — starts after robot TF is live
        TimerAction(
            period=18.0,
            actions=[
                Node(
                    package="rosbot3_autonomy",
                    executable="camera_debug_node",
                    name="camera_debug_node",
                    output="screen",
                    condition=IfCondition(LaunchConfiguration("start_camera_debug")),
                ),
            ],
        ),

        # 4. Lane vision: detector only — publishes /rosbot3/lane/center_offset
        #    MPC continues to drive; offset is available for fusion or monitoring
        TimerAction(
            period=20.0,
            actions=[
                Node(
                    package="rosbot3_autonomy",
                    executable="lane_detector_node",
                    name="lane_detector_node",
                    output="screen",
                    parameters=[{"lane_side": "right"}],
                    condition=IfCondition(LaunchConfiguration("start_lane_control")),
                ),
            ],
        ),

        # 5. MPC autonomy nodes
        #    Pass start_mpc:=false to skip this block (e.g. during waypoint recording)
        TimerAction(
            period=16.0,
            actions=[
                IncludeLaunchDescription(
                    AnyLaunchDescriptionSource(
                        os.path.join(pkg_autonomy, "launch", "mpc.launch.py")
                    ),
                    launch_arguments={
                        "config_path":         solver_cfg,
                        "waypoints_path":      LaunchConfiguration("waypoints_path"),
                        "target_speed":        LaunchConfiguration("target_speed"),
                        "lane_fusion_enabled": LaunchConfiguration("lane_fusion_enabled"),
                        "odom_topic":          "/rosbot3/odometry/filtered",
                        "scan_topic":          "/rosbot3/scan",
                    }.items(),
                    condition=IfCondition(LaunchConfiguration("start_mpc")),
                ),
            ],
        ),
    ])
