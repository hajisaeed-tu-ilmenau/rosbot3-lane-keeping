#!/usr/bin/env python3
"""Launch world + robot + full lane-keeping stack (MPC + lane detector)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg_bringup  = get_package_share_directory("rosbot3_bringup")
    pkg_autonomy = get_package_share_directory("rosbot3_autonomy")

    return LaunchDescription([
        DeclareLaunchArgument("world",        default_value="lab_track"),
        DeclareLaunchArgument("waypoints",    default_value="~/rb3_ws/track_waypoints.npy"),
        DeclareLaunchArgument("target_speed", default_value="0.35"),
        DeclareLaunchArgument("detector",     default_value="reliable",
                              description="Lane detector to use: reliable | bev"),

        # Bring up world + robot + bridge
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_bringup, "launch", "autonomy.launch.py")
            ),
            launch_arguments={"world": LaunchConfiguration("world")}.items(),
        ),
    ])
