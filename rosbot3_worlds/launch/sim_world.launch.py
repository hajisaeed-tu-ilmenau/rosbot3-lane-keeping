#!/usr/bin/env python3
"""Launch Gazebo Harmonic with the lab track world.

Reuses the world SDF from the qcar2_worlds package (both packages live in the
same ROS2 workspace, so the world file is shared — no duplication needed).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    # World SDF lives in qcar2_worlds; we just reference it from here
    pkg_worlds = get_package_share_directory("qcar2_worlds")

    return LaunchDescription([
        DeclareLaunchArgument("world", default_value="lab_track",
                              description="World name (without .sdf), found in qcar2_worlds/worlds/"),

        # Make Gazebo aware of the qcar2_worlds resource paths
        SetEnvironmentVariable(
            "GZ_SIM_RESOURCE_PATH",
            os.path.join(pkg_worlds, "worlds") + ":" +
            os.path.join(pkg_worlds, "models") + ":" +
            os.environ.get("GZ_SIM_RESOURCE_PATH", ""),
        ),

        ExecuteProcess(
            cmd=[
                "gz", "sim", "-r", "-v", "4",
                os.path.join(pkg_worlds, "worlds", "lab_track.sdf"),
            ],
            output="screen",
        ),
    ])
