#!/usr/bin/env python3
"""Spawn ROSbot3 in Gazebo Harmonic and start the ros_gz_bridge.

Usage:
    ros2 launch rosbot3_bringup sim_bringup.launch.py [x:=0.0] [y:=-6.20] [z:=0.075] [yaw:=0.0]

Note: uses ros_gz_sim create (Gazebo Harmonic) — not gz model (Gazebo Classic).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_description = get_package_share_directory("rosbot3_description")
    pkg_bringup     = get_package_share_directory("rosbot3_bringup")

    urdf_path     = os.path.join(pkg_description, "urdf", "rosbot3.urdf")
    bridge_config = os.path.join(pkg_bringup, "config", "bridge.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("x",   default_value="0.0"),
        DeclareLaunchArgument("y",   default_value="-6.20"),
        DeclareLaunchArgument("z",   default_value="0.075"),   # wheel radius 0.0625 + clearance
        DeclareLaunchArgument("yaw", default_value="0.0"),

        # Publish robot description on /robot_description
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            parameters=[{
                "use_sim_time": True,
                "robot_description": open(urdf_path).read(),
            }],
            output="screen",
        ),

        # Spawn ROSbot3 into the running Gazebo Harmonic world.
        # ros_gz_sim create is the correct tool for Gazebo Harmonic —
        # the old `gz model --spawn-file` command is Gazebo Classic only.
        Node(
            package="ros_gz_sim",
            executable="create",
            name="spawn_rosbot3",
            arguments=[
                "-name",  "rosbot3",
                "-file",  urdf_path,
                "-x",     LaunchConfiguration("x"),
                "-y",     LaunchConfiguration("y"),
                "-z",     LaunchConfiguration("z"),
                "-R",     "0",
                "-P",     "0",
                "-Y",     LaunchConfiguration("yaw"),
            ],
            output="screen",
        ),

        # Start ros_gz_bridge after a short delay to let the model finish spawning
        TimerAction(
            period=3.0,
            actions=[
                Node(
                    package="ros_gz_bridge",
                    executable="parameter_bridge",
                    name="ros_gz_bridge",
                    parameters=[{
                        "use_sim_time": True,
                        "config_file":  bridge_config,
                        "expand_gz_topic_names": True,
                    }],
                    output="screen",
                ),
            ],
        ),
    ])
