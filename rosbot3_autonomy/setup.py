from setuptools import find_packages, setup

package_name = "rosbot3_autonomy"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         [f"resource/{package_name}"]),
        (f"share/{package_name}",
         ["package.xml"]),
        (f"share/{package_name}/config",
         ["config/mpc.yaml", "config/mpc_nodes.yaml"]),
        (f"share/{package_name}/launch",
         ["launch/mpc.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="S6 Autonomous Driving Team",
    maintainer_email="team@example.com",
    description="Differential-drive MPC lane-keeping for ROSbot3 PRO",
    license="MIT",
    entry_points={
        "console_scripts": [
            # Core MPC nodes (diff-drive adapted)
            "mpc_drive_node = rosbot3_autonomy.mpc_drive_node:main",
            "mpc_lidar_obstacle_node = rosbot3_autonomy.mpc_lidar_obstacle_node:main",
            "mpc_sensor_noise_node = rosbot3_autonomy.mpc_sensor_noise_node:main",
            "mpc_logger_node = rosbot3_autonomy.mpc_logger_node:main",
            "record_path_node = rosbot3_autonomy.record_path_node:main",
            # Perception wrappers (delegate to qcar2_autonomy with ROSbot3 params)
            "mpc_reference_planner_node = rosbot3_autonomy.mpc_reference_planner_node:main",
            "reliable_lane_detector_node = rosbot3_autonomy.reliable_lane_detector_node:main",
            "bev_lane_detector_node = rosbot3_autonomy.bev_lane_detector_node:main",
        ],
    },
)
