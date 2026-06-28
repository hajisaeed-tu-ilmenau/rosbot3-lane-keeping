cmake_minimum_required(VERSION 3.8)
project(rosbot3_autonomy)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Install the Python package (module files)
ament_python_install_package(${PROJECT_NAME})

# Install entry-point wrapper scripts into lib/<pkg>/ (where ros2 run looks)
install(PROGRAMS
  scripts/mpc_drive_node
  scripts/mpc_lidar_obstacle_node
  scripts/mpc_sensor_noise_node
  scripts/mpc_logger_node
  scripts/record_path_node
  scripts/mpc_reference_planner_node
  scripts/reliable_lane_detector_node
  scripts/bev_lane_detector_node
  scripts/camera_debug_node
  scripts/lane_detector_node
  scripts/lane_controller_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config/ DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY launch/  DESTINATION share/${PROJECT_NAME}/launch)

ament_package()
