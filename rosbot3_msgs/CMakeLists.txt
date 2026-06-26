cmake_minimum_required(VERSION 3.8)
project(rosbot3_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/BehaviorState.msg"
  "msg/LaneModel.msg"
  "msg/ObstacleState.msg"
  DEPENDENCIES std_msgs
)

ament_package()
