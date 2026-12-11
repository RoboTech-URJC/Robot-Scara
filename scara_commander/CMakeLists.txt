cmake_minimum_required(VERSION 3.8)
project(scara_commander)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(control_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(scara_commander src/scara_commander.cpp)
ament_target_dependencies(scara_commander
  rclcpp rclcpp_action control_msgs trajectory_msgs sensor_msgs std_msgs)

add_executable(scara_cli src/scara_cli.cpp)
ament_target_dependencies(scara_cli rclcpp std_msgs)

install(TARGETS scara_commander scara_cli DESTINATION lib/${PROJECT_NAME})

ament_package()