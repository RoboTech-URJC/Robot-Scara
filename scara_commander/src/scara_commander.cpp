// Copyright (c) 2026 ROBOTECH ASSOCIATION
// Authored by Justo Dario Valverde Torres
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Translates simple topics into the controller actions of the SCARA:
//   /scara/arm_cmd     std_msgs/Float64MultiArray  [joint1..joint4 (, duration_s)]
//   /scara/gripper_cmd std_msgs/String             "open" | "close" | "<finger_1_joint position in m>"
// Joint limits are NOT checked here: the controllers (URDF limits) are the single source of truth.

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "control_msgs/action/follow_joint_trajectory.hpp"
#include "control_msgs/action/parallel_gripper_command.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "std_msgs/msg/string.hpp"

using FollowJointTrajectory = control_msgs::action::FollowJointTrajectory;
using ParallelGripperCommand = control_msgs::action::ParallelGripperCommand;

class ScaraCommander : public rclcpp::Node
{
public:
  ScaraCommander()
  : Node("scara_commander")
  {
    joint_names_ = declare_parameter<std::vector<std::string>>(
      "arm_joints", {"shoulder_joint", "slider_joint", "forearm_joint", "wrist_joint"});
    gripper_joint_ = declare_parameter<std::string>("gripper_joint", "finger_1_joint");
    default_duration_ = declare_parameter<double>("default_duration", 2.0);  // s
    gripper_open_ = declare_parameter<double>("gripper_open", -0.010);       // m, estimado
    gripper_close_ = declare_parameter<double>("gripper_close", 0.010);      // m, estimado

    arm_client_ = rclcpp_action::create_client<FollowJointTrajectory>(
      this, "/arm_controller/follow_joint_trajectory");
    gripper_client_ = rclcpp_action::create_client<ParallelGripperCommand>(
      this, "/gripper_controller/gripper_cmd");

    arm_sub_ = create_subscription<std_msgs::msg::Float64MultiArray>(
      "scara/arm_cmd", 10, [this](std_msgs::msg::Float64MultiArray::ConstSharedPtr msg) {
        on_arm(*msg);
      });
    gripper_sub_ = create_subscription<std_msgs::msg::String>(
      "scara/gripper_cmd", 10, [this](std_msgs::msg::String::ConstSharedPtr msg) {
        on_gripper(msg->data);
      });

    RCLCPP_INFO(get_logger(), "Listening on scara/arm_cmd and scara/gripper_cmd");
  }

private:
  void on_arm(const std_msgs::msg::Float64MultiArray & msg)
  {
    const size_t n = joint_names_.size();
    if (msg.data.size() != n && msg.data.size() != n + 1) {
      RCLCPP_ERROR(
        get_logger(), "arm_cmd needs %zu values (+ optional duration), got %zu",
        n, msg.data.size());
      return;
    }
    const double duration = msg.data.size() == n + 1 ? msg.data[n] : default_duration_;
    if (duration <= 0.0) {
      RCLCPP_ERROR(get_logger(), "Duration must be > 0 s, got %.3f", duration);
      return;
    }
    if (!arm_client_->action_server_is_ready()) {
      RCLCPP_ERROR(get_logger(), "arm_controller action server not available");
      return;
    }

    FollowJointTrajectory::Goal goal;
    goal.trajectory.joint_names = joint_names_;
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions.assign(msg.data.begin(), msg.data.begin() + n);
    point.time_from_start = rclcpp::Duration::from_seconds(duration);
    goal.trajectory.points.push_back(point);

    rclcpp_action::Client<FollowJointTrajectory>::SendGoalOptions options;
    options.goal_response_callback = [this](auto goal_handle) {
        log_response("Arm", goal_handle != nullptr);
      };
    options.result_callback = [this](const auto & result) {
        log_result("Arm", static_cast<int>(result.code));
      };
    arm_client_->async_send_goal(goal, options);
  }

  void on_gripper(const std::string & text)
  {
    double position = 0.0;
    if (text == "open") {
      position = gripper_open_;
    } else if (text == "close") {
      position = gripper_close_;
    } else {
      try {
        position = std::stod(text);
      } catch (const std::exception &) {
        RCLCPP_ERROR(get_logger(), "gripper_cmd: use open | close | <position in m>, got '%s'",
          text.c_str());
        return;
      }
    }
    if (!gripper_client_->action_server_is_ready()) {
      RCLCPP_ERROR(get_logger(), "gripper_controller action server not available");
      return;
    }

    ParallelGripperCommand::Goal goal;
    goal.command.name = {gripper_joint_};
    goal.command.position = {position};

    rclcpp_action::Client<ParallelGripperCommand>::SendGoalOptions options;
    options.goal_response_callback = [this](auto goal_handle) {
        log_response("Gripper", goal_handle != nullptr);
      };
    options.result_callback = [this](const auto & result) {
        log_result("Gripper", static_cast<int>(result.code));
      };
    gripper_client_->async_send_goal(goal, options);
  }

  void log_response(const char * who, bool accepted)
  {
    if (accepted) {
      RCLCPP_INFO(get_logger(), "%s goal accepted", who);
    } else {
      RCLCPP_ERROR(get_logger(), "%s goal rejected (out of limits? controller inactive?)", who);
    }
  }

  void log_result(const char * who, int code)
  {
    // rclcpp_action::ResultCode: 4 SUCCEEDED, 5 CANCELED, 6 ABORTED
    if (code == static_cast<int>(rclcpp_action::ResultCode::SUCCEEDED)) {
      RCLCPP_INFO(get_logger(), "%s goal succeeded", who);
    } else {
      RCLCPP_WARN(get_logger(), "%s goal finished with code %d", who, code);
    }
  }

  std::vector<std::string> joint_names_;
  std::string gripper_joint_;
  double default_duration_, gripper_open_, gripper_close_;

  rclcpp_action::Client<FollowJointTrajectory>::SharedPtr arm_client_;
  rclcpp_action::Client<ParallelGripperCommand>::SharedPtr gripper_client_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr arm_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr gripper_sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ScaraCommander>());
  rclcpp::shutdown();
  return 0;
}