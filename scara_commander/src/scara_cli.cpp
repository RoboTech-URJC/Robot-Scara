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

// Interactive terminal for the SCARA. Reads commands from stdin and publishes them on
// scara/arm_cmd and scara/gripper_cmd, which scara_commander translates to controller actions.

#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "std_msgs/msg/string.hpp"

static const char * HELP =
  "SCARA CLI. Commands:\n"
  "  arm <shoulder> <slider> <forearm> <wrist> [duration_s]   rad / m / s\n"
  "  open | close                                             gripper\n"
  "  grip <position_m>                                        gripper (finger_1_joint, m)\n"
  "  help | quit\n"
  "Goal results are logged by scara_commander, in its own terminal.\n";

class ScaraCli : public rclcpp::Node
{
public:
  ScaraCli()
  : Node("scara_cli")
  {
    arm_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("scara/arm_cmd", 10);
    gripper_pub_ = create_publisher<std_msgs::msg::String>("scara/gripper_cmd", 10);
  }

  void run()
  {
    std::cout << HELP;
    std::string line;
    while (rclcpp::ok()) {
      std::cout << "scara> " << std::flush;
      if (!std::getline(std::cin, line)) {
        break;  // Ctrl+D
      }
      if (!handle(line)) {
        break;
      }
    }
  }

private:
  // Returns false to quit
  bool handle(const std::string & line)
  {
    std::istringstream in(line);
    std::string cmd;
    if (!(in >> cmd)) {
      return true;
    }

    if (cmd == "quit" || cmd == "exit") {
      return false;
    }
    if (cmd == "help") {
      std::cout << HELP;
    } else if (cmd == "arm") {
      std::vector<double> values;
      std::string token;
      while (in >> token) {
        try {
          size_t used = 0;
          values.push_back(std::stod(token, &used));
          if (used != token.size()) {
            throw std::invalid_argument(token);
          }
        } catch (const std::exception &) {
          std::cout << "Not a number: '" << token << "'\n";
          return true;
        }
      }
      if (values.size() != 4 && values.size() != 5) {
        std::cout << "arm needs 4 values (+ optional duration), got " << values.size() << "\n";
        return true;
      }
      std_msgs::msg::Float64MultiArray msg;
      msg.data = values;
      publish_checked(arm_pub_, msg);
    } else if (cmd == "open" || cmd == "close") {
      std_msgs::msg::String msg;
      msg.data = cmd;
      publish_checked(gripper_pub_, msg);
    } else if (cmd == "grip") {
      std::string value;
      if (!(in >> value)) {
        std::cout << "grip needs a position in m\n";
        return true;
      }
      try {
        size_t used = 0;
        std::stod(value, &used);
        if (used != value.size()) {
          throw std::invalid_argument(value);
        }
      } catch (const std::exception &) {
        std::cout << "Not a number: '" << value << "'\n";
        return true;
      }
      std_msgs::msg::String msg;
      msg.data = value;
      publish_checked(gripper_pub_, msg);
    } else {
      std::cout << "Unknown command '" << cmd << "' (type help)\n";
    }
    return true;
  }

  template<typename Pub, typename Msg>
  void publish_checked(const Pub & pub, const Msg & msg)
  {
    if (pub->get_subscription_count() == 0) {
      std::cout << "Warning: nobody is listening. Is scara_commander running?\n";
    }
    pub->publish(msg);
  }

  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr arm_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr gripper_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  std::make_shared<ScaraCli>()->run();
  rclcpp::shutdown();
  return 0;
}