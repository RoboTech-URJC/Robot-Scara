# Copyright (c) 2026 ROBOTECH ASSOCIATION
# Authored by Justo Dario Valverde Torres
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Publish the SCARA description (robot_state_publisher).

Standalone it shows the model in RViz with joint sliders. Other launch files include it
with jsp_gui:=false and rviz:=false, and pass hardware:=gazebo for the simulation.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('scara_description')

    hardware = LaunchConfiguration('hardware')
    use_sim_time = LaunchConfiguration('use_sim_time')

    robot_description = ParameterValue(
        Command([
            'xacro ', PathJoinSubstitution([pkg, 'robots', 'scara.urdf.xacro']),
            ' hardware:=', hardware,
        ]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument('hardware', default_value='mock',
                              description='ros2_control hardware plugin: mock | gazebo'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('jsp_gui', default_value='true',
                              description='Start joint_state_publisher_gui (model check only)'),
        DeclareLaunchArgument('rviz', default_value='true'),

        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': robot_description,
                'use_sim_time': use_sim_time,
            }],
        ),
        Node(
            condition=IfCondition(LaunchConfiguration('jsp_gui')),
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        Node(
            condition=IfCondition(LaunchConfiguration('rviz')),
            package='rviz2',
            executable='rviz2',
            arguments=['-d', PathJoinSubstitution([pkg, 'rviz', 'scara.rviz'])],
            parameters=[{'use_sim_time': use_sim_time}],
        ),
    ])
