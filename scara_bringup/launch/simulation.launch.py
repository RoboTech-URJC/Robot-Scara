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


"""Full simulation: Gazebo + SCARA + controllers."""

from os.path import join

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    launch_dir = join(get_package_share_directory('scara_bringup'), 'launch')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(join(launch_dir, 'robot_gazebo.launch.py')),
        launch_arguments={'world': LaunchConfiguration('world'),
                          'gui': LaunchConfiguration('gui'),
                          'rviz': LaunchConfiguration('rviz')}.items(),
    )
    # The spawners wait for the controller_manager, no timers needed
    controllers = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(join(launch_dir, 'robot_controllers.launch.py')),
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='chess_house',
                              description='chess_house | empty'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        gazebo,
        controllers,
    ])
