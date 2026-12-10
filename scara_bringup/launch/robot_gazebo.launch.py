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


"""Start Gazebo Harmonic with the SCARA (gz_ros2_control) and the ROS <-> Gazebo bridge."""

from os import environ, pathsep
from os.path import dirname, join

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


# Robot pose per world: x y z yaw of base_link's parent (the `world` link of the URDF).
# chess_house: on the table, keep in sync with scripts/generate_chess_house.py
# (TABLE_X + ROBOT_ON_TABLE_X, TABLE_Y, TABLE_HEIGHT).
WORLD_SPAWN = {
    'empty': ('0.0', '0.0', '0.0', '0.0'),
    'chess_house': ('2.35', '0.5', '0.75', '0.0'),
}


def spawn_robot(context):
    world = LaunchConfiguration('world').perform(context)
    x, y, z, yaw = WORLD_SPAWN.get(world, WORLD_SPAWN['empty'])
    return [Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=['-name', 'scara', '-topic', 'robot_description',
                   '-x', x, '-y', y, '-z', z, '-Y', yaw],
        parameters=[{'use_sim_time': True}],
    )]


def generate_launch_description():
    bringup_share = get_package_share_directory('scara_bringup')
    description_share = get_package_share_directory('scara_description')
    gz_sim_share = get_package_share_directory('ros_gz_sim')

    # Meshes are referenced as package://scara_description/..., which Gazebo resolves
    # through GZ_SIM_RESOURCE_PATH (<install>/share).
    resource_path = dirname(description_share)
    if 'GZ_SIM_RESOURCE_PATH' in environ:
        resource_path += pathsep + environ['GZ_SIM_RESOURCE_PATH']

    world = PathJoinSubstitution([bringup_share, 'worlds',
                                  [LaunchConfiguration('world'), '.sdf']])

    robot_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            join(description_share, 'launch', 'robot_state_publisher.launch.py')),
        launch_arguments={'hardware': 'gazebo', 'use_sim_time': 'true',
                          'jsp_gui': 'false', 'rviz': 'false'}.items(),
    )

    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(join(gz_sim_share, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': ['-r -s -v 2 ', world], 'on_exit_shutdown': 'true'}.items(),
    )
    gazebo_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(join(gz_sim_share, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': '-g -v 2'}.items(),
        condition=IfCondition(LaunchConfiguration('gui')),
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='bridge_ros_gz',
        parameters=[{
            'config_file': join(bringup_share, 'config', 'scara_bridge.yaml'),
            'use_sim_time': True,
        }],
        output='screen',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', join(description_share, 'rviz', 'scara.rviz')],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')),
        output='log',
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='chess_house',
                              description='World file name (without .sdf) in scara_bringup/worlds'),
        DeclareLaunchArgument('gui', default_value='true', description='Open the Gazebo GUI'),
        DeclareLaunchArgument('rviz', default_value='false'),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', resource_path),
        robot_state_publisher,
        gazebo_server,
        gazebo_client,
        # The robot is fixed to the world through the `world` link of the URDF
        OpaqueFunction(function=spawn_robot),
        bridge,
        rviz,
    ])
