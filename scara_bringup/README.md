# scara_bringup

Launch files, worlds and configuration to run the SCARA in Gazebo Harmonic with `ros2_control`.

## Launch files

| Launch | What it does |
|---|---|
| `simulation.launch.py` | Everything: Gazebo + robot + controllers (+ RViz). |
| `robot_gazebo.launch.py` | Gazebo server (+ GUI), `robot_state_publisher` with `hardware:=gazebo`, spawn, `/clock` bridge. |
| `robot_controllers.launch.py` | Spawns `joint_state_broadcaster`, `arm_controller` and `gripper_controller` (waits for the controller_manager). |

Arguments: `world` (`empty`, file name in `worlds/` without `.sdf`), `gui` (`true`), `rviz`.

```bash
ros2 launch scara_bringup simulation.launch.py            # with GUI
ros2 launch scara_bringup simulation.launch.py gui:=false # headless
```

## Moving the arm

```bash
ros2 action send_goal /arm_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory \
  "{trajectory: {joint_names: [shoulder_joint, slider_joint, forearm_joint, wrist_joint],
    points: [{positions: [0.8, 0.10, -1.0, 0.5], time_from_start: {sec: 3}}]}}"
```

## Gripper

One servo moves both fingers (`finger_2_joint` mimics `finger_1_joint`). Position of `finger_1_joint`
in m, positive closes: `-0.010` open, `0.010` closed. The goal also succeeds if the fingers stall on a
grasped object (`allow_stalling: true`).

```bash
ros2 action send_goal /gripper_controller/gripper_cmd control_msgs/action/ParallelGripperCommand \
  "{command: {name: [finger_1_joint], position: [0.009]}}"
```

Gazebo prints `the chosen physics engine does not support mimic constraints`: expected, the mimic
joint is driven by `gz_ros2_control` instead.

## Topics

- `/joint_states` (from `joint_state_broadcaster`), `/clock` (bridged from Gazebo).
- `/arm_controller/follow_joint_trajectory` (action), `/arm_controller/joint_trajectory`.
- `/gripper_controller/gripper_cmd` (action, `control_msgs/action/ParallelGripperCommand`).

## Worlds

`worlds/empty.sdf`: ground plane, light and the `Sensors` system (renders cameras, used by
`docs/tools/capture.py`).
