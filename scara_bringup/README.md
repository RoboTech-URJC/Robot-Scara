# scara_bringup

Launch files, worlds and configuration to run the SCARA in Gazebo Harmonic with `ros2_control`.

## Launch files

| Launch | What it does |
|---|---|
| `simulation.launch.py` | Everything: Gazebo + robot + controllers (+ RViz). |
| `robot_gazebo.launch.py` | Gazebo server (+ GUI), `robot_state_publisher` with `hardware:=gazebo`, spawn, `/clock` bridge. |
| `robot_controllers.launch.py` | Spawns `joint_state_broadcaster`, `arm_controller` and `gripper_controller` (waits for the controller_manager). |

Arguments: `world` (`chess_house` | `empty`, file name in `worlds/` without `.sdf`), `gui` (`true`),
`rviz`. The robot pose depends on the world (`WORLD_SPAWN` in `robot_gazebo.launch.py`): on the
table in `chess_house`, at the origin in `empty`.

```bash
ros2 launch scara_bringup simulation.launch.py                              # chess_house, with GUI
ros2 launch scara_bringup simulation.launch.py world:=empty gui:=false      # empty world, headless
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

| World | Contents |
|---|---|
| `chess_house` (default) | House from `aws_robomaker_small_house_world` (dependency in `third_parties.repos`), a 1.0 × 0.6 m table 0.75 m high in the living room at (2.6, 0.5), the SCARA on the table (base at (2.35, 0.5)) and a chess board with the 32 pieces in the initial position. |
| `empty` | Ground plane and light. |

Both load the `Sensors` system (renders cameras, used by `docs/tools/capture.py`).

### chess_house

`worlds/chess_house.sdf` is **generated**: edit `scripts/generate_chess_house.py` and run it again
(the house models are referenced with `model://`, not copied):

```bash
cd ~/scara_ws && source install/setup.bash
python3 src/Robot-Scara/scara_bringup/scripts/generate_chess_house.py
```

- Board: 22 mm squares, centered 0.24 m in front of the robot base, a1 dark and on the robot's
  left. White on ranks 1-2 (robot side), black on ranks 7-8.
- Pieces: simple shapes made of primitives (22-42 mm high), dynamic (can be pushed and picked),
  cylinder collisions with friction 0.8. Model names: `<color>_<piece>_<square>`, e.g.
  `black_pawn_d7`.
- If you move the table, update `WORLD_SPAWN` in `launch/robot_gazebo.launch.py` too.
