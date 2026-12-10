# Robot-Scara (ROS 2 Jazzy)

ROS 2 version of the RoboTech URJC SCARA arm, based on the
[HowToMechatronics SCARA](https://howtomechatronics.com/projects/scara-robot-how-to-build-your-own-arduino-based-robot/).
The Arduino + Python version that plays tic-tac-toe lives in the `main` branch.

## Demo video

[![Pick and place of a chess piece in simulation](docs/images/video_thumbnail.png)](docs/videos/scara_chess_pick_place.mp4)

The SCARA picks a black pawn from e5 and places it on b5, in Gazebo with `ros2_control`
([video](docs/videos/scara_chess_pick_place.mp4), 22 s). The grasp is real physics: the gripper
stalls on the pawn and carries it by friction. Because the current gripper is too wide to pick
pieces from the initial position (see [Known limitations](#known-limitations)), the pawn was
moved to e5 before the recording.

## Screenshots

![SCARA on a table in front of a chess board](docs/images/chess_house_overview.png)

| Chess board | Arm over the board |
|---|---|
| ![Chess board](docs/images/chess_board_closeup.png) | ![Arm over the board](docs/images/chess_house_arm.png) |

| Home pose (empty world) | Arm moved, gripper closed |
|---|---|
| ![Home pose](docs/images/sim_home.png) | ![Arm moved](docs/images/sim_moved.png) |
| **Gripper open** | **Gripper closed** |
| ![Gripper open](docs/images/gripper_open.png) | ![Gripper closed](docs/images/gripper_closed.png) |

*Gazebo Harmonic simulation, controlled through `ros2_control`. Default world: `chess_house`
(the SCARA on a table in a house, in front of a chess board with all its pieces).*

## Project status

| Part | Status |
|---|---|
| Robot model (URDF/xacro, Phobos export with DAE meshes) | Done. Joint limits are estimates until the limit switches are installed. |
| Gazebo simulation + `ros2_control` | Done: `arm_controller` (trajectories) and `gripper_controller` (servo gripper). |
| MoveIt 2 | Next step. |
| World: house, table, chess board and pieces | Done (`chess_house`). The current gripper is too wide for the 22 mm squares (see [Known limitations](#known-limitations)). |
| Real hardware | Planned: A4988 stepper hardware interface (separate repo) + gripper servo. |

## Packages

- [`scara_description`](scara_description/README.md): robot model, `ros2_control` system, controllers config.
- [`scara_bringup`](scara_bringup/README.md): Gazebo simulation launch files and worlds.

## Setup

Requirements: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-ros2-controllers \
  ros-jazzy-joint-state-publisher-gui ros-jazzy-xacro

mkdir -p ~/scara_ws/src && cd ~/scara_ws/src
git clone -b ros2-jazzy https://github.com/RoboTech-URJC/Robot-Scara.git
cd ~/scara_ws
vcs import src < src/Robot-Scara/third_parties.repos
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

## Quick start

Every command in a new terminal needs `source ~/scara_ws/install/setup.bash` first.

**1. Launch the simulation** (Gazebo + RViz + controllers):

```bash
ros2 launch scara_bringup simulation.launch.py                 # house + table + chess board
ros2 launch scara_bringup simulation.launch.py world:=empty    # robot alone on the floor
```

Add `gui:=false` to run Gazebo without its window, `rviz:=false` to skip RViz. The house takes
some seconds to load.

**2. Check that the controllers are active:**

```bash
ros2 control list_controllers
# joint_state_broadcaster, arm_controller and gripper_controller must be "active"
```

**3. Move the arm** (joint positions in rad / m, order: `shoulder_joint`, `slider_joint`,
`forearm_joint`, `wrist_joint`):

```bash
ros2 action send_goal /arm_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory \
  "{trajectory: {joint_names: [shoulder_joint, slider_joint, forearm_joint, wrist_joint],
    points: [{positions: [0.9, 0.12, -1.3, 0.8], time_from_start: {sec: 2}}]}}"
```

**4. Open / close the gripper** (`finger_1_joint` position in m: `-0.010` open, `0.010` closed):

```bash
ros2 action send_goal /gripper_controller/gripper_cmd control_msgs/action/ParallelGripperCommand \
  "{command: {name: [finger_1_joint], position: [0.009]}}"
```

**5. Read the joint states:**

```bash
ros2 topic echo /joint_states
```

**Only the model** (RViz with joint sliders, no Gazebo):

```bash
ros2 launch scara_description robot_state_publisher.launch.py
```

## Updating the screenshots

With the simulation running (it also works with `gui:=false`), `docs/tools/capture.py` places a
temporary camera in Gazebo and saves one picture:

```bash
# chess_house world
python3 src/Robot-Scara/docs/tools/capture.py --world chess_house --eye 3.75 1.55 1.55 \
  --target 2.5 0.45 0.78 --out src/Robot-Scara/docs/images/chess_house_overview.png
# empty world
python3 src/Robot-Scara/docs/tools/capture.py --world empty --eye 1.0 0.85 0.65 \
  --target 0.12 0.05 0.22 --out src/Robot-Scara/docs/images/sim_home.png
```

Avoid views of the house walls and TV: they show photos of real people.

## Known limitations

- **Joint limits are estimates** (Phobos exported placeholders). With the current `forearm_joint`
  limit the arm cannot fold enough to reach ranks 1-2 of the board (closer than ~0.22 m to the base).
- **The gripper is too wide for the board:** the gripper base is ~78 mm wide and the open fingers
  ~72 mm, while the squares are 22 mm (the board must fit in the ~0.36 m reach). Picking a piece in
  the initial position hits its neighbours. The gripper still to be designed should be slimmer.

## License

[Apache License 2.0](scara_description/LICENSE)
