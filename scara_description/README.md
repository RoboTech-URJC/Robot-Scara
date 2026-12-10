# scara_description

Robot model of the RoboTech SCARA: URDF/xacro, meshes, `ros2_control` system and controllers config.

## Files

| Path | Contents |
|---|---|
| `robots/scara.urdf.xacro` | **Entry point.** Fixes the robot to `world`, adds `ros2_control` and the Gazebo plugin. Arg `hardware:=mock\|gazebo`. |
| `urdf/scara.xacro` | Kinematics, meshes and inertias (exported from Blender with Phobos). Single source of truth of the model. |
| `urdf/scara.ros2_control.xacro` | `ros2_control` system. Same interfaces in sim and real: command `position`, state `position` + `velocity` (mimic finger: state only). |
| `urdf/scara_visualization.urdf` | Generated copy with relative mesh paths, only for viewers such as the VS Code URDF Visualizer. |
| `config/scara_controllers.yaml` | `joint_state_broadcaster`, `arm_controller` (`JointTrajectoryController`, 4 arm joints) and `gripper_controller` (`parallel_gripper_action_controller/GripperActionController`). |
| `meshes/dae/` | Collada meshes (with colors). |
| `rviz/scara.rviz` | RViz config. |

## Joints

| Joint | Type | Notes |
|---|---|---|
| `shoulder_joint` | revolute | base rotation (J1) |
| `slider_joint` | prismatic | Z axis, lead screw |
| `forearm_joint` | revolute | elbow (J2) |
| `wrist_joint` | revolute | wrist (J3) |
| `finger_1_joint` | prismatic | gripper, driven by one servo. Positive closes: `-0.010` m open (42 mm gap), `0.010` m closed (2 mm gap) |
| `finger_2_joint` | prismatic | `<mimic>` of `finger_1_joint` (same servo): state interfaces only |

All limits are **estimated** until the limit switches are installed (see the comments in `urdf/scara.xacro`).
Tool frame: `tcp_link`.

## Usage

```bash
# Model in RViz with joint sliders
ros2 launch scara_description robot_state_publisher.launch.py

# Validate the model
xacro $(ros2 pkg prefix scara_description)/share/scara_description/robots/scara.urdf.xacro > /tmp/scara.urdf && check_urdf /tmp/scara.urdf

# Regenerate the visualization copy (from src/Robot-Scara/scara_description/urdf)
xacro scara.xacro | sed "s#package://scara_description/meshes/#../meshes/#" > scara_visualization.urdf
```

Launch arguments of `robot_state_publisher.launch.py`: `hardware` (`mock`), `use_sim_time` (`false`),
`jsp_gui` (`true`), `rviz` (`true`).
