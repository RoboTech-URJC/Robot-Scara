#!/usr/bin/env python3
# Copyright (c) 2026 ROBOTECH ASSOCIATION
# Authored by Justo Dario Valverde Torres
# Licensed under the Apache License, Version 2.0

"""Take a picture of the running Gazebo simulation (also headless, gui:=false).

Spawns a temporary camera that looks from EYE to TARGET, waits for one saved frame,
copies it to OUT and removes the camera. The world must load the Sensors system.

    python3 docs/tools/capture.py --world empty --eye 0.9 0.7 0.55 --target 0.1 0 0.2 \
        --out docs/images/sim_overview.png
"""

import argparse
import glob
import math
import os
import shutil
import subprocess
import tempfile
import time

CAMERA_SDF = """<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <sensor name="camera" type="camera">
        <update_rate>2</update_rate>
        <camera>
          <horizontal_fov>{fov}</horizontal_fov>
          <image><width>{width}</width><height>{height}</height></image>
          <clip><near>0.01</near><far>50</far></clip>
          <save enabled="true"><path>{path}</path></save>
        </camera>
      </sensor>
    </link>
  </model>
</sdf>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--world', default='empty', help='Gazebo world name')
    parser.add_argument('--eye', type=float, nargs=3, required=True, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--target', type=float, nargs=3, required=True, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--out', required=True, help='Output PNG file')
    parser.add_argument('--fov', type=float, default=0.9, help='Horizontal FOV (rad)')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--timeout', type=float, default=30.0)
    args = parser.parse_args()

    dx, dy, dz = (t - e for t, e in zip(args.target, args.eye))
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))  # positive pitch looks down

    name = 'capture_camera'
    frames = tempfile.mkdtemp(prefix='scara_capture_')
    sdf = CAMERA_SDF.format(name=name, fov=args.fov, width=args.width, height=args.height,
                            path=frames)
    x, y, z = args.eye
    subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create', '-world', args.world, '-name', name,
                    '-string', sdf, '-x', str(x), '-y', str(y), '-z', str(z),
                    '-R', '0', '-P', str(pitch), '-Y', str(yaw)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Gazebo only renders a camera while its image topic has a subscriber
    topic = f'/world/{args.world}/model/{name}/link/link/sensor/camera/image'
    subscriber = subprocess.Popen(['gz', 'topic', '-e', '-t', topic],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        # Skip the first frames: the scene may still be loading
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            images = sorted(glob.glob(os.path.join(frames, '*.png')), key=os.path.getmtime)
            if len(images) >= 4:
                os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                # The newest frame may still be being written: take the previous one
                shutil.copy(images[-2], args.out)
                print(f'Saved {args.out}')
                break
            time.sleep(0.5)
        else:
            raise SystemExit(f'No image after {args.timeout} s: does the world load the Sensors system?')
    finally:
        subscriber.terminate()
        subprocess.run(['gz', 'service', '-s', f'/world/{args.world}/remove',
                        '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean',
                        '--timeout', '3000', '--req', f'name: "{name}" type: MODEL'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(frames, ignore_errors=True)


if __name__ == '__main__':
    main()
