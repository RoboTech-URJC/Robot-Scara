#!/usr/bin/env python3
# Copyright (c) 2026 ROBOTECH ASSOCIATION
# Authored by Justo Dario Valverde Torres
# Licensed under the Apache License, Version 2.0

"""Generate worlds/chess_house.sdf: house + table + chess board with pieces.

The house layout is taken from aws_robomaker_small_house_world (Apache-2.0, imported with
third_parties.repos); its models are referenced with model:// URIs, not copied. The table,
board and pieces are simple primitives defined here.

    python3 scara_bringup/scripts/generate_chess_house.py            # from src/Robot-Scara
    python3 scara_bringup/scripts/generate_chess_house.py --house <path>/small_house.world

Keep TABLE_* and ROBOT_ON_TABLE_X in sync with WORLD_SPAWN in launch/robot_gazebo.launch.py.
"""

import argparse
import math
import os
import re

# ---------------------------------------------------------------- layout (m, rad)
TABLE_X, TABLE_Y, TABLE_YAW = 2.6, 0.5, 0.0   # free spot in the living room
TABLE_SIZE = (1.0, 0.6)                       # top, x by y
TABLE_HEIGHT = 0.75                           # top surface over the floor
TABLE_TOP = 0.03                              # top thickness
ROBOT_ON_TABLE_X = -0.25                      # base_link from the table center (robot faces +x)

SQUARE = 0.022                                # chess square side (reach of the SCARA: ~0.36 m)
BORDER = 0.008
BOARD_THICKNESS = 0.012
BOARD_FROM_ROBOT = 0.24                       # board center from base_link, along +x

WHITE = '0.93 0.90 0.82 1'
BLACK = '0.12 0.10 0.10 1'
LIGHT_SQ = '0.93 0.85 0.68 1'
DARK_SQ = '0.55 0.35 0.20 1'
WOOD = '0.35 0.20 0.10 1'
TABLE_WOOD = '0.55 0.40 0.25 1'

# piece: (base radius, height, mass)   estimado: small wooden set scaled to 22 mm squares
PIECES = {
    'pawn':   (0.0065, 0.022, 0.006),
    'rook':   (0.0075, 0.026, 0.009),
    'knight': (0.0075, 0.028, 0.009),
    'bishop': (0.0075, 0.032, 0.009),
    'queen':  (0.0080, 0.037, 0.011),
    'king':   (0.0080, 0.042, 0.012),
}
BACK_RANK = ['rook', 'knight', 'bishop', 'queen', 'king', 'bishop', 'knight', 'rook']


def material(rgba):
    return f'<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse>' \
           f'<specular>0.1 0.1 0.1 1</specular></material>'


def visual(name, geometry, pose, rgba):
    return f'<visual name="{name}"><pose>{pose}</pose><geometry>{geometry}</geometry>' \
           f'{material(rgba)}</visual>'


def cyl(r, length):
    return f'<cylinder><radius>{r:.4f}</radius><length>{length:.4f}</length></cylinder>'


def box(x, y, z):
    return f'<box><size>{x:.4f} {y:.4f} {z:.4f}</size></box>'


def sphere(r):
    return f'<sphere><radius>{r:.4f}</radius></sphere>'


def ellipsoid(a, b, c):
    return f'<ellipsoid><radii>{a:.4f} {b:.4f} {c:.4f}</radii></ellipsoid>'


def piece_visuals(kind, rgba, facing):
    """Stylized piece made of primitives, base at z = 0. facing: +1 / -1 along x."""
    rb, h, _ = PIECES[kind]
    v = [('base', cyl(rb, 0.004), '0 0 0.002 0 0 0'),
         ('collar', cyl(rb * 0.8, 0.002), '0 0 0.005 0 0 0')]
    if kind == 'pawn':
        v += [('body', cyl(0.0035, 0.010), '0 0 0.011 0 0 0'),
              ('head', sphere(0.0045), '0 0 0.0175 0 0 0')]
    elif kind == 'rook':
        v += [('body', cyl(0.0055, 0.016), '0 0 0.014 0 0 0'),
              ('crown', cyl(0.0068, 0.005), '0 0 0.0235 0 0 0')]
    elif kind == 'knight':
        v += [('body', cyl(0.0045, 0.010), '0 0 0.011 0 0 0'),
              ('neck', box(0.007, 0.006, 0.012), f'{-0.001 * facing:.4f} 0 0.020 0 {0.3 * facing:.2f} 0'),
              ('head', box(0.012, 0.0055, 0.006), f'{0.003 * facing:.4f} 0 0.024 0 {0.35 * facing:.2f} 0'),
              ('ears', box(0.002, 0.004, 0.004), f'{-0.002 * facing:.4f} 0 0.0275 0 0 0')]
    elif kind == 'bishop':
        v += [('body', cyl(0.004, 0.016), '0 0 0.014 0 0 0'),
              ('mitre', ellipsoid(0.0045, 0.0045, 0.0065), '0 0 0.0245 0 0 0'),
              ('tip', sphere(0.0015), '0 0 0.0305 0 0 0')]
    elif kind == 'queen':
        v += [('body', cyl(0.0045, 0.022), '0 0 0.017 0 0 0'),
              ('crown', cyl(0.0065, 0.004), '0 0 0.030 0 0 0'),
              ('top', sphere(0.003), '0 0 0.034 0 0 0')]
    elif kind == 'king':
        v += [('body', cyl(0.005, 0.024), '0 0 0.018 0 0 0'),
              ('crown', cyl(0.0068, 0.004), '0 0 0.032 0 0 0'),
              ('cross_v', box(0.002, 0.002, 0.008), '0 0 0.038 0 0 0'),
              ('cross_h', box(0.002, 0.006, 0.002), '0 0 0.0385 0 0 0')]
    return ''.join(visual(n, g, p, rgba) for n, g, p in v)


def piece_model(name, kind, rgba, facing, x, y, z):
    rb, h, m = PIECES[kind]
    ixx = m * (3 * rb ** 2 + h ** 2) / 12
    izz = m * rb ** 2 / 2
    return f'''
    <model name="{name}">
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
      <link name="link">
        <inertial><pose>0 0 {h / 2:.4f} 0 0 0</pose><mass>{m}</mass>
          <inertia><ixx>{ixx:.3e}</ixx><iyy>{ixx:.3e}</iyy><izz>{izz:.3e}</izz>
            <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="collision"><pose>0 0 {h / 2:.4f} 0 0 0</pose>
          <geometry>{cyl(rb, h)}</geometry>
          <surface><friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction></surface>
        </collision>
        {piece_visuals(kind, rgba, facing)}
      </link>
    </model>'''


def table_model(x, y, yaw):
    lx, ly = TABLE_SIZE
    leg_h = TABLE_HEIGHT - TABLE_TOP
    top = f'<pose>0 0 {TABLE_HEIGHT - TABLE_TOP / 2:.4f} 0 0 0</pose><geometry>{box(lx, ly, TABLE_TOP)}</geometry>'
    legs = ''
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        p = f'{sx * (lx / 2 - 0.05):.3f} {sy * (ly / 2 - 0.05):.3f} {leg_h / 2:.3f} 0 0 0'
        legs += f'<collision name="leg_{i}_collision"><pose>{p}</pose><geometry>{box(0.05, 0.05, leg_h)}</geometry></collision>'
        legs += visual(f'leg_{i}', box(0.05, 0.05, leg_h), p, TABLE_WOOD)
    return f'''
    <model name="scara_table">
      <static>true</static>
      <pose>{x} {y} 0 0 0 {yaw}</pose>
      <link name="link">
        <collision name="top_collision">{top}</collision>
        <visual name="top">{top}{material(TABLE_WOOD)}</visual>
        {legs}
      </link>
    </model>'''


def board_model(cx, cy, z, yaw):
    side = 8 * SQUARE + 2 * BORDER
    base = f'<pose>0 0 {BOARD_THICKNESS / 2:.4f} 0 0 0</pose><geometry>{box(side, side, BOARD_THICKNESS)}</geometry>'
    squares = ''
    for rank in range(8):          # rank 1 (index 0) is the nearest to the robot (-x)
        for f in range(8):         # file a (index 0) on the robot's left (+y)
            x = (rank - 3.5) * SQUARE
            y = (3.5 - f) * SQUARE
            dark = (rank + f) % 2 == 0    # a1 is dark
            squares += visual(f'sq_{"abcdefgh"[f]}{rank + 1}', box(SQUARE, SQUARE, 0.001),
                              f'{x:.4f} {y:.4f} {BOARD_THICKNESS + 0.0005:.4f} 0 0 0',
                              DARK_SQ if dark else LIGHT_SQ)
    return f'''
    <model name="chess_board">
      <static>true</static>
      <pose>{cx:.4f} {cy:.4f} {z:.4f} 0 0 {yaw}</pose>
      <link name="link">
        <collision name="collision">{base}</collision>
        <visual name="base">{base}{material(WOOD)}</visual>
        {squares}
      </link>
    </model>'''


def chess_set(cx, cy, z, yaw):
    """Pieces in the initial position. White on ranks 1-2 (robot side)."""
    out = ''
    c, s = math.cos(yaw), math.sin(yaw)
    for color, rgba, back, front, facing in (('white', WHITE, 0, 1, 1), ('black', BLACK, 7, 6, -1)):
        for f in range(8):
            for rank, kind in ((back, BACK_RANK[f]), (front, 'pawn')):
                lx, ly = (rank - 3.5) * SQUARE, (3.5 - f) * SQUARE
                x, y = cx + c * lx - s * ly, cy + s * lx + c * ly
                out += piece_model(f'{color}_{kind}_{"abcdefgh"[f]}{rank + 1}', kind, rgba,
                                   facing, x, y, z)
    return out


def house_body(path):
    """World contents of the AWS small house without its plugins and physics."""
    text = open(path).read()
    body = text.split('<world', 1)[1].split('>', 1)[1].rsplit('</world>', 1)[0]
    body = re.sub(r'<plugin.*?</plugin>', '', body, flags=re.S)
    body = re.sub(r'<physics.*?</physics>', '', body, flags=re.S)
    body = body.replace(" frame=''", '')   # attribute not defined in SDF 1.11
    return body.strip('\n')


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--house', help='small_house.world of aws_robomaker_small_house_world')
    parser.add_argument('--out', default=os.path.join(here, '..', 'worlds', 'chess_house.sdf'))
    args = parser.parse_args()
    if args.house is None:
        from ament_index_python.packages import get_package_share_directory
        args.house = os.path.join(get_package_share_directory('aws_robomaker_small_house_world'),
                                  'worlds', 'small_house.world')

    c, s = math.cos(TABLE_YAW), math.sin(TABLE_YAW)
    d = ROBOT_ON_TABLE_X + BOARD_FROM_ROBOT
    bx, by = TABLE_X + c * d, TABLE_Y + s * d
    bz = TABLE_HEIGHT
    pz = TABLE_HEIGHT + BOARD_THICKNESS + 0.001

    world = f'''<?xml version="1.0"?>
<!--
  GENERATED by scara_bringup/scripts/generate_chess_house.py: edit the script, not this file.
  House layout from aws_robomaker_small_house_world (Apache-2.0, models referenced via model://).
  SCARA table at ({TABLE_X}, {TABLE_Y}) in the living room, chess board with {SQUARE * 1000:.0f} mm squares
  centered {BOARD_FROM_ROBOT} m in front of the robot base.
-->
<sdf version="1.11">
  <world name="chess_house">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <!-- ================= SCARA table and chess set ================= -->
{table_model(TABLE_X, TABLE_Y, TABLE_YAW)}
{board_model(bx, by, bz, TABLE_YAW)}
{chess_set(bx, by, pz, TABLE_YAW)}

    <!-- ================= House (aws_robomaker_small_house_world) ================= -->
{house_body(args.house)}
  </world>
</sdf>
'''
    with open(args.out, 'w') as f:
        f.write(world)
    print(f'Written {os.path.normpath(args.out)}')


if __name__ == '__main__':
    main()
