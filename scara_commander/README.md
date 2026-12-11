## Run

```bash
ros2 run scara_commander scara_commander   # translator, with the simulation already running
ros2 run scara_commander scara_cli         # interactive terminal (publishes on the topics below)
```

`scara_cli` accepts `arm <q1> <q2> <q3> <q4> [duration_s]`, `open`, `close`, `grip <m>`, `help`, `quit`.
An autonomous node can publish on the same topics instead of `scara_cli`.