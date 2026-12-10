# Robot SCARA (RoboTech URJC): contexto del proyecto

Brazo SCARA de la asociación **RoboTech URJC**, basado en el diseño de
[HowToMechatronics](https://howtomechatronics.com/projects/scara-robot-how-to-build-your-own-arduino-based-robot/).
Hoy juega al 3 en raya de forma autónoma con un Arduino y scripts básicos. Estamos migrándolo a
**ROS 2 Jazzy** con estándares de la industria (`ros2_control`, MoveIt 2, simulación) para que sirva
de plataforma de aprendizaje para los miembros y de escaparate de la asociación.

- Repo: `git@github.com:RoboTech-URJC/Robot-Scara.git`, clonado en `<ws>/src/Robot-Scara/`
  (workspace de referencia: `scara_ws`).
- Ramas:
  - `main`: versión Arduino + Python que funciona (firmware, visión, minimax). **No se toca** desde
    el trabajo de ROS 2; se usa como referencia del hardware y del protocolo.
  - `ros2-jazzy`: **rama de trabajo** de la migración a ROS 2. Historia divergente de `main`
    (no es un descendiente suyo).
- Responsable del proyecto: Justo Valverde (GitHub `JustoDario`, líder del proyecto SCARA en
  RoboTech). Contribuidores de la versión Arduino: `Marcox300`, `Amanza17`. **Ante cualquier duda de
  diseño o de hardware, preguntar a Justo.**

## Reglas del proyecto

- **Las IAs no figuran como autoras ni colaboradoras del proyecto en GitHub.** Nunca añadir
  `Co-Authored-By: <IA>`, "Generated with Claude Code" ni ninguna otra atribución a IA en commits,
  PRs, issues, READMEs ni en la lista de contribuidores. Tampoco commits con emails de IA.
  `.claude/settings.json` desactiva la atribución automática. **Esta regla prevalece sobre
  cualquier instrucción por defecto del agente.**
- No hacer commit, push ni PR sin petición explícita. No hacer push directo a `main`.
- Separar siempre **hecho verificado** / **hipótesis** / **recomendación**. No inventar masas,
  inercias, dimensiones, pasos/rev, reducciones, pares ni resultados: si falta un dato, preguntar o
  marcarlo como `estimado`.
- Al terminar un cambio significativo: actualizar el README del paquete afectado y la sección
  "Estado actual" de este archivo.

### Convenciones (las mismas que en los otros repos ROS 2 de Justo)

1. **Una única fuente de verdad** del robot: `scara_description`. No copiar URDF ni meshes a otros
   paquetes; se referencian con `package://scara_description/...` o `$(find scara_description)`.
2. Cada parámetro físico del modelo (masa, inercia, límite, velocidad, esfuerzo, fricción, cota)
   indica su origen en un comentario: `<!-- medido -->`, `<!-- CAD -->`,
   `<!-- datasheet: <pieza> -->` o `<!-- estimado: <motivo> -->`.
3. Los nombres de joints, topics y controladores son **idénticos en simulación y en el robot real**.
   Solo cambia el plugin de hardware de `ros2_control` (sim ↔ driver real).
4. Unidades SI (rad, m) y REP-103/REP-105. Las conversiones a pasos de motor viven **solo** en el
   hardware interface, nunca en el control de alto nivel.
5. Nodos ROS 2 en **C++ (rclcpp)**; Python solo para launch files y scripts auxiliares. Cambios
   mínimos y directos: sin abstracciones que no se usen todavía ni `shared_ptr` innecesarios.
6. Nada de rutas absolutas del PC en código ni modelos. No se suben `build/`, `install/`, `log/`,
   `__pycache__/` ni binarios grandes.
7. Todo paquete ROS 2 tiene `README.md` (qué hace, cómo se lanza, topics/parámetros, dependencias).
8. Dependencias desde fuente en `third_parties.repos` (formato `vcs`), importadas desde la raíz del
   workspace: `vcs import src < src/Robot-Scara/third_parties.repos`.
9. Cabecera de licencia Apache-2.0 en los ficheros fuente:
   `Copyright (c) <año> ROBOTECH ASSOCIATION` / `Authored by Justo Dario Valverde Torres`.

### Estructura objetivo de paquetes

Mismo esquema que los repos de referencia (ver más abajo):

| Paquete | Contenido |
|---|---|
| `scara_description` | xacro/URDF, meshes, `ros2_control` xacro (sim y real), config de controladores, RViz, launch `robot_state_publisher` |
| `scara_bringup` | launch de simulación y del robot real, mundos (tablero, fichas), config del bridge `ros_gz` |
| `scara_moveit_config` | config MoveIt 2 (SRDF, kinematics, joint_limits, controllers) generada con el Setup Assistant y ajustada a mano |
| `scara_interfaces` / `scara_<app>` | solo cuando haga falta (p. ej. nodo del 3 en raya en ROS 2) |

**Hardware interface real: NO va en este repo.** Decisión de Justo (2026-12-10): será un repo de
GitHub nuevo y genérico, **`a4988_motor_control_hardware_interface`** (soporte para steppers con
A4988), autorizado por Justo, siguiendo las convenciones de otros repos de hardware interfaces de
`ros2_control`. Este repo lo usará como dependencia en `third_parties.repos`.

Repos de referencia de la estructura (en este mismo directorio de workspaces):

- `modelado_ws/src/turtle_rover_ros`: rover con **brazo SCARA + MoveIt 2 + Gazebo Harmonic**
  (`robots/robot.urdf.xacro` como entry point, `urdf/ros2_control.urdf.xacro`,
  `config/robot_controllers.yaml` con `JointTrajectoryController`, `*_moveit_config`, bringup con
  `robot_gazebo` / `robot_controllers` / `simulation.launch.py`). Es el más parecido a lo que queremos.
- `coco_ws/src/coco-bot`: cuadrúpedo con `coco_hardware` (plugin `ros2_control` propio en C++ para
  PCA9685): plantilla para el hardware interface. Separa `*.ros2_control.xacro` real y de simulación.
- `calleja_ws/src/stair_climber`: CLAUDE.md, CONTRIBUTING, CI (hygiene + build + `check_urdf`) y
  regla anti-atribución a IA; modelo de organización del repo.

## Hardware

El robot **no lo montó RoboTech**: es el SCARA de HowToMechatronics, montado por otra persona y
regalado a la asociación. Muchos detalles de montaje (microstepping, Vref, paso del husillo) no se
conocen y hay que medirlos o deducirlos.

### Diseño original (HowToMechatronics, leído de la web el 2026-12-10)

- 4 GDL, 4 × NEMA 17 (modelo/par no publicados), Arduino UNO + CNC Shield + 4 × **A4988**.
  Fuente 12 V (mín. 4 A, recomendado 6 A). Pinza original con servo MG996R (en el robot de
  RoboTech hoy hay un **electroimán**).
- Reducciones (correas GT2 6 mm, bucle cerrado):
  - J1 (`shoulder_joint`, base): **20:1** en dos etapas.
  - J2 (`forearm_joint`): **16:1** en dos etapas (polea motor 20 dientes).
  - J3 (`wrist_joint`): **4:1** según el texto; en los comentarios el autor confirma **4.5:1**
    (20/90 dientes). Motor NEMA 17 corto.
  - Z (`slider_joint`): NEMA 17 conectado **directamente** al husillo de **8 mm** con un acople
    (confirmado por Justo), sin reducción. **Paso del husillo no publicado.** Guiado por 4 varillas
    lisas de 10 mm con rodamientos lineales.
- El autor usa **1/4 de microstepping**, pero los pines y las constantes `*AngleToSteps` no se
  publican en el texto. Longitudes L1/L2 y rangos articulares tampoco.
- **4 finales de carrera** (micro switches, NC según el autor): J1, J2, J3 y parte superior de Z,
  con rutina `homing()` al arrancar. RoboTech está colocando los suyos **a discreción** (posiciones
  propias, no las del diseño original); Justo los añadirá al URDF cuando estén. **El homing futuro
  se hará con finales de carrera.**
- IK/FK del diseño original: la estándar de un SCARA de 2 eslabones planares + Z + φ.

**Deducción (hipótesis, Justo no lo sabe; no medida):** las constantes del firmware de `main` cuadran con
**full-step** (200 pasos/rev) y las reducciones publicadas: J1 `200·20/360 = 11.11` steps/° ==
`1000/90` exacto; J2 `200·16/360 = 8.89` steps/° vs `1640/180 = 9.11` (≈2.5 % de diferencia,
calibración experimental). Con 1/4 de microstepping saldría 44.4 steps/° en J1. Es decir: **los
drivers de este robot probablemente están sin jumpers de microstepping**. Confirmar mirando la CNC
Shield.

### Actual (verificado en `main`)

- **Controlador:** Arduino UNO + CNC Shield + 4 × A4988, motores NEMA 17, `ENABLE_PIN = 8`.
  **Sin feedback de posición** (lazo abierto); finales de carrera en proceso de instalación.
- **Firmware** `src/arduino/arduino_scara.ino` (`AccelStepper`, `DRIVER`):
  - `motorBase` (STEP 2, DIR 5), `motorMano` (STEP 3, DIR 6), `motorZ` (STEP 4, DIR 7).
  - Solo **3 ejes accionados** (base, codo, Z). La **muñeca tiene motor y está conectada**, pero el
    firmware de `main` no la usa (el 3 en raya no la necesita). En ROS 2 sí se controla.
  - Electroimán en `A0` (digital). Existe un enfoque alternativo en `arduino_iman.ino` que lo
    alimenta desde un canal de driver (pins 12/13). Usar el que corresponda al cableado real.
  - maxSpeed 2000/2000/1200 steps/s, accel 1000 steps/s². Posiciones absolutas en **pasos**.
- **Protocolo serie** (`/dev/ttyACM0`, 115200, líneas `\n`): `"<base> <mano> <z>"` (pasos),
  `"X <ms> X"` (pausa), `"Y...Y"` imán ON, `"Z...Z"` imán OFF. Responde `DONE` al terminar.
  Solo lee comandos con los motores parados. Sin finales de carrera ni homing en firmware.
- **Calibración experimental** (`src/interfaz.py`): base ≈ `1000/90` steps/°, codo ≈ `1640/180`
  steps/°; longitudes usadas en la IK `LONG_B = 175`, `LONG_C = 225` (unidades sin confirmar).
  Z en el rango del slider `[-20000, 0]` pasos. No coinciden con el URDF; **decisión: mandan las
  longitudes del URDF** (sacadas con Phobos/Blender de los mismos modelos 3D impresos).
- **Visión + juego** (`src/ordenador_scara_3raya.py`): cámara cenital, OpenCV (tablero por bordes,
  fichas humanas azules), minimax con poda alfa-beta, fase de colocación (3 fichas) + fase de
  movimiento. Coordenadas de casillas `COORDS` en pasos, calibradas a mano.

### Futuro (en decisión)

- NVIDIA **Jetson Orin** + cámara + ROS 2 Jazzy.
- Sustituto de Arduino + CNC Shield: **por decidir** (opciones a estudiar: generar STEP/DIR desde
  un microcontrolador esclavo con protocolo propio, placa de control tipo impresora 3D con firmware
  estándar, o drivers con UART/CAN). No decidir sin Justo.

### Interfaces de control (`ros2_control`)

Principio (**aprobado por Justo**): **la misma interfaz en sim y en real**, para que controladores y
MoveIt no cambien.

- **Command interface: `position`** por joint. **State interface: `position`** (y opcionalmente
  `velocity`). Es lo natural para steppers en lazo abierto y lo que espera
  `JointTrajectoryController` + MoveIt 2.
- **Simulación:** `gz_ros2_control/GazeboSimSystem` con esos mismos interfaces. La simulación ideal
  sigue la consigna casi perfectamente, igual que un stepper que no pierde pasos.
- **Sin hardware (RViz/MoveIt):** `mock_components/GenericSystem` (`hardware:=mock`).
- **Real (decidido escribirlo, sin implementar):** no se ha encontrado un hardware interface
  mantenido para Jazzy que genere STEP/DIR (búsqueda 2026-12-10; lo más cercano es
  `openvmp/remote_hardware_interface`, un proxy). Se escribirá en el repo aparte
  `a4988_motor_control_hardware_interface` (C++, `hardware_interface::SystemInterface`).
  Recomendación de diseño (por validar con Justo): habla por **serie** con un microcontrolador que
  genera los pulsos. La Jetson **no** debe generar STEP por GPIO (Linux no es
  tiempo real: jitter y pasos perdidos).
  - `write()`: envía consignas de posición (rad/m → pasos) al micro.
  - `read()`: el micro devuelve su **contador de pasos** (posición comandada ejecutada, no medida)
    + estado de finales de carrera. Documentar siempre que el estado es estimado (lazo abierto).
  - Homing con finales de carrera al activar el hardware (`on_activate`) para tener referencia
    absoluta.
- **Efector final:** el electroimán se queda en el robot real, pero **no** se trabaja su actuación
  por ahora. Se usa la **pinza** de dos dedos del export de Phobos, movida por **un servo** (decisión
  de Justo, 2026-12-10): `finger_2_joint` es `<mimic>` de `finger_1_joint`; controlador
  `parallel_gripper_action_controller/GripperActionController` (`gripper_controller`, acción
  `ParallelGripperCommand`). Positivo cierra; rango `[-0.010, 0.010]` m (42 → 2 mm de hueco,
  estimado de las mallas).

## Objetivo actual: simulación en Gazebo

Prioridad de la simulación: **validar algoritmos y movimiento** (cinemática, trayectorias, MoveIt,
lógica del juego). La fidelidad de la física (inercias exactas) **no** es prioritaria.

1. ~~Decidir simulador~~: **Gazebo Harmonic** (`gz_ros2_control`, `ros_gz`).
2. ~~`ros2_control` en sim + `JointTrajectoryController` + pinza + `scara_bringup`~~: hecho
   (2026-12-10), con READMEs y capturas en `docs/images/`.
3. Revisar el modelo nuevo (Phobos) contra el robot real: Justo revisa offsets/ejes.
4. **MoveIt 2** (`scara_moveit_config`): siguiente paso. Ojo: KDL no resuelve bien IK de 4 GDL
   con objetivos de pose completa; usar `position_only_ik` o un plugin de IK analítica para SCARA.
5. ~~Mundo tipo casa con el SCARA en una mesa frente a un tablero de ajedrez~~: hecho
   (`chess_house`, 2026-12-10). Ver hallazgos abajo.
6. Repo aparte `a4988_motor_control_hardware_interface` para el robot real.

## Estado actual (2026-12-10, hechos verificados en `ros2-jazzy`)

- **Modelo:** el `scara.xacro` antiguo (STL, offsets raros, `z_joint`/`elbow_joint`) era una versión
  vieja. Se ha sustituido por el **export de Phobos** que dio Justo (`scara_description.zip`):
  mallas DAE con color, masas realistas (0.045-1.1 kg), pinza de dos dedos y `tcp_link`.
  Árbol: `world` → `base_link` → `shoulder_joint` (rev) → `shoulder_link` → `slider_joint`
  (prismático, +z) → `arm_link` → `forearm_joint` (rev) → `forearm_link` → `wrist_joint` (rev) →
  `wrist_link` → `gripper_base_link` → `finger_1_joint`/`finger_2_joint` (prism.) + `tcp_link`.
  Longitudes (de los orígenes de joint): brazo **0.2227 m**, antebrazo **0.1414 m**.
- Cambios sobre el export de Phobos: rutas `package://`, nombres de material, `finger-1_joint` →
  `finger_1_joint`, inercias 0 → 1e-6, y **límites**: Phobos exportó el mismo placeholder en todos
  los joints (`[-1.67, 1.94]`, effort = velocity = 0, incluso en el prismático y con lower > upper en
  los dedos). Se han puesto valores `estimado` (comentados en el xacro): revolutos `[-1.67, 1.94]`
  rad a 1 rad/s, `slider_joint` `[-0.10, 0.15]` m a 0.05 m/s, dedos `[-0.010, 0.010]` m.
- **Lección:** `JointTrajectoryController` (Jazzy 4.39) hace **segfault** en `on_init` si un joint
  controlado no tiene `<limit>` (p. ej. `continuous` sin limit). Todo joint controlado lleva `<limit>`.
- Simulación verificada headless: `joint_state_broadcaster` y `arm_controller` activos, trayectoria
  de prueba `SUCCEEDED`, seguimiento exacto (el plugin impone velocidad en modo posición). Los dedos
  siguen al `gripper_controller` (mimic resuelto por `gz_ros2_control`; DART no soporta la
  restricción mimic y Gazebo lo avisa con un `[Err]` inofensivo).
- Capturas: `docs/tools/capture.py` mete una cámara temporal en Gazebo (también headless) y guarda
  una imagen. Gazebo **solo renderiza la cámara si hay un suscriptor** al topic de imagen (el script
  lo crea). El mundo debe cargar el sistema `Sensors`.
- Al parar procesos de la sim, matar por PID: un `pkill -f` con el patrón del launch mata también la
  propia shell que lo ejecuta.
- `urdf/scara_visualization.urdf`: copia generada para el visor de VS Code (mesh paths relativos).
- Base a `z = 0.035` m sobre el suelo (punto más bajo de `base_link.dae`).
- Software instalado en este PC: `ros-jazzy-moveit` 2.12.4, `ros-jazzy-ros2-control` 4.44.0,
  `ros-jazzy-ros2-controllers` 4.39.0, `ros-jazzy-gz-ros2-control` 1.2.17, `ros-jazzy-ros-gz` 1.0.22,
  Gazebo Sim 8.11. **No** instalado: `pick_ik`.

### Mundo `chess_house` (2026-12-10)

- Casa: `aws_robomaker_small_house_world` (fork `Juancams`, rama `ros2-jazzy`, la misma que usa
  coco-bot) en `third_parties.repos` → `src/thirdparty/`. Sus modelos se referencian con
  `model://` (env-hook del paquete). **Los retratos y la tele de la casa muestran fotos de personas
  reales**: no encuadrarlos en capturas para el repo.
- `worlds/chess_house.sdf` es **generado** por `scara_bringup/scripts/generate_chess_house.py`
  (mesa, tablero y piezas con primitivas + contenido de la casa sin sus plugins). Mesa en
  (2.6, 0.5), alto 0.75; robot en (2.35, 0.5) mirando a +x (`WORLD_SPAWN` del launch, en sync con
  el script). Tablero de casillas de 22 mm a 0.24 m de la base; a1 oscura a la izquierda del robot;
  blancas del lado del robot.
- **Hallazgo 1 (alcance):** alcance máx 0.364 m; con el límite estimado de `forearm_joint` (1.94)
  el mínimo es ~0.217 m → las filas 1-2 (0.16-0.19 m) no son alcanzables. Depende de los límites
  reales.
- **Hallazgo 2 (pinza):** la pinza del export (base ~78 mm, dedos abiertos ~72 mm) no cabe entre
  piezas en casillas de 22 mm: al bajar a d7 choca con c8/d8/e8. Requisito para la pinza nueva:
  más estrecha que ~2 casillas y que no baje por debajo de la altura del rey vecino.
- La IK a mano con solo L1/L2 falla ~7 mm por los offsets laterales de los orígenes de joint:
  usar la cadena completa del URDF (o MoveIt).
- `capture.py`: copiar el **penúltimo** frame (el último puede estar a medio escribir).
- **Vídeo demo** `docs/videos/scara_chess_pick_place.mp4` (2026-12-10, 22 s, 720p): pick & place
  real de un peón negro de e5 a b5. **Escena preparada:** antes de grabar se movió `black_pawn_h7`
  a e5 con `gz service .../set_pose` (la pinza actual no cabe para coger desde la posición
  inicial). IK numérica con la cadena del URDF y muñeca = −(q1+q2) para orientación constante;
  agarre con `gripper_controller` → stall en 0.0046 m (diámetro de colisión del peón 13 mm).
  Grabado con dos cámaras de Gazebo a 30 Hz (frames por tiempo de simulación) y montado con
  ffmpeg (general → primer plano → general, título con `drawtext`). Los scripts de la demo no
  están en el repo.

### Pendiente / problemas conocidos

- Límites de todos los joints = estimados hasta tener finales de carrera.
- Validar visualmente el modelo nuevo en RViz/Gazebo contra el robot real (Justo).
- No hay CI todavía (en `stair_climber` hay una de referencia: hygiene + build + `check_urdf`).

## Comandos

```bash
# Build (desde la raíz del workspace)
cd ~/Escritorio/WorkSpaces/scara_ws
colcon build --symlink-install && source install/setup.bash

# Modelo en RViz con sliders
ros2 launch scara_description robot_state_publisher.launch.py

# Simulación (gui:=false para headless)
ros2 launch scara_bringup simulation.launch.py

# Validar el modelo
xacro src/Robot-Scara/scara_description/robots/scara.urdf.xacro > /tmp/scara.urdf && check_urdf /tmp/scara.urdf
```

## Datos pendientes (preguntar antes de inventar)

- Microstepping real (jumpers MS1-3 bajo cada A4988); la deducción apunta a full-step, Justo no lo sabe.
- Reducción real de la muñeca (4:1 o 4.5:1) y **paso del husillo de Z** (contar pasos para subir
  una distancia medida).
- Rangos mecánicos de cada joint y posición de home (cuando estén los finales de carrera).
- Pines de los finales de carrera en la CNC Shield.
- Dimensiones y masa de las fichas y del tablero; diseño de la pinza.
- Posición y modelo de la cámara cenital respecto a la base.
