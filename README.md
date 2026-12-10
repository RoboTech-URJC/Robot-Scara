# 🤖 Robotech SCARA Robot

<p align="center">
  <a href="#-english">
    <img src="https://img.shields.io/badge/🇬🇧-ENGLISH-blue?style=for-the-badge" alt="English">
  </a>
  &nbsp;
  <a href="#-español">
    <img src="https://img.shields.io/badge/🇪🇸-ESPAÑOL-red?style=for-the-badge" alt="Español">
  </a>
</p>

---

# 🇬🇧 English

[🇪🇸 Ir a la versión en español](#-español)

![Robotech Project](https://github.com/user-attachments/assets/0dacad12-90a4-4bbb-9c01-a09928a7dbbe)

![Version](https://img.shields.io/badge/Version%3A1.0.1-purple?logo=github&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-black?logo=arduino&logoColor=blue)
![Python](https://img.shields.io/badge/Python-3-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-green?logo=opencv&logoColor=white)

**SCARA robotic arm** (*Selective Compliance Assembly Robot Arm*) developed by RoboTech URJC, based on the [HowToMechatronics project](https://howtomechatronics.com/projects/scara-robot-how-to-build-your-own-arduino-based-robot/).

It features an **electromagnet** as its end effector and an **overhead camera**, allowing it to **play Tic-Tac-Toe against a human**: the camera detects the human's blue pieces, a minimax algorithm decides the robot's next move, and the SCARA arm places or moves its own piece using the magnet.

## 👥 Contributors

| Name | GitHub | Role |
|---|---|---|
| Justo Dario | [@JustoDario](https://github.com/JustoDario) | Project Leader |
| Marcos Moreno | [@Marcox300](https://github.com/Marcox300) | Project Leader |
| Adrián Manzanares | [@Amanza17](https://github.com/Amanza17) | Head of the Association |
| María | [@mbenito9](https://github.com/mbenito9) | Contributor |
| Luis | [@luisitoon28](https://github.com/luisitoon28) | Contributor |
| Mario | [@MarioC05](https://github.com/MarioC05) | Contributor |
| — | [@alrolo1](https://github.com/alrolo1) | Contributor |
| — | [@Edu-Afl](https://github.com/Edu-Afl) | Contributor |
| — | [@granizocieza-cmyk](https://github.com/granizocieza-cmyk) | Contributor |
| — | [@Iv00n8](https://github.com/Iv00n8) | Contributor |
| — | [@jdelesc](https://github.com/jdelesc) | Contributor |
| — | [@sokhna1](https://github.com/sokhna1) | Contributor |

## 🎥 Demo Video

[![Demo video](https://img.youtube.com/vi/Tudj6pG5uQk/0.jpg)](https://youtu.be/Tudj6pG5uQk)

## 📚 Documentation Index

| Document | Contents |
|-----------|-----------|
| [`doc/README.md`](doc/README.md) | Assembly: bill of materials, 3D-printed parts, wiring, pin assignments, and mechanical calibration |
| [`src/README.md`](src/README.md) | Software: Arduino firmware, serial protocol, Python programs, and instructions on how to run them |
| [`otros/README.md`](otros/README.md) | Tests, prototypes, and legacy code |

## 🗂️ Repository Structure

```text
Robot-Scara/
├── README.md                      ← this file
├── LICENSE                        ← Apache 2.0
├── doc/
│   └── README.md                  ← assembly and hardware guide
├── models/                        ← 3D models (STL)
│   ├── base_camara.stl
│   ├── soporte_camara.stl
│   └── rampa_palo.stl
├── src/                           ← production code
│   ├── README.md
│   ├── ordenador_scara_3raya.py   ← main program (Tic-Tac-Toe + vision + robot)
│   ├── interfaz.py                ← manual control via mouse clicks (Tkinter, inverse kinematics)
│   ├── printer_scara.py           ← sends a position file to the robot
│   ├── posiciones.txt             ← example sequence for printer_scara.py
│   ├── puntos.txt                 ← coordinates of the 9 board cells (legacy calibration)
│   └── arduino/
│       ├── arduino_scara.ino      ← main firmware
│       └── arduino_iman.ino       ← standalone electromagnet test
└── otros/                         ← tests and prototypes
    ├── README.md
    ├── testeo_pasos_scara.py      ← manual keyboard control (position calibration)
    ├── testeo_camara_hsv_rojo.py  ← HSV color calibration using mouse clicks
    ├── prueba_scara_3_pasos.py    ← manually sends "X Y Z"
    ├── jugar.py / jugar3.py       ← older versions (Tic-Tac-Toe / Connect Four)
    └── pruebas/                   ← prototypes (basic Arduino, Processing GUI, camera, console Tic-Tac-Toe)
```

## ⚡ Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/RoboTech-URJC/Robot-Scara.git
cd Robot-Scara

# 2. Install Python dependencies
pip install pyserial opencv-python numpy

# 3. Upload src/arduino/arduino_scara.ino to the Arduino
#    (using the Arduino IDE and the AccelStepper library)

# 4. Configure the serial port and camera in src/ordenador_scara_3raya.py
#    (arduino -> "/dev/ttyACM0", CAM = 2)

# 5. Play
cd src
python3 ordenador_scara_3raya.py
```

> ⚠️ Before playing, you must **calibrate the coordinates of the 9 board cells** (`COORDS`) and the height values `Z_SEGURO` / `Z_ABAJO`.
> See [`src/README.md`](src/README.md#-calibración).

## 🧩 How It Works (Overview)

```text
 ┌────────────┐  image   ┌──────────────────────────┐  "base hand z"   ┌───────────────┐
 │   Camera   │─────────▶│  PC (Python)             │─────────────────▶│ Arduino UNO   │
 │  overhead  │          │  · detects board/pieces  │  serial 115200   │ + CNC Shield  │
 └────────────┘          │  · minimax (alpha-beta)  │◀─────────────────│ AccelStepper  │
                         │  · pick & place sequence │      "DONE"      └───────┬───────┘
                         └──────────────────────────┘                         │
                                                              3 NEMA motors + electromagnet
                                                              (base, arm, Z-axis, magnet)
```

1. The human player (using **blue pieces**, `'O'`) places or moves a piece and presses **Enter** / **CONTINUE**.
2. The camera detects the board (using geometry and edges) and the blue pieces. The current board state is compared with the previous one to determine the human's move.
3. The AI (`'X'`) calculates its move using **minimax with alpha-beta pruning**.
4. The robot performs a *pick & place* sequence: move up → move to the piece → move down → magnet ON → move up → move to the destination → move down → magnet OFF → move up.

**Implemented game rules:** Tic-Tac-Toe with an initial placement phase (3 pieces per player), followed by a **movement phase**, in which each player can move one of their own pieces to any unoccupied cell.

## 🛠️ Current Status and Known Issues

- [ ] The interface's **RESET** button only prints a message; it does not actually restart the game.
- [ ] `COORDS` in `ordenador_scara_3raya.py` and `puntos.txt` use **different coordinate systems** (different signs and Z values). The valid one is the system used in the main script; `puntos.txt` belongs to an older calibration.
- [ ] In `minimax` (minimizing branch), the line `beta = min(min_eval, eval)` should be `beta = min(beta, eval)`. The program works, but alpha-beta pruning is incorrect.
- [ ] `arduino_scara.ino` controls the magnet through pin `A0` (digital), while `arduino_iman.ino` uses driver pins 12/13. These are two different approaches to controlling the magnet; use the one that matches your wiring.
- [ ] The serial port (`/dev/ttyACM0`) and camera index (`CAM = 2`) are hardcoded. It would be better to move them to command-line arguments or a configuration file.
- [ ] The red color constants (`RED_HSV_*`) in the main script are unused (the board is detected using edges).

## 🎯 Future Goals

- Precise object placement.
- Motion imitation.
- Playing chess.

## 📄 License

[Apache License 2.0](LICENSE)

---

# 🇪🇸 Español

[🇬🇧 Back to English](#-english)

![Robotech Project](https://github.com/user-attachments/assets/0dacad12-90a4-4bbb-9c01-a09928a7dbbe)

![Version](https://img.shields.io/badge/Versi%C3%B3n%3A1.0.1-purple?logo=github&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-black?logo=arduino&logoColor=blue)
![Python](https://img.shields.io/badge/Python-3-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-green?logo=opencv&logoColor=white)

**Brazo robótico SCARA** (*Selective Compliance Assembly Robot Arm*) desarrollado por RoboTech URJC, basado en el [proyecto de HowToMechatronics](https://howtomechatronics.com/projects/scara-robot-how-to-build-your-own-arduino-based-robot/).

El robot cuenta con un **electroimán** como herramienta de trabajo y una **cámara cenital**, lo que le permite **jugar al tres en raya contra una persona**. La cámara detecta las fichas azules del jugador humano, un algoritmo minimax decide el siguiente movimiento del robot y el brazo SCARA coloca o mueve sus propias fichas mediante el electroimán.

## 👥 Colaboradores

| Nombre | GitHub | Rol |
|---|---|---|
| Justo Dario | [@JustoDario](https://github.com/JustoDario) | Líder del proyecto |
| Marcos Moreno | [@Marcox300](https://github.com/Marcox300) | Líder del proyecto |
| Adrián Manzanares | [@Amanza17](https://github.com/Amanza17) | Responsable de la asociación |
| María | [@mbenito9](https://github.com/mbenito9) | Colaboradora |
| Luis | [@luisitoon28](https://github.com/luisitoon28) | Colaborador |
| Mario | [@MarioC05](https://github.com/MarioC05) | Colaborador |
| — | [@alrolo1](https://github.com/alrolo1) | Colaborador |
| — | [@Edu-Afl](https://github.com/Edu-Afl) | Colaborador |
| — | [@granizocieza-cmyk](https://github.com/granizocieza-cmyk) | Colaborador |
| — | [@Iv00n8](https://github.com/Iv00n8) | Colaborador |
| — | [@jdelesc](https://github.com/jdelesc) | Colaborador |
| — | [@sokhna1](https://github.com/sokhna1) | Colaborador |

## 🎥 Vídeo de demostración

[![Vídeo de demostración](https://img.youtube.com/vi/Tudj6pG5uQk/0.jpg)](https://youtu.be/Tudj6pG5uQk)

## 📚 Índice de documentación

| Documento | Contenido |
|-----------|-----------|
| [`doc/README.md`](doc/README.md) | Montaje: lista de materiales, piezas impresas en 3D, cableado, asignación de pines y calibración mecánica |
| [`src/README.md`](src/README.md) | Software: firmware de Arduino, protocolo serie, programas de Python e instrucciones de ejecución |
| [`otros/README.md`](otros/README.md) | Pruebas, prototipos y código antiguo |

## 🗂️ Estructura del repositorio

```text
Robot-Scara/
├── README.md                      ← este archivo
├── LICENSE                        ← Apache 2.0
├── doc/
│   └── README.md                  ← guía de montaje y hardware
├── models/                        ← modelos 3D (STL)
│   ├── base_camara.stl
│   ├── soporte_camara.stl
│   └── rampa_palo.stl
├── src/                           ← código principal
│   ├── README.md
│   ├── ordenador_scara_3raya.py   ← programa principal (tres en raya + visión + robot)
│   ├── interfaz.py                ← control manual mediante clics del ratón (Tkinter, cinemática inversa)
│   ├── printer_scara.py           ← envía un archivo de posiciones al robot
│   ├── posiciones.txt             ← secuencia de ejemplo para printer_scara.py
│   ├── puntos.txt                 ← coordenadas de las 9 casillas (calibración antigua)
│   └── arduino/
│       ├── arduino_scara.ino      ← firmware principal
│       └── arduino_iman.ino       ← prueba independiente del electroimán
└── otros/                         ← pruebas y prototipos
    ├── README.md
    ├── testeo_pasos_scara.py      ← control manual mediante teclado (calibración de posiciones)
    ├── testeo_camara_hsv_rojo.py  ← calibración del color HSV mediante clics
    ├── prueba_scara_3_pasos.py    ← envío manual de "X Y Z"
    ├── jugar.py / jugar3.py       ← versiones anteriores (tres en raya / conecta cuatro)
    └── pruebas/                   ← prototipos (Arduino básico, interfaz Processing, cámara y tres en raya por consola)
```

## ⚡ Inicio rápido

```bash
# 1. Clonar el repositorio
git clone https://github.com/RoboTech-URJC/Robot-Scara.git
cd Robot-Scara

# 2. Instalar las dependencias de Python
pip install pyserial opencv-python numpy

# 3. Subir src/arduino/arduino_scara.ino al Arduino
#    (utilizando Arduino IDE y la biblioteca AccelStepper)

# 4. Configurar el puerto serie y la cámara en src/ordenador_scara_3raya.py
#    (arduino -> "/dev/ttyACM0", CAM = 2)

# 5. Ejecutar el programa
cd src
python3 ordenador_scara_3raya.py
```

> ⚠️ Antes de jugar, es necesario **calibrar las coordenadas de las 9 casillas del tablero** (`COORDS`) y los valores de altura `Z_SEGURO` / `Z_ABAJO`.
> Consulta [`src/README.md`](src/README.md#-calibración).

## 🧩 Cómo funciona

```text
 ┌────────────┐  imagen  ┌──────────────────────────┐  "base hand z"   ┌───────────────┐
 │  Cámara    │─────────▶│  PC (Python)             │─────────────────▶│ Arduino UNO   │
 │  cenital   │          │  · detecta tablero/fichas│  serie 115200    │ + CNC Shield  │
 └────────────┘          │  · minimax (alpha-beta)  │◀─────────────────│ AccelStepper  │
                         │  · secuencia pick&place │      "DONE"      └───────┬───────┘
                         └──────────────────────────┘                         │
                                                              3 motores NEMA + electroimán
                                                              (base, brazo, eje Z, imán)
```

1. El jugador humano (utilizando **fichas azules**, `'O'`) coloca o mueve una ficha y pulsa **Enter** / **CONTINUE**.
2. La cámara detecta el tablero (mediante geometría y bordes) y las fichas azules. Se compara el estado actual del tablero con el anterior para determinar el movimiento del jugador.
3. La IA (`'X'`) calcula su movimiento mediante el algoritmo **minimax con poda alpha-beta**.
4. El robot ejecuta una secuencia de *pick & place* (recoger y colocar): subir → desplazarse hasta la ficha → bajar → activar el electroimán → subir → desplazarse hasta la posición de destino → bajar → desactivar el electroimán → subir.

**Reglas del juego implementadas:** Tres en raya con una fase inicial de colocación (3 fichas por jugador), seguida de una **fase de movimiento**, en la que cada jugador puede mover una de sus fichas a cualquier casilla libre.

## 🛠️ Estado actual y problemas conocidos

- [ ] El botón **RESET** de la interfaz solo muestra un mensaje; no reinicia realmente la partida.
- [ ] `COORDS` en `ordenador_scara_3raya.py` y `puntos.txt` utilizan **sistemas de coordenadas diferentes** (distintos signos y valores de Z). El sistema válido es el utilizado en el programa principal; `puntos.txt` pertenece a una calibración antigua.
- [ ] En `minimax` (rama de minimización), la línea `beta = min(min_eval, eval)` debería ser `beta = min(beta, eval)`. El programa funciona, pero la poda alpha-beta no es correcta.
- [ ] `arduino_scara.ino` controla el electroimán mediante el pin `A0` (digital), mientras que `arduino_iman.ino` utiliza los pines 12/13 del controlador. Son dos métodos diferentes para controlar el electroimán; utiliza el que corresponda con tu cableado.
- [ ] El puerto serie (`/dev/ttyACM0`) y el índice de la cámara (`CAM = 2`) están definidos directamente en el código. Sería conveniente configurarlos mediante argumentos de línea de comandos o un archivo de configuración.
- [ ] Las constantes de color rojo (`RED_HSV_*`) del programa principal no se utilizan (el tablero se detecta mediante bordes).

## 🎯 Objetivos futuros

- Colocación precisa de objetos.
- Imitación de movimientos.
- Jugar al ajedrez.

## 📄 Licencia

[Apache License 2.0](LICENSE)

---

<p align="center">
  <a href="#-english">🇬🇧 English</a>
  &nbsp; | &nbsp;
  <a href="#-español">🇪🇸 Español</a>
</p>