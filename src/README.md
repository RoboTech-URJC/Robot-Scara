# 💻 Software (`src/`)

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

SCARA code: Arduino firmware + Python programs that control it.

## 📁 Contents

| File | Description |
|------|-------------|
| `arduino/arduino_scara.ino` | **Main firmware**: receives serial commands and drives the motors/magnet |
| `arduino/arduino_iman.ino` | Standalone electromagnet test (pins 12/13), switches on and off every 3 s |
| `ordenador_scara_3raya.py` | **Main program**: human vs robot Tic-Tac-Toe (camera + minimax + pick & place) |
| `interfaz.py` | Manual control: click on a canvas → inverse kinematics → robot |
| `printer_scara.py` | Sends a position file line by line (`posiciones.txt` by default) |
| `posiciones.txt` | Example sequence for `printer_scara.py` |
| `puntos.txt` | Coordinates of the 9 board cells from an **old** calibration (does not match the current `COORDS`) |

## 🧰 Requirements

**Arduino**
- Arduino IDE
- **AccelStepper** library (Library Manager → "AccelStepper")

**Python 3**
```bash
pip install pyserial opencv-python numpy
# Tkinter (only for interfaz.py); on Debian/Ubuntu:
sudo apt install python3-tk
```

**Linux:** to access the serial port without `sudo`:
```bash
sudo usermod -aG dialout $USER   # log out and back in
```

## 🚀 How to Run It

### 1. Upload the firmware
1. Open `src/arduino/arduino_scara.ino` in the Arduino IDE.
2. Select the **Arduino UNO** board and the port.
3. Upload the sketch. The serial monitor (115200) should show: `Arduino listo para recibir posiciones por Serial.`
4. **Close the serial monitor** before launching Python (only one program can use the port).

### 2. Adjust the configuration
In the Python scripts the serial port is hardcoded. Edit it if yours is not `/dev/ttyACM0`:

```python
arduino = serial.Serial("/dev/ttyACM0", 115200, timeout=1)   # Windows: "COM3"
```

In `ordenador_scara_3raya.py` also adjust:

```python
CAM = 2          # camera index (0, 1, 2…)
```

### 3. Launch the main program
```bash
cd src
python3 ordenador_scara_3raya.py
```

The **Interfaz** window opens, with the camera view on the left and the menu on the right.

**How to play**
1. The human starts (blue pieces, `'O'`).
2. Place a piece on the board and press **Enter** or the **CONTINUAR** (continue) button.
3. The program compares the board with the previous state; if the move is valid, the robot (`'X'`) plays.
4. Once each side has 3 pieces, the **movement phase** begins: you must move *one* of your own pieces to an empty cell.
5. Press `q` to quit (the robot returns to its initial position).

If no valid move is confirmed within 60 s, the turn is retried.

### 4. Other programs
```bash
python3 interfaz.py        # manual control with click + Z slider
python3 printer_scara.py   # runs posiciones.txt (2 s between lines)
```

## 📡 PC ↔ Arduino Serial Protocol

115200 baud, one command per line (`\n`). The Arduino replies `DONE` when each command finishes and **does not read the next one while it is moving**.

| Command | Example | Effect |
|---------|---------|--------|
| `base hand z` | `-730 975 1000` | Moves the 3 motors to **absolute positions in steps** |
| `X time X` | `X 1000 X` | Pause of `time` ms on the Arduino |
| `Y ENCENDER Y` | `Y ENCENDER Y` | Switches the electromagnet on |
| `Z APAGAR Z` | `Z APAGAR Z` | Switches the electromagnet off |

`posiciones.txt` format (sent as is):
```
800 0 -15000
X 1000 X

0 0 0
```

## 🧠 How `ordenador_scara_3raya.py` Is Organized

| Block | Main functions |
|-------|----------------|
| Configuration | HSV constants, board geometry, `CAM`, `COORDS`, `ORIGIN`, `Z_SEGURO`, `Z_ABAJO` |
| Game logic | `check_winner`, `get_possible_moves`, `apply_move` |
| AI | `minimax` (alpha-beta, depth 5) and `best_move` |
| Communication | `send_to_arduino` (waits for `DONE`, 30 s timeout), `go_to_origin` |
| Vision | `find_pieces_on_board`: board via Canny + square contour; blue pieces via HSV inside the ROI |
| Interface | `draw_interface`, `mouse_callback` (OpenCV window with buttons) |
| Turns | `player_turn` (human, via camera), `execute_pick_and_place` (robot), `play_game` |

**Pick & place sequence** (`execute_pick_and_place`):

1. Move above the piece at `Z_SEGURO` → lower to `Z_ABAJO` → magnet ON → 1 s pause → raise.
2. Move above the destination cell at `Z_SEGURO` → lower → magnet OFF → 1 s pause → raise.
3. Return to `ORIGIN` at `Z_SEGURO`.

## 🎯 Calibration

### Cell positions
1. Run `python3 ../otros/testeo_pasos_scara.py` and move the robot with the keyboard.
2. Write down the absolute position over each cell.
3. Update `COORDS`, `ORIGIN`, `Z_SEGURO` and `Z_ABAJO` in `ordenador_scara_3raya.py`.

```python
COORDS = {
    (0, 0): (-730, 975, 1000),   # (row, column): (base, hand, z)
    ...
}
```

### Colors (HSV)
1. Run `python3 ../otros/testeo_camara_hsv_rojo.py` (set `CAM` inside the script).
2. Click 10 times on red areas, then 10 times on blue pieces.
3. Copy the `BLUE_HSV_LOW` / `BLUE_HSV_HIGH` lines it prints into `ordenador_scara_3raya.py`.

### Board detection
If the board is not found, tune `BOARD_MIN_AREA`, `BOARD_ASPECT_RATIO_TOL`, `CANNY_LOW` and `CANNY_HIGH`.

## 🩺 Troubleshooting

| Symptom | Likely cause |
|---------|--------------|
| `Error al conectar con Arduino` | Wrong port, Arduino IDE/serial monitor open, missing permissions (`dialout`) |
| `Timeout esperando DONE` | Firmware not uploaded, different baud rate, or motors without power |
| `No se pudo abrir la cámara` | Wrong `CAM` or another application using the camera |
| Board not detected | Lighting, board not fully in the image, or Canny/area thresholds |
| Pieces not detected | Recalibrate `BLUE_HSV_*` |
| Loses steps / drifts | Lower speed/acceleration in the firmware and repeat the manual homing |

---

# 🇪🇸 Español

[🇬🇧 Back to English](#-english)

Código del SCARA: firmware de Arduino + programas de Python que lo controlan.

## 📁 Contenido

| Archivo | Descripción |
|---------|-------------|
| `arduino/arduino_scara.ino` | **Firmware principal**: recibe comandos por serie y mueve motores/imán |
| `arduino/arduino_iman.ino` | Prueba independiente del electroimán (pines 12/13), lo enciende y apaga cada 3 s |
| `ordenador_scara_3raya.py` | **Programa principal**: tres en raya humano vs robot (cámara + minimax + pick & place) |
| `interfaz.py` | Control manual: clic en un canvas → cinemática inversa → robot |
| `printer_scara.py` | Envía línea a línea un fichero de posiciones (por defecto `posiciones.txt`) |
| `posiciones.txt` | Secuencia de ejemplo para `printer_scara.py` |
| `puntos.txt` | Coordenadas de las 9 casillas de una calibración **antigua** (no coincide con el `COORDS` actual) |

## 🧰 Requisitos

**Arduino**
- Arduino IDE
- Biblioteca **AccelStepper** (Gestor de bibliotecas → "AccelStepper")

**Python 3**
```bash
pip install pyserial opencv-python numpy
# Tkinter (solo para interfaz.py); en Debian/Ubuntu:
sudo apt install python3-tk
```

**Linux:** para acceder al puerto serie sin `sudo`:
```bash
sudo usermod -aG dialout $USER   # cerrar sesión y volver a entrar
```

## 🚀 Cómo ejecutarlo

### 1. Subir el firmware
1. Abre `src/arduino/arduino_scara.ino` en el Arduino IDE.
2. Selecciona la placa **Arduino UNO** y el puerto.
3. Sube el sketch. En el monitor serie (115200) deberías ver: `Arduino listo para recibir posiciones por Serial.`
4. **Cierra el monitor serie** antes de lanzar Python (solo un programa puede usar el puerto).

### 2. Ajustar la configuración
En los scripts de Python el puerto serie está escrito en el código. Edítalo si el tuyo no es `/dev/ttyACM0`:

```python
arduino = serial.Serial("/dev/ttyACM0", 115200, timeout=1)   # Windows: "COM3"
```

En `ordenador_scara_3raya.py` ajusta además:

```python
CAM = 2          # índice de la cámara (0, 1, 2…)
```

### 3. Lanzar el programa principal
```bash
cd src
python3 ordenador_scara_3raya.py
```

Se abre la ventana **Interfaz**, con la vista de la cámara a la izquierda y el menú a la derecha.

**Cómo se juega**
1. Empieza el humano (fichas azules, `'O'`).
2. Coloca una ficha en el tablero y pulsa **Enter** o el botón **CONTINUAR**.
3. El programa compara el tablero con el estado anterior; si el movimiento es válido, juega el robot (`'X'`).
4. Cuando cada bando tiene 3 fichas empieza la **fase de movimiento**: hay que mover *una* ficha propia a una casilla vacía.
5. Pulsa `q` para salir (el robot vuelve a la posición inicial).

Si en 60 s no se confirma una jugada válida, el turno se reintenta.

### 4. Otros programas
```bash
python3 interfaz.py        # control manual con clic + slider de Z
python3 printer_scara.py   # ejecuta posiciones.txt (2 s entre líneas)
```

## 📡 Protocolo serie PC ↔ Arduino

115200 baudios, una orden por línea (`\n`). El Arduino responde `DONE` al terminar cada orden y **no lee la siguiente mientras se está moviendo**.

| Orden | Ejemplo | Efecto |
|-------|---------|--------|
| `base mano z` | `-730 975 1000` | Mueve los 3 motores a posiciones **absolutas en pasos** |
| `X tiempo X` | `X 1000 X` | Pausa de `tiempo` ms en el Arduino |
| `Y ENCENDER Y` | `Y ENCENDER Y` | Enciende el electroimán |
| `Z APAGAR Z` | `Z APAGAR Z` | Apaga el electroimán |

Formato de `posiciones.txt` (se envía tal cual):
```
800 0 -15000
X 1000 X

0 0 0
```

## 🧠 Cómo está organizado `ordenador_scara_3raya.py`

| Bloque | Funciones principales |
|--------|-----------------------|
| Configuración | Constantes HSV, geometría del tablero, `CAM`, `COORDS`, `ORIGIN`, `Z_SEGURO`, `Z_ABAJO` |
| Lógica del juego | `check_winner`, `get_possible_moves`, `apply_move` |
| IA | `minimax` (alfa-beta, profundidad 5) y `best_move` |
| Comunicación | `send_to_arduino` (espera `DONE`, timeout de 30 s), `go_to_origin` |
| Visión | `find_pieces_on_board`: tablero mediante Canny + contorno cuadrado; fichas azules mediante HSV dentro del ROI |
| Interfaz | `draw_interface`, `mouse_callback` (ventana de OpenCV con botones) |
| Turnos | `player_turn` (humano, por cámara), `execute_pick_and_place` (robot), `play_game` |

**Secuencia de pick & place** (`execute_pick_and_place`):

1. Ir sobre la ficha a `Z_SEGURO` → bajar a `Z_ABAJO` → imán ON → pausa de 1 s → subir.
2. Ir sobre la casilla destino a `Z_SEGURO` → bajar → imán OFF → pausa de 1 s → subir.
3. Volver a `ORIGIN` a `Z_SEGURO`.

## 🎯 Calibración

### Posiciones de las casillas
1. Ejecuta `python3 ../otros/testeo_pasos_scara.py` y mueve el robot con el teclado.
2. Anota la posición absoluta sobre cada casilla.
3. Actualiza `COORDS`, `ORIGIN`, `Z_SEGURO` y `Z_ABAJO` en `ordenador_scara_3raya.py`.

```python
COORDS = {
    (0, 0): (-730, 975, 1000),   # (fila, columna): (base, mano, z)
    ...
}
```

### Colores (HSV)
1. Ejecuta `python3 ../otros/testeo_camara_hsv_rojo.py` (ajusta `CAM` dentro del script).
2. Haz 10 clics sobre zonas rojas y después 10 sobre fichas azules.
3. Copia en `ordenador_scara_3raya.py` las líneas `BLUE_HSV_LOW` / `BLUE_HSV_HIGH` que imprime.

### Detección del tablero
Si no se encuentra el tablero, ajusta `BOARD_MIN_AREA`, `BOARD_ASPECT_RATIO_TOL`, `CANNY_LOW` y `CANNY_HIGH`.

## 🩺 Problemas frecuentes

| Síntoma | Causa probable |
|---------|----------------|
| `Error al conectar con Arduino` | Puerto incorrecto, Arduino IDE/monitor serie abierto, falta de permisos (`dialout`) |
| `Timeout esperando DONE` | Firmware no cargado, baudios distintos o motores sin alimentación |
| `No se pudo abrir la cámara` | `CAM` incorrecto u otra aplicación usando la cámara |
| No detecta el tablero | Iluminación, tablero incompleto en la imagen o umbrales de Canny/área |
| No detecta fichas | Recalibrar `BLUE_HSV_*` |
| Pierde pasos / se desplaza | Reducir velocidad/aceleración en el firmware y repetir el homing manual |

---

<p align="center">
  <a href="#-english">🇬🇧 English</a>
  &nbsp; | &nbsp;
  <a href="#-español">🇪🇸 Español</a>
</p>