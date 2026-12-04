# BikeFit Computer Vision

Una mala posición sobre la bici resta potencia y, con los kilómetros, acaba en lesiones. Corregirla suele
exigir un estudio biomecánico (*bike-fit*) en un centro especializado. **BikeFit Computer Vision** lo lleva a
casa con una webcam, un rodillo y cuatro pegatinas.

El sistema funciona en tiempo real con visión por ordenador clásica (OpenCV, sin deep learning) y tiene dos
bloques.

1. **Seguridad.** Arranca bloqueado y solo se abre al enseñar a la cámara una contraseña de gestos, el número
   de dedos levantados en el orden **4 → 3 → 2 → 1**.
2. **Bike-fit.** Sigue las pegatinas del hombro, la cadera, la rodilla y el tobillo mientras pedaleas, mide
   los ángulos de las articulaciones y te guía en tres tests que terminan con un consejo para ajustar el
   sillín y el manillar.

> Proyecto final de Visión por Ordenador I, ICAI (Universidad Pontificia Comillas), curso 2026/27.
> Javier Mochales López y Javier Martínez Berenguer.

## Instalación

Necesitas una webcam y Python 3.9 con OpenCV 4.8 y NumPy. Con conda:

```bash
git clone https://github.com/javmartineez/Proyecto_Final_VisionPorOrdenador.git
cd Proyecto_Final_VisionPorOrdenador
conda create -n voi-lab python=3.9
conda activate voi-lab
pip install opencv-python==4.8.0.76 numpy==1.26.4
```

## Uso

El repositorio ya incluye la calibración de nuestra webcam y los rangos de color, así que el programa se
puede lanzar directamente. Todos los scripts se ejecutan desde la raíz del repositorio.

```bash
python src/main.py
```

1. **Desbloqueo.** Enseña 4, 3, 2 y 1 dedos dentro del recuadro, de uno en uno. Mantén cada gesto hasta que
   se llene la barra y retira la mano para repetir un número. El puño borra lo introducido.
2. **Bike-fit.** Ponte las pegatinas en el hombro, la cadera, la rodilla y el tobillo, en el lado que ve la
   cámara. Coloca la bici en el rodillo de lado a la cámara y pedalea a ritmo suave. El sistema hace tres
   tests de 7 pedaladas cada uno.
   - Altura del sillín, con el ángulo de la rodilla en el punto más bajo de la pedalada.
   - Retroceso del sillín, con el ángulo de la tibia cuando la biela está delante.
   - Posición del manillar, con la inclinación del torso.

   Cada resultado sale en verde (correcto), naranja (mejorable) o rojo, junto con el ajuste recomendado.

| Fase | Tecla | Acción |
|---|---|---|
| Seguridad | `r` | Borra la secuencia |
| Bike-fit | `r` | Repite la sesión |
| Bike-fit | `i` | Vuelve a identificar las pegatinas |
| Bike-fit | `s` | Guarda una captura en `results/` |
| Bike-fit | `l` | Vuelve a bloquear |
| Ambas | `q` / `ESC` | Sale |

### Si cambia la luz o la cámara

- **Rango de la piel.** `python src/fingers_test.py`. Mueve las barras hasta que solo se vea la mano y sal
  con `q` para guardarlo en `data/skin_hsv.npz`.
- **Rango de las pegatinas.** `python src/markers_test.py`. Ajusta las barras hasta que solo se vean las
  cuatro pegatinas y copia los valores en `MARKER_LOWER` y `MARKER_UPPER` de `src/biomechanics.py`.
- **Calibración de otra cámara.** `python src/camera.py` y pulsa `s` para guardar unas 20 fotos de un tablero
  de ajedrez de 7×7 esquinas interiores en `data/calibration/`, con distintas inclinaciones y posiciones.
  Después ejecuta `python src/calibration.py`, que usa todas las fotos de esa carpeta y guarda
  `data/calibration.npz`.

## Cómo funciona

```
                    data/calibration.npz
                            │
Cámara ──► Corrección de ───┤
(1280x720)  distorsión      │
            (remap)         ▼
                    ┌─────────────────┐  contraseña   ┌──────────────────────────────────────────┐
                    │  SEGURIDAD      │  correcta     │  BIKE-FIT                                │
                    │  piel HSV       │ ────────────► │  pegatinas HSV → contornos → centros     │
                    │  → contorno     │               │  → identificación + Kalman (1 por marca) │
                    │  → dedos        │               │  → ángulos, fase y pedaladas             │
                    │  → decodificador│               │  → sesión guiada (3 tests)               │
                    └─────────────────┘               └──────────────────────────────────────────┘
                            │                                         │
                            └──────────► Salida de vídeo + FPS ◄──────┘
```

- **Calibración** (`calibration.py`). Calibración offline con un tablero de ajedrez, como en la Práctica 2
  (RMS de 1.17 px). El programa corrige la distorsión de cada frame con `remap`.
- **Seguridad** (`fingers_test.py`, `security.py`). Segmenta la piel en HSV y cuenta los dedos con los
  defectos de convexidad del contorno de la mano. Un gesto se registra al mantenerlo 10 frames, y la
  secuencia solo se compara con la contraseña al completarse.
- **Tracker y bike-fit** (`biomechanics.py`, `ui.py`). Segmenta las pegatinas en HSV y sigue cada una con un
  filtro de Kalman. La fase de la pedalada sale del tobillo, visto desde el centro de su trayectoria
  (que no es el eje del pedalier). Con ella se separan las pedaladas y se mide cada ángulo en su momento.

Los detalles y la justificación de los parámetros están en el [informe](informe/report.pdf).

## Estructura del repositorio

```
src/
  main.py           Programa principal: seguridad + bike-fit, con FPS
  camera.py         Captura de la cámara y contador de FPS; 's' guarda fotos para la calibración
  calibration.py    Calibración con el tablero de ajedrez -> data/calibration.npz
  fingers_test.py   Detector de dedos y ajuste del rango de la piel -> data/skin_hsv.npz
  security.py       Decodificador de la contraseña (también se puede ejecutar solo)
  markers_test.py   Ajuste del rango de las pegatinas
  biomechanics.py   Tracker, ángulos y sesión de bike-fit (también se puede ejecutar solo)
  ui.py             Utilidades de dibujo de la interfaz
data/               Calibración y rangos de color guardados (.npz)
informe/report.pdf  Informe
```

Las fotos de la calibración y de las pruebas no están en el repositorio porque salimos en ellas.

## Limitaciones

- La segmentación por color depende de la luz. Con otra iluminación hay que reajustar los rangos.
- Los ángulos se miden en 2D, así que la cámara debe estar perpendicular a la bici.
- El test del retroceso adapta la regla KOPS a la pegatina del tobillo, así que es una aproximación.

## Referencias

- Prácticas 1–5 de Visión por Ordenador I (segmentación HSV, calibración, morfología, filtro de Kalman).
- Documentación de OpenCV 4.8: <https://docs.opencv.org/4.8.0/>
- Rangos de bike-fit: guías de No Magic Pill, Livestrong y Fit Werx.
