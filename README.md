# Proyecto Final – Visión por Ordenador I

Sistema de visión clásica (sin deep learning) que funciona en tiempo real con la webcam del portátil:

1. **Sistema de seguridad**: el programa arranca bloqueado y solo se desbloquea al enseñar a la cámara una
   contraseña de gestos (número de dedos **4 → 3 → 2 → 1**).
2. **Bike-fit**: una vez desbloqueado, sigue 4 pegatinas rojas colocadas en el cuerpo del ciclista
   (hombro, cadera, rodilla y tobillo) mientras pedalea en un rodillo, calcula los ángulos articulares
   y hace una sesión guiada que recomienda cómo ajustar el sillín y el manillar.

Todo el vídeo se muestra con los **FPS** sobreimpresos.

> Asignatura Visión por Ordenador I – ICAI, Universidad Pontificia Comillas (curso 2026/27).
> Autores: Javier Mochales López y Javier Martínez Berenguer.

## Vídeo de demostración

*(enlace pendiente)*

## Diagrama de bloques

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
                    │  → dedos        │               │  → ángulos, biela y pedaladas            │
                    │  → decodificador│               │  → sesión guiada (3 tests)               │
                    └─────────────────┘               └──────────────────────────────────────────┘
                            │                                         │
                            └──────────► Salida de vídeo + FPS ◄──────┘
```

## Módulos

### 1. Calibración de la cámara (`src/calibration.py`)
Calibración offline con un tablero de ajedrez de 7x7 esquinas interiores (casillas de 25 mm), siguiendo la
Práctica 2: `findChessboardCorners` → `cornerSubPix` → `calibrateCamera`. Los parámetros intrínsecos y los
coeficientes de distorsión se guardan en `data/calibration.npz`, y el programa principal corrige la
distorsión de cada frame (`initUndistortRectifyMap` una vez + `remap` por frame).

| Parámetro | Valor |
|---|---|
| fx, fy | 869.5, 868.2 px |
| cx, cy | 667.6, 383.6 px |
| Error RMS de reproyección | 1.17 px |
| Imágenes válidas | 22 / 22 |

### 2. Sistema de seguridad (`src/fingers_test.py`, `src/security.py`)
- **Detector**: dentro de un recuadro fijo se segmenta la piel en HSV (`inRange`), se limpia la máscara con
  erosión y dilatación y se toma el contorno más grande. Los dedos se cuentan con la envolvente convexa y sus
  defectos de convexidad: cada hueco profundo (> 25 px) y estrecho (< 90°) es un valle entre dos dedos.
  Sin valles, la solidez del contorno distingue el puño (0) de un dedo (1).
- **Decodificador**: un gesto se registra cuando se mantiene 10 frames seguidos. La secuencia (hasta 4
  gestos) solo se comprueba al final, para no revelar qué gesto falla. El puño borra la secuencia.

### 3. Tracker y bike-fit (`src/biomechanics.py`, `src/ui.py`)
- **Detección**: pegatinas rojo coral segmentadas en HSV. El rojo está en los dos extremos del tono, así que
  el rango va de H 175 a 179 y de 0 a 12 (unión de dos `inRange`). Después, apertura y cierre morfológicos,
  contornos con área mínima y centro de masas de cada pegatina.
- **Identificación**: con las 4 pegatinas visibles, hombro = la más alta, tobillo = la más baja y rodilla =
  la más cercana al tobillo de las otras dos.
- **Seguimiento**: un filtro de Kalman por pegatina (estado x, y, vx, vy, como en la Práctica 5). Si falta
  alguna pegatina, cada filtro predice y se asocia con la detección más cercana; tras 15 frames sin verla se
  vuelve a identificar.
- **Biela**: el centro se estima con la posición media del tobillo en los últimos 3 s. Cada vuelta completa
  es una pedalada (20–150 rpm válidas), con la que se calcula la cadencia.
- **Sesión guiada** (7 pedaladas por test, perfil carretera):

| Test | Medida | Rango correcto |
|---|---|---|
| 1. Altura del sillín | Ángulo interior de la rodilla en el punto muerto inferior | 145–155° |
| 2. Retroceso del sillín | Ángulo de la tibia con la vertical con la biela horizontal | 5–15° |
| 3. Posición del manillar | Ángulo del torso con la horizontal | 25–35° |

Cada resultado se muestra como media ± desviación, en verde (correcto), naranja (mejorable) o rojo, con un
consejo de ajuste ("Sube el sillin", "Atrasa el sillin", ...).

## Estructura del repositorio

```
src/
  main.py           Programa principal: seguridad + bike-fit, con FPS
  camera.py         Captura de la cámara, contador de FPS; 's' guarda fotos para la calibración
  calibration.py    Calibración con el tablero de ajedrez -> data/calibration.npz
  fingers_test.py   Detector de dedos y ajuste del rango HSV de la piel -> data/skin_hsv.npz
  security.py       Decodificador de la contraseña (también se puede ejecutar solo)
  markers_test.py   Ajuste del rango HSV de las pegatinas -> data/marker_hsv.npz
  biomechanics.py   Tracker, ángulos y sesión de bike-fit (también se puede ejecutar solo)
  ui.py             Utilidades de dibujo de la interfaz
data/               Fotos de calibración y parámetros guardados (.npz)
results/            Capturas y resultados
informe/            Informe en LaTeX y script de figuras
```

## Instalación

Python 3.9 con OpenCV 4.8 y NumPy (el mismo entorno conda `voi-lab` de las prácticas):

```bash
conda create -n voi-lab python=3.9
conda activate voi-lab
pip install opencv-python==4.8.0.76 numpy==1.26.4
```

## Uso

Todos los scripts se ejecutan desde la raíz del repositorio.

1. **Fotos de calibración**: `python src/camera.py` y pulsa `s` para guardar cada foto del tablero en
   `data/calibration/` (unas 20–25, en distintas posiciones e inclinaciones). `calibration.py` usa las fotos
   a partir de `calib_24` (`first_image`); las anteriores son de la primera calibración.
2. **Calibración**: `python src/calibration.py` → imprime los parámetros y el RMS y guarda
   `data/calibration.npz`.
3. **Rango de la piel**: `python src/fingers_test.py`, ajusta las barras hasta que solo se vea la mano y sal
   con `q` (guarda `data/skin_hsv.npz`).
4. **Rango de las pegatinas** (si cambia la iluminación): `python src/markers_test.py` y copia los valores
   en `MARKER_LOWER` / `MARKER_UPPER` de `biomechanics.py`.
5. **Programa principal**: `python src/main.py`.
   - Enseña 4, 3, 2 y 1 dedos dentro del recuadro, de uno en uno (la imagen va en espejo).
   - Al desbloquear, súbete a la bici con las pegatinas puestas, de lado a la cámara, y pedalea a ritmo suave.

### Teclas de `main.py`

| Fase | Tecla | Acción |
|---|---|---|
| Seguridad | `r` | Borra la secuencia (el puño también) |
| Bike-fit | `r` | Repite la sesión |
| Bike-fit | `i` | Vuelve a identificar las pegatinas |
| Bike-fit | `s` | Guarda una captura en `results/` |
| Bike-fit | `l` | Vuelve a bloquear |
| Ambas | `q` / `ESC` | Salir |

## Limitaciones

- La segmentación por color depende de la iluminación: con otra luz hay que reajustar los rangos HSV.
- Los ángulos se miden en 2D, así que la cámara debe estar perpendicular al plano de la bici.
- La regla del retroceso del sillín (test 2) es una adaptación de la regla KOPS al marcador del tobillo y
  debe tomarse como aproximación.

## Referencias

- Prácticas 1–5 de Visión por Ordenador I (segmentación HSV, calibración, morfología, filtro de Kalman).
- Documentación de OpenCV 4.8: <https://docs.opencv.org/4.8.0/>
- Rangos de bike-fit: guías de No Magic Pill, Livestrong y Fit Werx; validación de medidas 2D frente a
  Retül: <https://pmc.ncbi.nlm.nih.gov/articles/PMC8271997/>
