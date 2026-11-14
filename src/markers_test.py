"""Prueba del tracker de pegatinas (biomecánica de bici).

Cuatro pegatinas de color en tobillo, rodilla, cadera y hombro, vistas de lado.
Ajusta los rangos HSV en la ventana 'Mascara' hasta que solo se vean las 4 pegatinas
(cajas amarillas = manchas detectadas). Para el rojo pon HMin > HMax (p. ej. 170 y 10):
el rango da la vuelta por 179 -> 0.
Teclas:
  'i'      olvida el seguimiento y vuelve a identificar las pegatinas
  'q'/ESC  sale y guarda el rango HSV en data/marker_hsv.npz
"""
import os
import time

import cv2
import numpy as np

from camera import Camera, FPSCounter, draw_fps
from fingers_test import create_trackbars, read_trackbars

PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MARKER_FILE = os.path.join(PROJECT_DIR, "data", "marker_hsv.npz")
CALIB_FILE = os.path.join(PROJECT_DIR, "data", "calibration.npz")

NAMES = ["hombro", "cadera", "rodilla", "tobillo"]  # de arriba abajo
MIN_AREA = 80        # área mínima (px) de una pegatina
MAX_DIST = 150       # distancia máxima (px) entre la predicción de Kalman y la detección
PROCESS_NOISE = 1.0  # ruido de proceso de Kalman (0.03 en la P5 se queda atrás con el pedaleo a 15 FPS)
LOST_FRAMES = 15     # frames sin ver una pegatina antes de darla por perdida (~1 s a 15 FPS)
BDC_WINDOW = 2.0   # segundos: la flexión mínima de rodilla en esta ventana ~ punto muerto inferior

# Rangos (verde = correcto, naranja = mejorable, rojo = riesgo) en grados
KNEE_RANGES = [(25, 35, (0, 255, 0)), (20, 40, (0, 165, 255))]   # flexión en el punto muerto inferior
TORSO_RANGES = [(35, 45, (0, 255, 0)), (25, 55, (0, 165, 255))]  # torso respecto a la horizontal


def load_marker_range():
    if os.path.exists(MARKER_FILE):
        m = np.load(MARKER_FILE)
        return m["lower"], m["upper"]
    return np.array([175, 110, 200]), np.array([12, 190, 255])  # rojo coral (H da la vuelta: 175-179 y 0-12)


def load_undistort_maps(size):
    """Mapas de corrección de la distorsión (Práctica 2), calculados una sola vez."""
    calib = np.load(CALIB_FILE)
    return cv2.initUndistortRectifyMap(calib["intrinsics"], calib["dist_coeffs"], None,
                                       calib["intrinsics"], size, cv2.CV_16SC2)


def color_mask(hsv, lower, upper):
    """inRange (P1). Si HMin > HMax el rango da la vuelta por 179 -> 0 (el rojo está en los dos extremos):
    por ejemplo HMin=170, HMax=10 coge H en [170, 179] y en [0, 10]."""
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv, lower, upper)
    high = cv2.inRange(hsv, np.array([lower[0], lower[1], lower[2]]), np.array([179, upper[1], upper[2]]))
    low = cv2.inRange(hsv, np.array([0, lower[1], lower[2]]), np.array([upper[0], upper[1], upper[2]]))
    return cv2.bitwise_or(high, low)


def detect_markers(frame, lower, upper):
    """Centros y cajas de las pegatinas: HSV + inRange (P1) -> erosión/dilatación (P3) -> contornos."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = color_mask(hsv, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(cv2.erode(mask, kernel), kernel)                       # quita puntos sueltos
    mask = cv2.erode(cv2.dilate(mask, kernel, iterations=2), kernel, iterations=2)  # rellena huecos (brillos)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted([c for c in contours if cv2.contourArea(c) > MIN_AREA], key=cv2.contourArea, reverse=True)[:4]
    centers, boxes = [], []
    for c in contours:
        m = cv2.moments(c)
        centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))  # centro de masas
        boxes.append(cv2.boundingRect(c))
    return centers, boxes, mask


def assign_markers(centers):
    """Ordena 4 centros como [hombro, cadera, rodilla, tobillo].
    Hombro = el más alto, tobillo = el más bajo (y crece hacia abajo). La rodilla puede quedar más alta
    que la cadera cuando el pedal está arriba, así que de las otras dos la rodilla es la más cercana al
    tobillo (la tibia siempre es más corta que la distancia cadera-tobillo)."""
    by_height = sorted(centers, key=lambda c: c[1])
    shoulder, ankle = by_height[0], by_height[3]
    a, b = by_height[1], by_height[2]
    if np.linalg.norm(np.array(a) - ankle) < np.linalg.norm(np.array(b) - ankle):
        a, b = b, a
    return [shoulder, a, b, ankle]


def create_kalman(x, y):
    # Igual que en la Práctica 5D: estado (x, y, vx, vy), medida (x, y)
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.processNoiseCov = PROCESS_NOISE * np.eye(4, dtype=np.float32)
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    return kf


def angle(a, b, c):
    """Ángulo interior en b (grados) formado por los puntos a-b-c."""
    ba, bc = np.array(a) - np.array(b), np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def range_color(value, ranges):
    for lo, hi, color in ranges:
        if lo <= value <= hi:
            return color
    return (0, 0, 255)  # rojo


if __name__ == "__main__":
    lower, upper = load_marker_range()
    create_trackbars('Mascara', lower, upper)
    fps_counter = FPSCounter()
    filters = None          # un Kalman por pegatina, en el orden de NAMES
    missing = [0, 0, 0, 0]  # frames seguidos sin ver cada pegatina
    knee_history = []       # (tiempo, flexión de rodilla) para buscar el punto muerto inferior

    with Camera(0, 1280, 720) as cam:
        map1, map2 = load_undistort_maps((cam.width, cam.height))
        while True:
            frame = cam.read()
            if frame is None:
                break
            frame = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

            lower, upper = read_trackbars('Mascara')
            centers, boxes, mask = detect_markers(frame, lower, upper)

            # Todas las manchas detectadas, en amarillo (ayuda a ajustar el HSV)
            for x, y, w, h in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 1)

            points = None
            if len(centers) == 4:
                # Con las 4 a la vista se identifican de nuevo en cada frame (no se arrastran errores)
                ordered = assign_markers(centers)
                if filters is None:
                    filters = [create_kalman(*c) for c in ordered]
                for kf, c in zip(filters, ordered):
                    kf.predict()
                    kf.correct(np.array([[c[0]], [c[1]]], np.float32))
                missing = [0, 0, 0, 0]
            elif filters is not None:
                # Falta alguna: cada Kalman predice y se asocia con la detección más cercana a su predicción
                used = set()
                for j, kf in enumerate(filters):
                    pred = kf.predict()[:2, 0]
                    dists = [np.linalg.norm(np.array(c) - pred) if i not in used else np.inf
                             for i, c in enumerate(centers)]
                    if len(dists) > 0 and min(dists) < MAX_DIST:
                        i = int(np.argmin(dists))
                        used.add(i)
                        kf.correct(np.array([[centers[i][0]], [centers[i][1]]], np.float32))
                        missing[j] = 0
                    else:
                        missing[j] += 1          # no se ve: se usa la predicción
                if max(missing) > LOST_FRAMES:
                    filters = None               # perdida demasiado tiempo: se vuelve a buscar

            if filters is not None:
                points = [tuple(kf.statePost[:2, 0]) for kf in filters]
                for x, y, w, h in boxes:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if points is not None:
                shoulder, hip, knee, ankle = points
                knee_flex = 180 - angle(hip, knee, ankle)            # 0 = pierna recta
                hip_angle = angle(shoulder, hip, knee)
                torso = np.degrees(np.arctan2(hip[1] - shoulder[1], abs(shoulder[0] - hip[0])))

                now = time.perf_counter()
                knee_history = [(t, v) for t, v in knee_history if now - t < BDC_WINDOW] + [(now, knee_flex)]
                knee_bdc = min(v for _, v in knee_history)            # máxima extensión reciente

                # Esqueleto y nombres
                pts = [tuple(int(v) for v in p) for p in points]
                for p, q in zip(pts, pts[1:]):
                    cv2.line(frame, p, q, (255, 255, 255), 2)
                for p, name in zip(pts, NAMES):
                    cv2.circle(frame, p, 6, (255, 0, 255), -1)
                    cv2.putText(frame, name, (p[0] + 12, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Panel de ángulos con colores por rango
                cv2.putText(frame, f"Rodilla (PMI): {knee_bdc:5.1f} deg", (20, 100), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, range_color(knee_bdc, KNEE_RANGES), 2)
                cv2.putText(frame, f"Torso: {torso:5.1f} deg", (20, 140), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, range_color(torso, TORSO_RANGES), 2)
                cv2.putText(frame, f"Cadera: {hip_angle:5.1f} deg", (20, 180), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (255, 255, 255), 2)
                cv2.putText(frame, f"Rodilla ahora: {knee_flex:5.1f} deg", (20, 220), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2)
            else:
                cv2.putText(frame, f"Buscando 4 pegatinas ({len(centers)} vistas)", (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            draw_fps(frame, fps_counter.tick())
            cv2.imshow('Pegatinas', frame)
            cv2.imshow('Mascara', mask)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('i'):
                filters, knee_history = None, []

    np.savez(MARKER_FILE, lower=lower, upper=upper)
    print("Rango HSV de las pegatinas guardado en data/marker_hsv.npz:", lower, upper)
    cv2.destroyAllWindows()
