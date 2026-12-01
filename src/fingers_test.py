"""Prueba del detector de dedos en directo y ajuste del rango HSV de la piel con barras.

Teclas: 's' guarda el frame sin dibujos en data/security/gesto_<n>.jpg (fotos para el informe),
        'q' o ESC sale y guarda el rango HSV en data/skin_hsv.npz.
"""
import os

import cv2
import numpy as np

from camera import Camera, FPSCounter, draw_fps, save_image

PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SKIN_FILE = os.path.join(PROJECT_DIR, "data", "skin_hsv.npz")
PHOTO_DIR = os.path.join(PROJECT_DIR, "data", "security")

# Recuadro donde se analiza la mano (x0, y0, x1, y1) sobre el frame de 1280x720
ROI = (800, 150, 1200, 550)
MIN_AREA = 5000      # área mínima (px) para considerar que hay una mano
MIN_DEPTH = 25       # profundidad mínima (px) de un hueco para contarlo como hueco entre dedos
MAX_ANGLE = 90       # ángulo máximo (grados) en el fondo de un hueco entre dos dedos
SOLIDITY_FIST = 0.85 # sin huecos: área contorno / área envolvente > esto -> puño (0), si no -> 1 dedo


def nothing(x):
    pass


def load_skin_range():
    """Último rango HSV guardado; si no hay ninguno, un rango típico de piel."""
    if os.path.exists(SKIN_FILE):
        skin = np.load(SKIN_FILE)
        return skin["lower"], skin["upper"]
    return np.array([0, 40, 60]), np.array([20, 255, 255])


def save_skin_range(lower, upper):
    np.savez(SKIN_FILE, lower=lower, upper=upper)


def create_trackbars(window, lower, upper):
    # Igual que get_hsv_color_ranges() de la Práctica 1, empezando en el rango dado
    cv2.namedWindow(window)
    cv2.createTrackbar('HMin', window, int(lower[0]), 179, nothing)
    cv2.createTrackbar('SMin', window, int(lower[1]), 255, nothing)
    cv2.createTrackbar('VMin', window, int(lower[2]), 255, nothing)
    cv2.createTrackbar('HMax', window, int(upper[0]), 179, nothing)
    cv2.createTrackbar('SMax', window, int(upper[1]), 255, nothing)
    cv2.createTrackbar('VMax', window, int(upper[2]), 255, nothing)


def read_trackbars(window):
    lower = np.array([cv2.getTrackbarPos(n, window) for n in ('HMin', 'SMin', 'VMin')])
    upper = np.array([cv2.getTrackbarPos(n, window) for n in ('HMax', 'SMax', 'VMax')])
    return lower, upper


def skin_mask(roi, lower, upper):
    """Máscara binaria de la piel: suavizado (P3) -> HSV + inRange (P1) -> erosión y dilatación (P3)."""
    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=2)   # quita puntos sueltos
    mask = cv2.dilate(mask, kernel, iterations=2)  # recupera el tamaño de la mano
    return mask


def count_fingers(mask):
    """Devuelve (n_dedos, contorno, puntos de los huecos). n_dedos = -1 si no hay mano."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return -1, None, []
    cnt = max(contours, key=cv2.contourArea)  # la mano es la mancha más grande
    if cv2.contourArea(cnt) < MIN_AREA:
        return -1, None, []

    hull = cv2.convexHull(cnt, returnPoints=False)
    defects = cv2.convexityDefects(cnt, hull)

    valleys = []
    if defects is not None:
        for s, e, f, d in defects[:, 0]:
            start, end, far = cnt[s][0], cnt[e][0], cnt[f][0]
            # Ángulo en el fondo del hueco (teorema del coseno): entre dos dedos es agudo
            a = np.linalg.norm(end - start)
            b = np.linalg.norm(far - start)
            c = np.linalg.norm(far - end)
            angle = np.degrees(np.arccos((b ** 2 + c ** 2 - a ** 2) / (2 * b * c + 1e-6)))
            if d / 256 > MIN_DEPTH and angle < MAX_ANGLE:   # d viene en px * 256
                valleys.append(tuple(far))

    if len(valleys) > 0:
        return len(valleys) + 1, cnt, valleys

    # Sin huecos: puño (mancha casi convexa) o un solo dedo (sobresale de la envolvente)
    solidity = cv2.contourArea(cnt) / cv2.contourArea(cv2.convexHull(cnt))
    return (0 if solidity > SOLIDITY_FIST else 1), cnt, valleys


if __name__ == "__main__":
    lower, upper = load_skin_range()
    create_trackbars('Mascara', lower, upper)
    fps_counter = FPSCounter()
    x0, y0, x1, y1 = ROI

    with Camera(0, 1280, 720) as cam:
        while True:
            frame = cam.read()
            if frame is None:
                break
            frame = cv2.flip(frame, 1)  # efecto espejo: más natural para hacer gestos
            clean = frame.copy()        # sin dibujos, para guardarlo con 's'
            roi = frame[y0:y1, x0:x1]

            lower, upper = read_trackbars('Mascara')
            mask = skin_mask(roi, lower, upper)
            n, cnt, valleys = count_fingers(mask)

            # Dibujo: recuadro, contorno, envolvente y huecos
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
            if cnt is not None:
                cv2.drawContours(roi, [cnt], -1, (255, 0, 0), 2)
                cv2.drawContours(roi, [cv2.convexHull(cnt)], -1, (0, 255, 255), 2)
                for p in valleys:
                    cv2.circle(roi, p, 8, (0, 0, 255), -1)
            text = "Sin mano" if n < 0 else f"Dedos: {n}"
            cv2.putText(frame, text, (x0, y0 - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            draw_fps(frame, fps_counter.tick())

            cv2.imshow('Dedos', frame)
            cv2.imshow('Mascara', mask)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('s'):
                path = os.path.join(PHOTO_DIR, f"gesto_{n}.jpg" if n >= 0 else "sin_mano.jpg")
                save_image(path, clean)
                print("Guardado", path)

    save_skin_range(lower, upper)
    print("Rango HSV guardado en data/skin_hsv.npz:", lower, upper)
    cv2.destroyAllWindows()
