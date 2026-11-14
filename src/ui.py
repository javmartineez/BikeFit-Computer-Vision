"""Elementos de la interfaz (paneles, textos, barras y arcos).

Los elementos semitransparentes se dibujan en una copia del frame (overlay) y se mezclan una sola vez
por frame con cv2.addWeighted; los textos y líneas se dibujan después, nítidos, sobre el frame.
Las fuentes de OpenCV no tienen tildes, 'ñ' ni '°': los textos van sin tildes y el símbolo de grado
se dibuja como un círculo pequeño.
"""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_DUPLEX
AA = cv2.LINE_AA

# Paleta (BGR)
WHITE = (240, 240, 240)
GRAY = (150, 150, 150)
DARK = (25, 25, 25)
ACCENT = (255, 190, 40)     # azul claro: "midiendo"
GREEN = (110, 210, 90)
ORANGE = (40, 170, 255)
RED = (80, 80, 235)
ALPHA = 0.6                 # opacidad de los paneles


def blend(overlay, frame):
    """Mezcla en el frame todo lo dibujado en el overlay (paneles semitransparentes)."""
    cv2.addWeighted(overlay, ALPHA, frame, 1 - ALPHA, 0, dst=frame)


def text_size(s, scale, thick=1):
    return cv2.getTextSize(s, FONT, scale, thick)[0]


def text(img, s, org, scale=0.6, color=WHITE, thick=1, outline=False):
    org = (int(org[0]), int(org[1]))
    if outline:  # borde oscuro para que se lea sobre cualquier fondo
        cv2.putText(img, s, org, FONT, scale, DARK, thick + 3, AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, AA)


def degrees_text(img, s, org, scale=0.6, color=WHITE, thick=1, outline=False):
    """Texto seguido del símbolo de grado (dibujado como un círculo pequeño). Devuelve el ancho total."""
    text(img, s, org, scale, color, thick, outline)
    w, h = text_size(s, scale, thick)
    r = max(2, int(4 * scale))
    center = (int(org[0] + w + r + 2), int(org[1] - h + r))
    if outline:
        cv2.circle(img, center, r, DARK, thick + 3, AA)
    cv2.circle(img, center, r, color, thick, AA)
    return w + 2 * r + 4


def panel(overlay, x0, y0, x1, y1, color=DARK):
    cv2.rectangle(overlay, (int(x0), int(y0)), (int(x1), int(y1)), color, -1)


def progress_bar(img, x, y, w, h, frac, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), -1)
    cv2.rectangle(img, (x, y), (x + int(w * min(max(frac, 0), 1)), y + h), color, -1)


def _arc_limits(vertex, a, b):
    """Ángulos de inicio y barrido (grados, sentido de cv2.ellipse) del ángulo interior a-vertex-b."""
    start = np.degrees(np.arctan2(a[1] - vertex[1], a[0] - vertex[0]))
    end = np.degrees(np.arctan2(b[1] - vertex[1], b[0] - vertex[0]))
    sweep = (end - start) % 360
    if sweep > 180:
        start, sweep = end, 360 - sweep
    return start, sweep


def arc_fill(overlay, vertex, a, b, color, radius):
    """Sector relleno (semitransparente) del ángulo interior a-vertex-b."""
    start, sweep = _arc_limits(vertex, a, b)
    v = (int(vertex[0]), int(vertex[1]))
    cv2.ellipse(overlay, v, (radius, radius), 0, start, start + sweep, color, -1, AA)


def arc_label(frame, vertex, a, b, value, color, radius):
    """Borde del arco y valor del ángulo dentro, sobre la bisectriz."""
    start, sweep = _arc_limits(vertex, a, b)
    v = (int(vertex[0]), int(vertex[1]))
    cv2.ellipse(frame, v, (radius, radius), 0, start, start + sweep, color, 2, AA)
    mid = np.radians(start + sweep / 2)
    s = f"{value:.0f}"
    w, h = text_size(s, 0.65, 1)
    cx = v[0] + (radius + 24) * np.cos(mid)
    cy = v[1] + (radius + 24) * np.sin(mid)
    degrees_text(frame, s, (cx - w / 2 - 4, cy + h / 2), 0.65, color, 1, outline=True)


def dashed_line(img, p, q, color, dash=10):
    p, q = np.array(p, float), np.array(q, float)
    n = max(int(np.linalg.norm(q - p) / dash), 1)
    for i in range(0, n, 2):
        a = p + (q - p) * i / n
        b = p + (q - p) * min(i + 1, n) / n
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, 1, AA)
