"""Biomecánica de bici: seguimiento de 4 pegatinas rojas, ángulos en tiempo real y sesión de fitting guiada.

Pegatinas en hombro, cadera, rodilla y tobillo, cámara de lado y bici en el rodillo.
La sesión hace 3 tests seguidos, de STROKES_PER_TEST pedaladas cada uno:
  1. Altura del sillín     -> ángulo de rodilla en el punto muerto inferior (PMI)
  2. Retroceso del sillín  -> ángulo de la tibia con la vertical con la biela horizontal (regla KOPS)
  3. Posición del manillar -> ángulo del torso con la horizontal (perfil carretera)
Teclas: 'r' repite la sesión, 's' guarda una captura en results/, 'i' reidentifica las pegatinas, 'q'/ESC sale.
"""
import os
import time

import cv2
import numpy as np

import ui
from camera import Camera, FPSCounter, save_image

PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CALIB_FILE = os.path.join(PROJECT_DIR, "data", "calibration.npz")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

# ---- Detección (rango ajustado con markers_test.py) -------------------------------------------
# La piel queda fuera por el tono (H ~16-18).
MARKER_LOWER = np.array([150, 60, 100])   # rosa magenta; S baja para incluir el brillo
MARKER_UPPER = np.array([179, 255, 255])
MIN_AREA = 30       # área mínima (px) de una pegatina (miden ~40-320 px según la distancia y el giro)

# ---- Seguimiento ------------------------------------------------------------------------------
MAX_DIST = 150       # distancia máxima (px) entre la predicción de Kalman y la detección
PROCESS_NOISE = 1.0  # ruido de proceso de Kalman, igual en las 4 (0.03, el de la P5, se sale en las curvas)
LOST_FRAMES = 15     # frames sin ver una pegatina antes de darla por perdida (~0.5 s a 30 FPS)

# ---- Fase de la pedalada ----------------------------------------------------------------------
ANKLE_HISTORY = 3.0  # s de posiciones del tobillo para el centro de su trayectoria (al menos una vuelta)
MIN_ANKLE_PX = 40    # recorrido mínimo del tobillo (px) para considerar que se está pedaleando
MIN_REV, MAX_REV = 0.4, 3.0   # duración válida de una pedalada (s): 20-150 rpm

# ---- Sesión de fitting ------------------------------------------------------------------------
STROKES_PER_TEST = 7
# Rangos (verde = correcto, naranja = mejorable; fuera = riesgo), en grados
KNEE_RANGES = [(145, 155, ui.GREEN), (140, 160, ui.ORANGE)]    # interior; = 25-35 de flexión
SHIN_RANGES = [(5, 15, ui.GREEN), (0, 20, ui.ORANGE)]          # tibia vs vertical, rodilla por delante > 0
TORSO_RANGES = [(25, 35, ui.GREEN), (20, 40, ui.ORANGE)]       # perfil carretera
TESTS = [
    dict(key="knee", title="ALTURA DEL SILLIN", ranges=KNEE_RANGES,
         low="Sube el sillin", high="Baja el sillin"),
    dict(key="shin", title="RETROCESO DEL SILLIN", ranges=SHIN_RANGES,
         low="Adelanta el sillin", high="Atrasa el sillin"),
    dict(key="torso", title="POSICION DEL MANILLAR", ranges=TORSO_RANGES,
         low="Sube o acerca el manillar", high="Baja o aleja el manillar"),
]


# ================================ Detección ====================================================
def load_undistort_maps(size):
    """Mapas de corrección de la distorsión (Práctica 2), calculados una sola vez."""
    calib = np.load(CALIB_FILE)
    return cv2.initUndistortRectifyMap(calib["intrinsics"], calib["dist_coeffs"], None,
                                       calib["intrinsics"], size, cv2.CV_16SC2)


def color_mask(hsv, lower, upper):
    """inRange (P1). Si HMin > HMax el rango da la vuelta por 179 -> 0 (el rojo está en los dos extremos)."""
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv, lower, upper)
    high = cv2.inRange(hsv, np.array([lower[0], lower[1], lower[2]]), np.array([179, upper[1], upper[2]]))
    low = cv2.inRange(hsv, np.array([0, lower[1], lower[2]]), np.array([upper[0], upper[1], upper[2]]))
    return cv2.bitwise_or(high, low)


def detect_markers(frame):
    """Centros y cajas de las pegatinas: HSV + inRange (P1) -> erosión/dilatación (P3) -> contornos."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = color_mask(hsv, MARKER_LOWER, MARKER_UPPER)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(cv2.erode(mask, kernel), kernel)                              # quita puntos sueltos
    mask = cv2.erode(cv2.dilate(mask, kernel, iterations=2), kernel, iterations=2)  # rellena huecos
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted([c for c in contours if cv2.contourArea(c) > MIN_AREA], key=cv2.contourArea, reverse=True)[:4]
    centers, boxes = [], []
    for c in contours:
        m = cv2.moments(c)
        centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))  # centro de masas
        boxes.append(cv2.boundingRect(c))
    return centers, boxes


def assign_markers(centers):
    """Ordena 4 centros como [hombro, cadera, rodilla, tobillo]: hombro = el más alto, tobillo = el más
    bajo, y de las otras dos la rodilla es la más cercana al tobillo (puede quedar más alta que la cadera)."""
    by_height = sorted(centers, key=lambda c: c[1])
    shoulder, ankle = by_height[0], by_height[3]
    a, b = by_height[1], by_height[2]
    if np.linalg.norm(np.array(a) - ankle) < np.linalg.norm(np.array(b) - ankle):
        a, b = b, a
    return [shoulder, a, b, ankle]


# ================================ Seguimiento ==================================================
def create_kalman(x, y):
    # Igual que en la Práctica 5D: estado (x, y, vx, vy), medida (x, y)
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.processNoiseCov = PROCESS_NOISE * np.eye(4, dtype=np.float32)
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    return kf


class MarkerTracker:
    """Un filtro de Kalman por pegatina. update() devuelve [hombro, cadera, rodilla, tobillo] o None."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.filters = None
        self.missing = [0, 0, 0, 0]

    def update(self, centers):
        if len(centers) == 4:
            # Con las 4 a la vista se identifican de nuevo en cada frame (no se arrastran errores)
            ordered = assign_markers(centers)
            if self.filters is None:
                self.filters = [create_kalman(*c) for c in ordered]
            for kf, c in zip(self.filters, ordered):
                kf.predict()
                kf.correct(np.array([[c[0]], [c[1]]], np.float32))
            self.missing = [0, 0, 0, 0]
        elif self.filters is not None:
            # Falta alguna: cada Kalman predice y se asocia con la detección más cercana a su predicción
            used = set()
            for j, kf in enumerate(self.filters):
                pred = kf.predict()[:2, 0]
                dists = [np.linalg.norm(np.array(c) - pred) if i not in used else np.inf
                         for i, c in enumerate(centers)]
                if len(dists) > 0 and min(dists) < MAX_DIST:
                    i = int(np.argmin(dists))
                    used.add(i)
                    kf.correct(np.array([[centers[i][0]], [centers[i][1]]], np.float32))
                    self.missing[j] = 0
                else:
                    self.missing[j] += 1
            if max(self.missing) > LOST_FRAMES:
                self.reset()
        if self.filters is None:
            return None
        return [np.array(kf.statePost[:2, 0]) for kf in self.filters]


# ================================ Ángulos ======================================================
def angle(a, b, c):
    """Ángulo interior en b (grados) formado por los puntos a-b-c."""
    ba, bc = np.array(a) - np.array(b), np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def wrap(a):
    """Lleva un ángulo (grados) a [-180, 180)."""
    return (a + 180) % 360 - 180


def range_color(value, ranges):
    for lo, hi, color in ranges:
        if lo <= value <= hi:
            return color
    return ui.RED


# ================================ Fase de la pedalada ============================================
class PedalPhase:
    """Fase de la pedalada: 0 = biela delante, 90 = abajo (PMI), -90 = arriba (PMS).
    Es la dirección del tobillo vista desde el centro de su trayectoria (la media de sus últimas
    posiciones). Ese centro no es el eje del pedalier, pero el tobillo gira igual que el pedal.
    Cada vez que el tobillo pasa por arriba se cierra una pedalada y se devuelven sus medidas."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.history = []      # (t, posición del tobillo)
        self.samples = []      # (fase, ángulos) de la pedalada en curso
        self.center, self.radius = None, 0   # centro y radio medio de la trayectoria del tobillo
        self.phase, self.rpm = None, None
        self.prev, self.last_top = None, None

    def update(self, t, ankle, forward, values):
        self.history = [(ht, p) for ht, p in self.history if t - ht < ANKLE_HISTORY] + [(t, ankle)]
        pts = np.array([p for _, p in self.history])
        if len(pts) < 10 or np.ptp(pts[:, 0]) < MIN_ANKLE_PX or np.ptp(pts[:, 1]) < MIN_ANKLE_PX:
            self.center, self.phase, self.prev = None, None, None   # no se está pedaleando
            return None
        self.center = pts.mean(axis=0)
        self.radius = np.linalg.norm(pts - self.center, axis=1).mean()
        d = ankle - self.center
        self.phase = np.degrees(np.arctan2(d[1], d[0] * forward))
        self.samples.append((self.phase, values))

        stroke = None
        top = wrap(self.phase + 90)   # cambia de signo al pasar por arriba
        if self.prev is not None and self.prev * top < 0 and abs(self.prev) < 90 and abs(top) < 90:
            if self.last_top is not None:
                stroke = self._close(t - self.last_top)
            self.last_top = t
            self.samples = [(self.phase, values)]
        self.prev = top
        return stroke

    def _close(self, duration):
        if not MIN_REV <= duration <= MAX_REV or len(self.samples) < 5:
            return None
        self.rpm = 60 / duration
        bottom = [v["knee"] for ph, v in self.samples if abs(wrap(ph - 90)) < 60]
        front = min(self.samples, key=lambda s: abs(wrap(s[0])))
        return dict(
            knee=max(bottom) if bottom else None,                             # máxima extensión (PMI)
            shin=front[1]["shin"] if abs(wrap(front[0])) < 30 else None,      # biela horizontal
            torso=float(np.mean([v["torso"] for _, v in self.samples])),
        )


# ================================ Sesión de fitting ============================================
class FitSession:
    def __init__(self):
        self.reset()

    def reset(self):
        self.current = 0
        self.values = []
        self.results = [None] * len(TESTS)

    @property
    def done(self):
        return self.current >= len(TESTS)

    def add(self, stroke):
        if self.done or stroke[TESTS[self.current]["key"]] is None:
            return
        test = TESTS[self.current]
        self.values.append(stroke[test["key"]])
        if len(self.values) == STROKES_PER_TEST:
            mean, std = float(np.mean(self.values)), float(np.std(self.values))
            lo, hi, _ = test["ranges"][0]
            advice = "Correcto" if lo <= mean <= hi else (test["low"] if mean < lo else test["high"])
            self.results[self.current] = dict(mean=mean, std=std, color=range_color(mean, test["ranges"]),
                                              advice=advice)
            self.current += 1
            self.values = []


# ================================ Programa =====================================================
class BikeFit:
    """Une detección, seguimiento, fase de la pedalada, sesión y dibujo."""

    def __init__(self):
        self.tracker = MarkerTracker()
        self.pedaling = PedalPhase()
        self.session = FitSession()
        self.last_stroke = None

    def reset_tracking(self):
        self.tracker.reset()
        self.pedaling.reset()

    def reset_session(self):
        self.session.reset()
        self.last_stroke = None

    def process(self, frame, fps, t=None):
        t = time.perf_counter() if t is None else t
        centers, boxes = detect_markers(frame)
        points = self.tracker.update(centers)
        overlay = frame.copy()

        joints = None
        if points is None:
            self.pedaling.reset()
        else:
            shoulder, hip, knee, ankle = points
            forward = 1.0 if shoulder[0] >= hip[0] else -1.0           # hacia el manillar
            front = hip + np.array([forward * 105, 0])                  # horizontal desde la cadera
            below = knee + np.array([0, 120])                           # vertical desde la rodilla
            values = dict(knee=angle(hip, knee, ankle), hip=angle(shoulder, hip, knee),
                          torso=angle(shoulder, hip, front),
                          shin=np.degrees(np.arctan2((knee[0] - ankle[0]) * forward, ankle[1] - knee[1])))
            stroke = self.pedaling.update(t, ankle, forward, values)
            if stroke is not None:
                self.last_stroke = stroke
                self.session.add(stroke)
            joints = (points, front, below, values, forward)
            self._draw_body_fill(overlay, joints)

        self._draw_panels_fill(overlay, frame.shape)
        ui.blend(overlay, frame)

        for x, y, w, h in boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), ui.GREEN if points is not None else ui.ORANGE, 1, ui.AA)
        if joints is not None:
            self._draw_body(frame, joints)
        self._draw_hud(frame, fps)
        self._draw_session(frame)
        self._draw_message(frame, points, len(centers))

    # ---- Cuerpo: esqueleto, trayectoria del tobillo y arcos ----------------------------------
    def _stroke_color(self, key, ranges):
        """Rodilla y tibia solo se valoran en un punto de la pedalada (PMI y biela horizontal): el color
        es el de la medida de la última pedalada, no el del ángulo instantáneo."""
        if self.last_stroke is None or self.last_stroke[key] is None:
            return ui.WHITE
        return range_color(self.last_stroke[key], ranges)

    def _arcs(self, joints):
        (shoulder, hip, knee, ankle), front, below, v, _ = joints
        arcs = [(knee, hip, ankle, v["knee"], self._stroke_color("knee", KNEE_RANGES), 45),
                (hip, shoulder, knee, v["hip"], ui.WHITE, 135),
                (hip, shoulder, front, v["torso"], range_color(v["torso"], TORSO_RANGES), 70)]
        if not self.session.done and TESTS[self.session.current]["key"] == "shin":
            arcs.append((knee, below, ankle, abs(v["shin"]), self._stroke_color("shin", SHIN_RANGES), 75))
        return arcs

    def _draw_body_fill(self, overlay, joints):
        for vertex, a, b, _, color, radius in self._arcs(joints):
            if color != ui.WHITE:               # los ángulos sin valoración solo llevan el borde
                ui.arc_fill(overlay, vertex, a, b, color, radius)
        if self.pedaling.center is not None:
            c = tuple(int(x) for x in self.pedaling.center)
            cv2.circle(overlay, c, int(self.pedaling.radius), ui.DARK, 6, ui.AA)

    def _draw_body(self, frame, joints):
        points, front, below, _, forward = joints
        shoulder, hip, knee, ankle = points
        # Trayectoria del tobillo, su centro y las marcas del PMI y de la biela delante
        if self.pedaling.center is not None:
            c, r = self.pedaling.center, self.pedaling.radius
            cv2.circle(frame, tuple(int(x) for x in c), int(r), ui.GRAY, 1, ui.AA)
            cv2.circle(frame, tuple(int(x) for x in c), 4, ui.GRAY, -1, ui.AA)
            for ph in (90, 0):
                p = c + r * np.array([np.cos(np.radians(ph)) * forward, np.sin(np.radians(ph))])
                cv2.circle(frame, tuple(int(x) for x in p), 5, ui.ACCENT, -1, ui.AA)
        # Referencias: horizontal del torso y plomada de la rodilla (solo en el test de retroceso)
        ui.dashed_line(frame, hip, front, ui.WHITE)
        if not self.session.done and TESTS[self.session.current]["key"] == "shin":
            ui.dashed_line(frame, knee, below, ui.WHITE)
        # Segmentos y articulaciones
        pts = [tuple(int(x) for x in p) for p in points]
        for p, q in zip(pts, pts[1:]):
            cv2.line(frame, p, q, ui.DARK, 6, ui.AA)
            cv2.line(frame, p, q, ui.WHITE, 2, ui.AA)
        for p in pts:
            cv2.circle(frame, p, 8, ui.DARK, -1, ui.AA)
            cv2.circle(frame, p, 5, ui.WHITE, -1, ui.AA)
        for vertex, a, b, value, color, radius in self._arcs(joints):
            ui.arc_label(frame, vertex, a, b, value, color, radius)

    # ---- Paneles -----------------------------------------------------------------------------
    PANEL_W, CARD_H, GAP, MARGIN = 400, 104, 8, 20

    def _panel_x(self, shape):
        return shape[1] - self.PANEL_W - self.MARGIN

    def _draw_panels_fill(self, overlay, shape):
        x0, m = self._panel_x(shape), self.MARGIN
        ui.panel(overlay, x0, m, x0 + self.PANEL_W, m + 44)                       # título
        for i in range(len(TESTS)):
            y = m + 52 + i * (self.CARD_H + self.GAP)
            ui.panel(overlay, x0, y, x0 + self.PANEL_W, y + self.CARD_H)          # tarjetas
        ui.panel(overlay, m, m, m + 230, m + 80)                                   # FPS y cadencia

    def _draw_hud(self, frame, fps):
        m = self.MARGIN
        ui.text(frame, "FPS", (m + 16, m + 32), 0.5, ui.GRAY)
        ui.text(frame, f"{fps:4.1f}", (m + 16, m + 66), 1.0, ui.WHITE)
        ui.text(frame, "CADENCIA", (m + 112, m + 32), 0.5, ui.GRAY)
        rpm = "--" if self.pedaling.rpm is None or self.pedaling.center is None else f"{self.pedaling.rpm:.0f}"
        w = ui.text_size(rpm, 1.0)[0]
        ui.text(frame, rpm, (m + 112, m + 66), 1.0, ui.WHITE)
        ui.text(frame, "rpm", (m + 120 + w, m + 66), 0.5, ui.GRAY)

    def _draw_session(self, frame):
        x0, m = self._panel_x(frame.shape), self.MARGIN
        ui.text(frame, "BIKE FIT", (x0 + 16, m + 30), 0.75, ui.WHITE)
        ui.text(frame, "Sesion guiada - perfil carretera", (x0 + 140, m + 29), 0.45, ui.GRAY)
        for i, test in enumerate(TESTS):
            y = m + 52 + i * (self.CARD_H + self.GAP)
            result = self.session.results[i]
            measuring = i == self.session.current
            color = result["color"] if result else (ui.ACCENT if measuring else (90, 90, 90))
            cv2.rectangle(frame, (x0, y), (x0 + 5, y + self.CARD_H), color, -1)   # franja de estado

            # Número del test y título con el objetivo
            cv2.circle(frame, (x0 + 32, y + 30), 15, color, -1, ui.AA)
            n = str(i + 1)
            nw, nh = ui.text_size(n, 0.6)
            ui.text(frame, n, (x0 + 32 - nw / 2, y + 30 + nh / 2), 0.6, ui.DARK)
            ui.text(frame, test["title"], (x0 + 58, y + 37), 0.55, ui.WHITE)
            lo, hi, _ = test["ranges"][0]
            goal = f"obj. {lo}-{hi}"
            gw = ui.text_size(goal, 0.42)[0]
            ui.degrees_text(frame, goal, (x0 + self.PANEL_W - gw - 26, y + 36), 0.42, ui.GRAY)

            if result:
                vw = ui.degrees_text(frame, f"{result['mean']:.0f}", (x0 + 58, y + 72), 0.9, color)
                ui.text(frame, f"+/- {result['std']:.1f}", (x0 + 66 + vw, y + 72), 0.45, ui.GRAY)
                ui.text(frame, result["advice"], (x0 + 58, y + 95), 0.52, color)
            elif measuring:
                k = len(self.session.values)
                ui.text(frame, f"Midiendo...  {k}/{STROKES_PER_TEST} pedaladas", (x0 + 58, y + 66), 0.5, ui.ACCENT)
                ui.progress_bar(frame, x0 + 58, y + 80, self.PANEL_W - 84, 8, k / STROKES_PER_TEST, ui.ACCENT)
            else:
                ui.text(frame, "Pendiente", (x0 + 58, y + 70), 0.5, (110, 110, 110))

    def _draw_message(self, frame, points, n_detected):
        """Mensaje central inferior con lo que tiene que hacer el ciclista."""
        if points is None:
            msg, color = f"Buscando pegatinas  {n_detected}/4", ui.ORANGE
        elif self.pedaling.center is None:
            msg, color = "Pedalea a ritmo suave para empezar", ui.WHITE
        elif self.session.done:
            msg, color = "Sesion completada   [R] repetir   [S] guardar captura", ui.GREEN
        else:
            msg, color = f"Test {self.session.current + 1}: {TESTS[self.session.current]['title'].lower()}", ui.ACCENT
        w, h = ui.text_size(msg, 0.7)
        cx, y = frame.shape[1] // 2, frame.shape[0] - 30
        cv2.rectangle(frame, (cx - w // 2 - 18, y - h - 16), (cx + w // 2 + 18, y + 14), ui.DARK, -1)
        ui.text(frame, msg, (cx - w // 2, y), 0.7, color)


if __name__ == "__main__":
    bikefit = BikeFit()
    fps_counter = FPSCounter()
    with Camera(0, 1280, 720) as cam:
        map1, map2 = load_undistort_maps((cam.width, cam.height))
        while True:
            frame = cam.read()
            if frame is None:
                break
            frame = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)
            bikefit.process(frame, fps_counter.tick())
            cv2.imshow('Biomecanica', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('i'):
                bikefit.reset_tracking()
            if key == ord('r'):
                bikefit.reset_session()
            if key == ord('s'):
                path = os.path.join(RESULTS_DIR, time.strftime("bikefit_%Y%m%d_%H%M%S.jpg"))
                save_image(path, frame)
                print("Captura guardada en", path)
    cv2.destroyAllWindows()
