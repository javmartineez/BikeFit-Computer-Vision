"""Genera las figuras del informe en informe/figures/.

Ejecuta src/calibration.py para reutilizar sus variables (imágenes, esquinas, resultados).
"""
import os
import runpy
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

cal = runpy.run_path(os.path.join(HERE, "..", "src", "calibration.py"), run_name="__main__")
imgs, imgs_copy, corners = cal["imgs"], cal["imgs_copy"], cal["corners"]
imgs_path = cal["imgs_path"]
chessboard_points, valid_corners = cal["chessboard_points"], cal["valid_corners"]
intrinsics, dist_coeffs = cal["intrinsics"], cal["dist_coeffs"]
rvecs, tvecs = cal["rvecs"], cal["tvecs"]
size = cal["imgs_gray"][0].shape[::-1]
valid_names = [os.path.splitext(os.path.basename(p))[0] for p, cor in zip(imgs_path, corners) if cor[0]]


def save_jpg(name, img):
    cv2.imwrite(os.path.join(FIG_DIR, name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


# 1. Esquinas detectadas en cuatro imágenes variadas (frente, girada, muy inclinada, borde)
idx = [10, 17, 14, 20]   # calib_34, calib_41, calib_38, calib_44
sep = np.full((360, 12, 3), 255, np.uint8)
small = [cv2.resize(imgs_copy[i], (640, 360)) for i in idx]
save_jpg("calib_detections.jpg", np.hstack([small[0], sep, small[1], sep, small[2], sep, small[3]]))

# 2. Error de cada imagen (proyectando los puntos 3D con los parámetros obtenidos)
per_image = []
for pts3d, pts2d, rvec, tvec in zip(chessboard_points, valid_corners, rvecs, tvecs):
    proj, _ = cv2.projectPoints(pts3d, rvec, tvec, intrinsics, dist_coeffs)
    per_image.append(np.sqrt(np.mean(np.sum((proj - pts2d) ** 2, axis=2))))
per_image = np.array(per_image)

# 3. Pareto: error frente al número de imágenes (como en la Práctica 2)
numbers_of_images, calibration_errors, focals = [], [], []
for n in range(3, len(valid_corners) + 1):
    rms_n, K_n = cv2.calibrateCamera(chessboard_points[:n], valid_corners[:n], size, None, None)[:2]
    numbers_of_images.append(n)
    calibration_errors.append(rms_n)
    focals.append(K_n[0, 0])

fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
axes[0].plot(numbers_of_images, calibration_errors, marker="o", label="RMS")
axes[0].set_xlabel("Número de imágenes")
axes[0].set_ylabel("Error RMS (px)")
axes[0].set_title("Error y focal frente al número de imágenes")
axes[0].grid()
ax_f = axes[0].twinx()
ax_f.plot(numbers_of_images, focals, marker="s", color="tab:orange", label="$f_x$")
ax_f.set_ylabel("$f_x$ (px)")
axes[0].legend(handles=axes[0].get_lines() + ax_f.get_lines(), loc="upper right")
axes[1].bar(range(len(per_image)), per_image, color=["tab:red" if e > 2 else "tab:blue" for e in per_image])
axes[1].axhline(2, color="gray", linestyle="--")
axes[1].set_xticks(range(len(per_image)))
axes[1].set_xticklabels(range(1, len(per_image) + 1), fontsize=7)
axes[1].set_xlabel("Imagen")
axes[1].set_ylabel("Error RMS (px)")
axes[1].set_title("Error de cada imagen")
axes[1].grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "calib_pareto.png"), dpi=150)
plt.close()

# 4. Calibración sin las imágenes con error > 2 px (folio curvado)
keep = [i for i, e in enumerate(per_image) if e <= 2]
rms_k, K_k, d_k, _, _ = cv2.calibrateCamera([chessboard_points[i] for i in keep], valid_corners[keep], size, None, None)

# 5. Corrección de la distorsión (mapas una vez + remap), sobre una foto y sobre una cuadrícula recta
map1, map2 = cv2.initUndistortRectifyMap(intrinsics, dist_coeffs, None, intrinsics, size, cv2.CV_16SC2)
grid = np.full((size[1], size[0], 3), 255, np.uint8)
for x in range(0, size[0] + 1, 80):
    cv2.line(grid, (x, 0), (x, size[1]), (0, 0, 0), 3)
for y in range(0, size[1] + 1, 80):
    cv2.line(grid, (0, y), (size[0], y), (0, 0, 0), 3)
pairs = [(img, cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
         for img in (imgs[20], grid)]
(a, b), (c, d) = [[cv2.resize(x, (640, 360)) for x in pair] for pair in pairs]
save_jpg("calib_undistorted.jpg", np.hstack([a, sep, b, sep, c, sep, d]))

# Valores para el informe
np.set_printoptions(suppress=True, precision=4)
print("\n===== Valores para el informe =====")
print("Detecciones:", len(valid_corners), "/", len(imgs))
print("Sin detección:", [os.path.basename(p) for p, cor in zip(imgs_path, corners) if not cor[0]])
print("Pareto:", [f"{n}:{e:.3f}/{f:.0f}" for n, e, f in zip(numbers_of_images, calibration_errors, focals)])
print("Error por imagen:", [f"{n}:{e:.2f}" for n, e in zip(valid_names, per_image)])
print("Imágenes con error > 2 px:", [valid_names[i] for i in range(len(per_image)) if i not in keep])
print(f"Sin ellas ({len(keep)} imágenes): RMS = {rms_k:.3f}\nK =\n{K_k}\ndist = {d_k.ravel()}")


# =============================== Sistema de seguridad ===============================
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import fingers_test as ft  # noqa: E402

SEC_DIR = os.path.join(HERE, "..", "data", "security")   # fotos guardadas con 's' en fingers_test.py
DEMO_VIDEO = os.path.join(HERE, "..", "Video Project.mp4")
SWEEP_GESTURE = 4                                        # gesto sobre el que se varían MIN_DEPTH y MAX_ANGLE
lower, upper = ft.load_skin_range()
rx0, ry0, rx1, ry1 = ft.ROI


def label(n):
    return "sin mano" if n < 0 else "puño" if n == 0 else f"{n} dedo" + ("s" if n > 1 else "")


def hand_overlay(roi, cnt, valleys):
    """Contorno (azul), envolvente (amarillo) y valles (rojo), como en fingers_test.py."""
    out = roi.copy()
    if cnt is not None:
        cv2.drawContours(out, [cnt], -1, (255, 0, 0), 2)
        cv2.drawContours(out, [cv2.convexHull(cnt)], -1, (0, 255, 255), 2)
        for p in valleys:
            cv2.circle(out, p, 8, (0, 0, 255), -1)
    return out


def show(ax, img, title, chosen=False):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img, cmap="gray")
    ax.set_title(title, fontsize=6.2, fontweight="bold" if chosen else "normal", pad=2)
    ax.axis("off")


def count_with(roi, **params):
    """count_fingers con algunos parámetros cambiados; el resto, los del sistema."""
    saved = {k: getattr(ft, k) for k in params}
    for k, v in params.items():
        setattr(ft, k, v)
    result = ft.count_fingers(ft.skin_mask(roi, lower, upper))
    for k, v in saved.items():
        setattr(ft, k, v)
    return result


# 6. Interfaz del desbloqueo, sacada del vídeo de la demo
if os.path.exists(DEMO_VIDEO):
    cap = cv2.VideoCapture(DEMO_VIDEO)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    panels = []
    for t in (7.5, 4.0, 8.0):   # registrando el 3 (barra de progreso), ERROR tras 3-2-1, DESBLOQUEADO tras 1-2-3
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * video_fps))
        ok, f = cap.read()
        panels.append(cv2.resize(f[14:1066], (640, 351)))   # sin la franja negra de la grabación
    sep = np.full((351, 8, 3), 255, np.uint8)
    save_jpg("sec_interfaz.jpg", np.hstack([panels[0], sep, panels[1], sep, panels[2]]))

# 7. Figuras con las fotos de los gestos (gesto_0 a gesto_5 en data/security)
photos = {k: cv2.imread(os.path.join(SEC_DIR, f"gesto_{k}.jpg")) for k in (0, 1, 2, 3, 4, 5)}
if all(p is not None for p in photos.values()):
    rois = {k: p[ry0:ry1, rx0:rx1] for k, p in photos.items()}

    # 7. Conteo (tamaño real: ancho de página). Fila 1: máscara de la mano abierta variando SMin con el resto
    # fijo, y conteo del resto de la contraseña (3, 2, 1) y del puño. Fila 2: se varía MIN_DEPTH y MAX_ANGLE
    # con el resto fijo, sobre el 4. (La secuencia de transformaciones del 4 va en secuencia.jpg, más abajo.)
    fig, axes = plt.subplots(2, 8, figsize=(6.46, 2.2))
    roi = rois[SWEEP_GESTURE]
    for ax, s in zip(axes[0, :4], (20, int(lower[1]), 85, 100)):
        lo = lower.copy()
        lo[1] = s
        mask = ft.skin_mask(rois[5], lo, upper)
        show(ax, mask, f"SMin {s}\n{label(ft.count_fingers(mask)[0])}", chosen=s == lower[1])
    for ax, k in zip(axes[0, 4:], (3, 2, 1, 0)):
        n, cnt, valleys = ft.count_fingers(ft.skin_mask(rois[k], lower, upper))
        show(ax, hand_overlay(rois[k], cnt, valleys), f"Gesto {k}\n{label(n)}")
    for ax, d in zip(axes[1, :4], (10, ft.MIN_DEPTH, 130, 150)):
        n, cnt, valleys = count_with(roi, MIN_DEPTH=d)
        show(ax, hand_overlay(roi, cnt, valleys), f"MIN_DEPTH {d}\n{label(n)}", chosen=d == ft.MIN_DEPTH)
    for ax, a in zip(axes[1, 4:], (45, 60, ft.MAX_ANGLE, 100)):
        n, cnt, valleys = count_with(roi, MAX_ANGLE=a)
        show(ax, hand_overlay(roi, cnt, valleys), f"MAX_ANGLE {a}°\n{label(n)}", chosen=a == ft.MAX_ANGLE)
    plt.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
    plt.savefig(os.path.join(FIG_DIR, "sec_conteo.jpg"), dpi=250, pil_kwargs={"quality": 90})
    plt.close()

    # Números para el texto: área de la mano, solidez y huecos (profundidad, ángulo) de cada gesto
    print("\n===== Seguridad =====")
    print("Rango de la piel:", lower, upper)
    for k, r in rois.items():
        m = ft.skin_mask(r, lower, upper)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas = sorted([cv2.contourArea(c) for c in contours], reverse=True)
        c = max(contours, key=cv2.contourArea)
        solidity = cv2.contourArea(c) / cv2.contourArea(cv2.convexHull(c))
        defects = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False))
        holes = []
        for s, e, f, d in (defects[:, 0] if defects is not None else []):
            a_, b_, c_ = (np.linalg.norm(c[e][0] - c[s][0]), np.linalg.norm(c[f][0] - c[s][0]),
                          np.linalg.norm(c[f][0] - c[e][0]))
            ang = np.degrees(np.arccos((b_ ** 2 + c_ ** 2 - a_ ** 2) / (2 * b_ * c_ + 1e-6)))
            if d / 256 > 5:
                holes.append(f"{d / 256:.0f}px/{ang:.0f}°")
        print(f"gesto {k}: detecta {label(ft.count_fingers(m)[0])}, área {areas[0]:.0f} px "
              f"(siguiente mancha {areas[1] if len(areas) > 1 else 0:.0f}), solidez {solidity:.2f}, huecos > 5 px: {holes}")
    t0 = time.perf_counter()
    for _ in range(200):
        ft.count_fingers(ft.skin_mask(rois[SWEEP_GESTURE], lower, upper))
    print(f"Tiempo por frame del recuadro (skin_mask + count_fingers): {(time.perf_counter() - t0) / 200 * 1000:.1f} ms")
else:
    print("\nFaltan fotos en data/security (gesto_0 a gesto_5): pulsa 's' en fingers_test.py con cada gesto.")


# =============================== Tracker y bike-fit ===============================
import biomechanics as bm  # noqa: E402

# Grabación de pantalla de markers_test.py pedaleando despacio (01/12; ventana de 1596x896 -> 1280x720).
# En algunos tramos markers_test.py dibujaba su propio esqueleto (puntos magenta puros) encima de las
# pegatinas: solo se usan los frames sin esos puntos.
TRACK_VIDEO = os.path.join(HERE, "..", "data", "tracking", "pedaleo_markers_test.mp4")
TRACK_FRAME = 588            # frame de la secuencia de transformaciones (19.6 s): el brillo parte la pegatina
                             # de la cadera y no tiene encima el recuadro de markers_test.py
SEGMENT = (16.1, 23.2)       # s: tres vueltas seguidas sin dibujos encima de las pegatinas
NAMES = ["hombro", "cadera", "rodilla", "tobillo"]
STICKER_ZONES = [(500, 110, 580, 200), (720, 250, 810, 350), (530, 340, 780, 720)]  # hombro, cadera, pierna


def track_frames():
    """Devuelve (índice, frame de 1280x720, limpio) de cada frame de la grabación."""
    cap = cv2.VideoCapture(TRACK_VIDEO)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (1280, 720))
        clean = cv2.countNonZero(cv2.inRange(f, (200, 0, 200), (255, 80, 255))) <= 60
        f[:110, :520] = 0    # textos de markers_test.py (FPS y "Buscando...")
        yield i, f, clean
        i += 1


def marker_masks(frame, lower, upper):
    """Los pasos de bm.detect_markers(): inRange, apertura y cierre."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    in_range = bm.color_mask(hsv, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.dilate(cv2.erode(in_range, kernel), kernel)
    closed = cv2.erode(cv2.dilate(opened, kernel, iterations=2), kernel, iterations=2)
    return in_range, opened, closed


def n_blobs(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return len([c for c in contours if cv2.contourArea(c) > min_area])


def kalman_predictions(points, q):
    """Predicción de un Kalman de bm.create_kalman() con ruido de proceso q antes de cada corrección."""
    saved = bm.PROCESS_NOISE
    bm.PROCESS_NOISE = q
    kf = bm.create_kalman(*points[0])
    preds = []
    for p in points[1:]:
        preds.append(kf.predict()[:2, 0].copy())
        kf.correct(np.array([[p[0]], [p[1]]], np.float32))
    bm.PROCESS_NOISE = saved
    preds = np.array(preds)
    return preds, np.linalg.norm(preds - points[1:], axis=1)


if os.path.exists(TRACK_VIDEO):
    L, U = bm.MARKER_LOWER, bm.MARKER_UPPER
    variants = {"sin morfología": None}
    for name, idx, values in (("HMin", 0, (120, 150, 160, 170)), ("SMin", 1, (20, 40, 60, 120)),
                              ("VMin", 2, (50, 100, 150, 200))):
        for v in values:
            lo = L.copy()
            lo[idx] = v
            variants[f"{name} {v}"] = lo
    min_areas = (5, 15, 30, 60, 100)
    counts = {k: [] for k in list(variants) + [f"MIN_AREA {a}" for a in min_areas]}
    poses, sample, times, intruders, sticker_areas = [], None, [], [], []
    bikefit = bm.BikeFit()
    for i, f, clean in track_frames():
        t = i / 30
        if i == TRACK_FRAME:
            sample = f.copy()
        if SEGMENT[0] < t < SEGMENT[1]:
            t0 = time.perf_counter()
            undistorted = cv2.remap(f, map1, map2, interpolation=cv2.INTER_LINEAR)   # mapas de la calibración
            t1 = time.perf_counter()
            centers, _ = bm.detect_markers(f)
            t2 = time.perf_counter()
            bikefit.process(f.copy(), 30, t)
            times.append((t1 - t0, t2 - t1, time.perf_counter() - t2))
            if len(centers) == 4:
                poses.append(bm.assign_markers(centers))
        # Barridos de parámetros: 1 de cada 2 frames limpios
        if clean and 2 < t < 32 and i % 2 == 0:
            for k, lo in variants.items():
                if lo is None:
                    counts[k].append(n_blobs(marker_masks(f, L, U)[0], bm.MIN_AREA))
                else:
                    counts[k].append(n_blobs(marker_masks(f, lo, U)[2], bm.MIN_AREA))
            closed = marker_masks(f, L, U)[2]
            for a in min_areas:
                counts[f"MIN_AREA {a}"].append(n_blobs(closed, a))
            # ¿Alguna de las 4 manchas mayores está fuera de las zonas de las pegatinas?
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest = sorted([c for c in contours if cv2.contourArea(c) > bm.MIN_AREA], key=cv2.contourArea)[-4:]
            sticker_areas += [cv2.contourArea(c) for c in largest]
            centers_4 = [(x + w / 2, y + h / 2) for x, y, w, h in map(cv2.boundingRect, largest)]
            intruders.append(any(not any(x0 < cx < x1 and y0 < cy < y1 for x0, y0, x1, y1 in STICKER_ZONES)
                                 for cx, cy in centers_4))
    poses = np.array(poses)    # (n, 4, 2): hombro, cadera, rodilla, tobillo
    ankle = poses[:, 3]

    # 8. Secuencia de transformaciones (ancho de página): la mano (el 4, dentro del recuadro) y la pegatina
    # de la cadera (zoom), cada una en todos los pasos de skin_mask()/count_fingers() y detect_markers().
    in_range, opened, closed = marker_masks(sample, L, U)
    centers, boxes = bm.detect_markers(sample)
    ordered = bm.assign_markers(centers)
    hx, hy = int(ordered[1][0]), int(ordered[1][1])
    boxed = sample.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 1)
    cv2.circle(boxed, (hx, hy), 1, (0, 0, 255), -1)
    hsv_marker = cv2.cvtColor(cv2.GaussianBlur(sample, (5, 5), 0), cv2.COLOR_BGR2HSV)
    zoom = [img[hy - 22:hy + 22, hx - 22:hx + 22] for img in (sample, hsv_marker[:, :, ::-1], in_range, closed, boxed)]
    if all(p is not None for p in photos.values()):
        roi = rois[SWEEP_GESTURE]
        hsv_hand = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = ft.skin_mask(roi, lower, upper)
        n, cnt, valleys = ft.count_fingers(mask)
        hand = [(roi, "Recuadro\n(ROI)"), (hsv_hand[:, :, ::-1], "Suavizado\ny HSV"),
                (cv2.inRange(hsv_hand, lower, upper), "inRange"), (mask, "Erosión y\ndilatación"),
                (hand_overlay(roi, cnt, valleys), "Contorno\ny valles")]
        marker = list(zip(zoom, ("Cadera\n(zoom)", "Suavizado\ny HSV", "inRange", "Apertura\ny cierre",
                                 "Centro\ny caja")))
        fig = plt.figure(figsize=(6.46, 0.98))
        gs = fig.add_gridspec(1, 11, width_ratios=[1] * 5 + [0.25] + [1] * 5, wspace=0.08)
        for j, panel in enumerate(hand + [None] + marker):   # None: hueco entre la mano y la pegatina
            if panel is not None:
                show(fig.add_subplot(gs[j]), *panel)
        plt.savefig(os.path.join(FIG_DIR, "secuencia.jpg"), dpi=300, bbox_inches="tight", pad_inches=0.02,
                    pil_kwargs={"quality": 90})
        plt.close()

    # 9. Detección y seguimiento (ancho de página): (a) pegatinas identificadas, (b) trayectoria del tobillo
    # y predicciones de Kalman, (c) error de predicción frente a Q.
    shown = sample.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(shown, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 255, 0), 2)
    for name, c in zip(NAMES, ordered):
        org = (int(c[0]) + 16, int(c[1]) + 6)
        cv2.putText(shown, name, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(shown, name, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    fig = plt.figure(figsize=(6.46, 2.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.75, 1.9], wspace=0.35)
    show(fig.add_subplot(gs[0]), shown[110:720, 400:900], "(a) Pegatinas identificadas")
    ax = fig.add_subplot(gs[1])
    pts = ankle[::2]
    preds = {q: kalman_predictions(pts, q)[0] for q in (0.03, 1.0)}
    ax.plot(pts[9:47, 0], pts[9:47, 1], ".-", color="gray", ms=3, lw=0.6, label="detección")
    ax.plot(preds[0.03][8:46, 0], preds[0.03][8:46, 1], "x", color="tab:red", ms=3, label="predicción Q=0.03")
    ax.plot(preds[1.0][8:46, 0], preds[1.0][8:46, 1], "+", color="tab:blue", ms=4, label="predicción Q=1")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title("(b) Tobillo, 36 frames/vuelta", fontsize=6.2, pad=2)
    ax.tick_params(labelsize=5)
    ax.legend(fontsize=4.8, loc="center", framealpha=0.8)
    ax = fig.add_subplot(gs[2])
    qs = (0.01, 0.03, 0.1, 0.3, 1, 3, 10)
    for k, label_k in ((2, "36 frames/vuelta"), (4, "18 frames/vuelta")):
        errs = [kalman_predictions(ankle[::k], q)[1][5:].mean() for q in qs]
        ax.semilogx(qs, errs, marker="o", ms=3, label=label_k)
        print(f"Kalman {label_k}:", {q: round(e, 1) for q, e in zip(qs, errs)})
    ax.axvline(bm.PROCESS_NOISE, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Ruido de proceso Q", fontsize=6)
    ax.set_ylabel("Error de predicción (px)", fontsize=6)
    ax.set_title("(c) Error medio del tobillo", fontsize=6.2, pad=2)
    ax.tick_params(labelsize=5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=5)
    plt.savefig(os.path.join(FIG_DIR, "track_deteccion.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close()

    print("\n===== Tracker =====")
    print("Frames limpios analizados:", len(counts["sin morfología"]), "| frames del tramo de Kalman:", len(ankle))
    for k, v in counts.items():
        v = np.array(v)
        print(f"{k}: exactamente 4 {np.mean(v == 4) * 100:.0f}%, más {np.mean(v > 4) * 100:.0f}%, "
              f"menos {np.mean(v < 4) * 100:.0f}%")
    print(f"Frames con una mancha ajena entre las 4 mayores: {np.mean(intruders) * 100:.0f}%")
    print("Área de las 4 manchas mayores (px): mín", min(sticker_areas), "mediana", np.median(sticker_areas),
          "máx", max(sticker_areas))
    print("Recorrido del tobillo (px):", np.ptp(ankle, axis=0).round(0),
          "| desplazamiento medio por frame:", np.linalg.norm(np.diff(ankle, axis=0), axis=1).mean().round(1))
    for q in (0.03, 1.0):
        for k in (2, 4):
            e = kalman_predictions(ankle[::k], q)[1][5:]
            print(f"Q={q}, 1 de cada {k} frames: error medio {e.mean():.1f} px, máximo {e.max():.1f} px")
    # 10. Esquema de la sesión guiada con posiciones reales: qué ángulo mide cada test y en qué momento
    P = poses * [1, -1]                                              # y hacia arriba para dibujar los ángulos
    forward = 1.0 if P[0, 0, 0] >= P[0, 1, 0] else -1.0
    d = P[:, 3] - P[:, 3].mean(axis=0)
    phase = np.degrees(np.arctan2(-d[:, 1], d[:, 0] * forward))     # como en Crank: 0 = delante, 90 = PMI
    bdc, front = P[np.argmin(np.abs(bm.wrap(phase - 90)))], P[np.argmin(np.abs(bm.wrap(phase)))]
    test_colors = ["tab:blue", "tab:purple", "tab:cyan"]

    def angle_wedge(ax, v, a, b, r, n):
        """Sector del ángulo a-v-b (el menor de 180°) con el número del test."""
        t1, t2 = (np.degrees(np.arctan2(p[1] - v[1], p[0] - v[0])) for p in (a, b))
        if (t2 - t1) % 360 > 180:
            t1, t2 = t2, t1
        ax.add_patch(Wedge(v, r, t1, t2, color=test_colors[n - 1], alpha=0.45, lw=0))
        mid = np.radians(t1 + ((t2 - t1) % 360) / 2)
        ax.text(*(v + (r + 24) * np.array([np.cos(mid), np.sin(mid)])), str(n), color="white", fontsize=6,
                fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.25", fc=test_colors[n - 1], ec="none"))

    fig, ax = plt.subplots(figsize=(1.7, 2.6))
    ax.plot(P[:, 3, 0], P[:, 3, 1], color="0.8", lw=0.8)             # recorrido del tobillo
    ax.plot(front[1:, 0], front[1:, 1], "-o", color=test_colors[1], lw=1, ms=2.5)
    ax.plot(bdc[:, 0], bdc[:, 1], "-o", color="black", lw=1.2, ms=2.5)
    shoulder, hip, knee, foot = bdc
    angle_wedge(ax, knee, hip, foot, 45, 1)                          # 1: rodilla en el PMI
    below = front[2] + [0, -150]
    ax.plot(*zip(front[2], below), "--", color="0.4", lw=0.7)        # plomada desde la rodilla
    angle_wedge(ax, front[2], below, front[3], 80, 2)                # 2: tibia con la vertical, biela delante
    ahead = hip + [forward * 150, 0]
    ax.plot(*zip(hip, ahead), "--", color="0.4", lw=0.7)             # horizontal desde la cadera
    angle_wedge(ax, hip, ahead, shoulder, 70, 3)                     # 3: torso con la horizontal
    ax.annotate("PMI", foot, xytext=(0, -9), textcoords="offset points", fontsize=5.5, ha="center")
    ax.annotate("biela\ndelante", front[3], xytext=(-14, 0), textcoords="offset points", fontsize=5.5,
                ha="right", va="center", color=test_colors[1])
    ax.set_aspect("equal")
    ax.axis("off")
    plt.savefig(os.path.join(FIG_DIR, "track_sesion.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close()
    print("Esquema: rodilla en el PMI", round(bm.angle(hip, knee, foot)), "°, tibia con la biela delante",
          round(bm.angle(below, front[2], front[3])), "°, torso", round(bm.angle(shoulder, hip, ahead)), "°")

    remap_ms, detect_ms, process_ms = np.mean(times[20:], axis=0) * 1000    # sin los primeros frames
    print(f"Tiempo por frame: remap {remap_ms:.1f} ms, detect_markers {detect_ms:.1f} ms, "
          f"BikeFit.process (detección, seguimiento y dibujo) {process_ms:.1f} ms")
