"""Genera las figuras del informe en informe/figures/.

Ejecuta src/calibration.py para reutilizar sus variables (imágenes, esquinas, resultados).
"""
import os
import runpy
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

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
small = [cv2.resize(imgs_copy[i], (640, 360)) for i in idx]
for img, i in zip(small, idx):
    cv2.putText(img, os.path.basename(imgs_path[i]), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
save_jpg("calib_detections.jpg", np.vstack([np.hstack(small[:2]), np.hstack(small[2:])]))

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

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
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
axes[1].set_xticklabels([n.replace("calib_", "") for n in valid_names], fontsize=8)
axes[1].set_xlabel("Imagen (calib_XX)")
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
save_jpg("calib_undistorted.jpg",
         np.vstack([np.hstack([cv2.resize(a, (640, 360)), cv2.resize(b, (640, 360))]) for a, b in pairs]))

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
SWEEP_GESTURE = 5                                        # gesto sobre el que se varían los parámetros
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

# 7. Figuras con las fotos de los gestos (gesto_0, 1, 2, 3 y 5 en data/security)
photos = {k: cv2.imread(os.path.join(SEC_DIR, f"gesto_{k}.jpg")) for k in (0, 1, 2, 3, 5)}
if all(p is not None for p in photos.values()):
    rois = {k: p[ry0:ry1, rx0:rx1] for k, p in photos.items()}

    # 7a. Rango HSV: se varía VMin (arriba) y HMax (abajo) con el resto fijo, sobre la mano abierta
    fig, axes = plt.subplots(2, 4, figsize=(4.39, 2.63))   # tamaño real en el informe (0.68 del ancho)
    for ax, v in zip(axes[0], (0, 60, int(lower[2]), 200)):
        lo = lower.copy()
        lo[2] = v
        mask = ft.skin_mask(rois[5], lo, upper)
        show(ax, mask, f"VMin {v}\n{label(ft.count_fingers(mask)[0])}", chosen=v == lower[2])
    for ax, h in zip(axes[1], (15, 25, int(upper[0]), 90)):
        up = upper.copy()
        up[0] = h
        mask = ft.skin_mask(rois[5], lower, up)
        show(ax, mask, f"HMax {h}\n{label(ft.count_fingers(mask)[0])}", chosen=h == upper[0])
    plt.tight_layout(pad=0.3, w_pad=0.2)
    plt.savefig(os.path.join(FIG_DIR, "sec_hsv.png"), dpi=300)
    plt.close()

    # 7b. Conteo (tamaño real: ancho de página). Fila 1: secuencia de transformaciones de la mano abierta y el
    # resto de gestos. Fila 2: se varía MIN_DEPTH y MAX_ANGLE con el resto fijo, sobre la mano abierta.
    fig, axes = plt.subplots(2, 8, figsize=(6.46, 2.2))
    roi = rois[SWEEP_GESTURE]
    in_range = cv2.inRange(cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2HSV), lower, upper)
    mask = ft.skin_mask(roi, lower, upper)
    n, cnt, valleys = ft.count_fingers(mask)
    show(axes[0, 0], roi, "Recuadro\n(ROI)")
    show(axes[0, 1], in_range, "Suavizado,\nHSV e inRange")
    show(axes[0, 2], mask, "Erosión y\ndilatación")
    show(axes[0, 3], hand_overlay(roi, cnt, valleys), f"Contorno y valles\n{label(n)}")
    for ax, k in zip(axes[0, 4:], [k for k in (0, 1, 2, 3, 5) if k != SWEEP_GESTURE]):
        n, cnt, valleys = ft.count_fingers(ft.skin_mask(rois[k], lower, upper))
        show(ax, hand_overlay(rois[k], cnt, valleys), f"Gesto {k}\n{label(n)}")
    for ax, d in zip(axes[1, :4], (5, ft.MIN_DEPTH, 60, 120)):
        n, cnt, valleys = count_with(roi, MIN_DEPTH=d)
        show(ax, hand_overlay(roi, cnt, valleys), f"MIN_DEPTH {d}\n{label(n)}", chosen=d == ft.MIN_DEPTH)
    for ax, a in zip(axes[1, 4:], (45, ft.MAX_ANGLE, 120, 160)):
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
else:
    print("\nFaltan fotos en data/security (gesto_0, 1, 2, 3 y 5): pulsa 's' en fingers_test.py con cada gesto.")
