"""Genera las figuras del informe en informe/figures/.

Ejecuta src/calibration.py para reutilizar sus variables (imágenes, esquinas, resultados).
"""
import os
import runpy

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


# 1. Esquinas detectadas en cuatro imágenes variadas (frente, inclinada, borde, lejos)
idx = [0, 11, 5, 16]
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
axes[0].legend(handles=axes[0].get_lines() + ax_f.get_lines(), loc="lower right")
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

# 5. Corrección de la distorsión (mapas una vez + remap)
map1, map2 = cv2.initUndistortRectifyMap(intrinsics, dist_coeffs, None, intrinsics, size, cv2.CV_16SC2)
undistorted = cv2.remap(imgs[0], map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
save_jpg("calib_undistorted.jpg", np.hstack([cv2.resize(imgs[0], (640, 360)), cv2.resize(undistorted, (640, 360))]))

# Valores para el informe
np.set_printoptions(suppress=True, precision=4)
print("\n===== Valores para el informe =====")
print("Detecciones:", len(valid_corners), "/", len(imgs))
print("Sin detección:", [os.path.basename(p) for p, cor in zip(imgs_path, corners) if not cor[0]])
print("Pareto:", [f"{n}:{e:.3f}/{f:.0f}" for n, e, f in zip(numbers_of_images, calibration_errors, focals)])
print("Error por imagen:", [f"{n}:{e:.2f}" for n, e in zip(valid_names, per_image)])
print("Imágenes con error > 2 px:", [valid_names[i] for i in range(len(per_image)) if i not in keep])
print(f"Sin ellas ({len(keep)} imágenes): RMS = {rms_k:.3f}\nK =\n{K_k}\ndist = {d_k.ravel()}")
