import cv2
from typing import List
import numpy as np
import copy
import os
import glob

# Rutas relativas a la carpeta del proyecto (funciona se ejecute desde donde se ejecute)
PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data", "calibration")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results", "calibration")

pattern_size = (7, 7)  # esquinas interiores (columnas, filas)
square_size = 23       # lado de una casilla en mm (medir el tablero impreso)


def load_images(filenames: List) -> List:
    return [cv2.imread(filename) for filename in filenames]


def write_image(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)


def get_chessboard_points(chessboard_shape, dx, dy):
    cols, rows = chessboard_shape
    return np.array(
        [[i * dx, j * dy, 0] for i in range(rows) for j in range(cols)],
        dtype=np.float32
    )


if __name__ == "__main__":
    # 1. Carga de imágenes
    imgs_path = sorted(glob.glob(os.path.join(DATA_DIR, "*.jpg")))
    print(f"{len(imgs_path)} imágenes encontradas")
    imgs = load_images(imgs_path)

    # 2. Detección de esquinas y refinamiento
    corners = [cv2.findChessboardCorners(img, pattern_size) for img in imgs]
    corners_copy = copy.deepcopy(corners)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    imgs_gray = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in imgs]
    corners_refined = [
        cv2.cornerSubPix(gray, cor[1], (5, 5), (-1, -1), criteria) if cor[0] else []
        for gray, cor in zip(imgs_gray, corners_copy)]

    print(f"{sum(cor[0] for cor in corners)}/{len(corners)} detecciones correctas")
    print("Sin detección:", [os.path.basename(p) for p, cor in zip(imgs_path, corners) if not cor[0]])

    # 3. Comprobación: dibujamos las esquinas y guardamos las imágenes
    imgs_copy = copy.deepcopy(imgs)
    imgs_copy = [
        cv2.drawChessboardCorners(img, pattern_size, cor_ref, cor[0]) if cor[0] else img
        for img, cor_ref, cor in zip(imgs_copy, corners_refined, corners)]
    for path, img in zip(imgs_path, imgs_copy):
        write_image(img, os.path.join(RESULTS_DIR, os.path.basename(path)))

    # 4. Puntos 3D del patrón (solo para imágenes con detección correcta)
    valid_corners = [cor for cor in corners_refined if len(cor) > 0]
    chessboard_points = [get_chessboard_points(pattern_size, square_size, square_size) for _ in valid_corners]
    valid_corners = np.asarray(valid_corners, dtype=np.float32)

    # 5. Calibración
    rms, intrinsics, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        chessboard_points,
        valid_corners,
        imgs_gray[0].shape[::-1],
        None,
        None
    )
    extrinsics = list(map(lambda rvec, tvec: np.hstack((cv2.Rodrigues(rvec)[0], tvec)), rvecs, tvecs))

    print("Intrinsics:\n", intrinsics)
    print("Distortion coefficients:\n", dist_coeffs)
    print("Root mean squared reprojection error:\n", rms)

    # 6. Guardamos los parámetros para que el sistema los cargue al arrancar
    np.savez(os.path.join(PROJECT_DIR, "data", "calibration.npz"),
             intrinsics=intrinsics, dist_coeffs=dist_coeffs, rms=rms)
