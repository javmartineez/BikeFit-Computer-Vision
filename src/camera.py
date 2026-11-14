"""Captura de vídeo desde la cámara y medida de la tasa de refresco (FPS).

Uso como script (vista previa en directo):
    python src/camera.py                      # cámara 0 a 1280x720
    python src/camera.py --camera 1           # otra cámara
    python src/camera.py --save-dir data/calibration   # 's' guarda el frame actual

Teclas: 's' guarda el frame (sin el texto de FPS), 'q' o ESC sale.
"""

import argparse
import platform
import time
from pathlib import Path

import cv2
import numpy as npbo


class Camera:
    """Envoltorio de cv2.VideoCapture que fija la resolución y se usa con `with`."""

    def __init__(self, index=0, width=1280, height=720):
        # En Windows, DirectShow abre la cámara más rápido y sin avisos de MSMF.
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara {index}.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # La cámara puede no admitir la resolución pedida: se guarda la real.
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self):
        """Devuelve el siguiente frame BGR, o None si la cámara deja de enviar."""
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class FPSCounter:
    """FPS suavizados con una media móvil exponencial para que el número no baile."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.fps = 0.0
        self._last = None

    def tick(self):
        """Llamar una vez por frame. Devuelve los FPS actuales."""
        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._last = now
        return self.fps


def draw_fps(frame, fps):
    """Escribe los FPS en la esquina superior izquierda, sobre un fondo oscuro legible."""
    text = f"FPS: {fps:5.1f}"
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    cv2.rectangle(frame, (10, 10), (10 + w + 12, 10 + h + base + 12), (0, 0, 0), -1)
    cv2.putText(frame, text, (16, 16 + h), font, scale, (0, 255, 0), thick, cv2.LINE_AA)
    return frame


def save_image(path, image):
    """cv2.imwrite falla con rutas no ASCII en Windows; imencode + tofile no."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"No se pudo codificar {path}.")
    buf.tofile(str(path))


def main():
    parser = argparse.ArgumentParser(description="Vista previa de la cámara con FPS.")
    parser.add_argument("--camera", type=int, default=0, help="índice de la cámara")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    # Ruta relativa a la raíz del proyecto, no a la carpeta desde la que se ejecuta.
    default_dir = Path(__file__).resolve().parent.parent / "data" / "calibration"
    parser.add_argument("--save-dir", default=str(default_dir),
                        help="carpeta donde 's' guarda los frames")
    args = parser.parse_args()

    window = "Camara - 's' guardar, 'q' salir"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    fps_counter = FPSCounter()
    save_dir = Path(args.save_dir)
    n_saved = len(list(save_dir.glob("*.jpg"))) if save_dir.exists() else 0

    with Camera(args.camera, args.width, args.height) as cam:
        print(f"Cámara {args.camera} abierta a {cam.width}x{cam.height}.")
        while True:
            frame = cam.read()
            if frame is None:
                print("No llegan frames (¿cámara desconectada?).")
                break

            fps = fps_counter.tick()
            shown = draw_fps(frame.copy(), fps)  # el frame original queda limpio
            cv2.imshow(window, shown)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                path = save_dir / f"calib_{n_saved:02d}.jpg"
                save_image(path, frame)
                n_saved += 1
                print(f"Guardado {path}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
