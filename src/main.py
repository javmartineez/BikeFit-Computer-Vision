"""Programa principal: cámara -> corrección de distorsión -> seguridad (dedos) -> bike-fit, con FPS en pantalla.

1. BLOQUEADO: enseña la contraseña de dedos (4-3-2-1) dentro del recuadro, de uno en uno.
2. DESBLOQUEADO: tras UNLOCK_DELAY segundos empieza la sesión de bike-fit (súbete a la bici y pedalea).
Teclas:
  - Seguridad: 'r' borra la secuencia.
  - Bike-fit: 'r' repite la sesión, 'i' reidentifica las pegatinas, 's' guarda una captura, 'l' vuelve a bloquear.
  - 'q' o ESC sale.
"""
import os
import time

import cv2

from camera import Camera, FPSCounter, draw_fps, save_image
from fingers_test import ROI, load_skin_range, skin_mask, count_fingers
from security import PASSWORD, SequenceDecoder, draw_status
from biomechanics import BikeFit, load_undistort_maps, RESULTS_DIR

UNLOCK_DELAY = 2.0   # s mostrando "DESBLOQUEADO" antes de pasar al bike-fit

if __name__ == "__main__":
    lower, upper = load_skin_range()
    decoder = SequenceDecoder(PASSWORD)
    bikefit = BikeFit()
    fps_counter = FPSCounter()
    x0, y0, x1, y1 = ROI
    unlocked_at = None   # momento en que se desbloqueó (None = sigue bloqueado)

    with Camera(0, 1280, 720) as cam:
        map1, map2 = load_undistort_maps((cam.width, cam.height))
        while True:
            frame = cam.read()
            if frame is None:
                break
            frame = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)   # corrección (P2)
            fps = fps_counter.tick()
            secure_mode = unlocked_at is None or time.time() - unlocked_at < UNLOCK_DELAY

            if secure_mode:
                # ---- 1. Sistema de seguridad (igual que security.py) ----
                frame = cv2.flip(frame, 1)
                roi = frame[y0:y1, x0:x1]
                n, cnt, valleys = count_fingers(skin_mask(roi, lower, upper))
                registered = decoder.update(n)
                if registered is not None:
                    print(f"Gesto registrado: {registered} -> secuencia {decoder.sequence}, estado {decoder.state}")
                if decoder.state == "DESBLOQUEADO" and unlocked_at is None:
                    unlocked_at = time.time()
                if cnt is not None:
                    cv2.drawContours(roi, [cnt], -1, (255, 0, 0), 2)
                draw_status(frame, decoder, n)
                draw_fps(frame, fps)
            else:
                # ---- 2. Bike-fit (igual que biomechanics.py) ----
                bikefit.process(frame, fps)

            cv2.imshow('Proyecto - Vision por Ordenador', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if secure_mode:
                if key == ord('r'):
                    decoder.reset()
                    decoder.state = "BLOQUEADO"
            else:
                if key == ord('i'):
                    bikefit.reset_tracking()
                if key == ord('r'):
                    bikefit.reset_session()
                if key == ord('s'):
                    path = os.path.join(RESULTS_DIR, time.strftime("bikefit_%Y%m%d_%H%M%S.jpg"))
                    save_image(path, frame)
                    print("Captura guardada en", path)
                if key == ord('l'):
                    # Vuelve a bloquear: nueva contraseña y nueva sesión
                    decoder.reset()
                    decoder.state = "BLOQUEADO"
                    unlocked_at = None
                    bikefit.reset_tracking()
                    bikefit.reset_session()
    cv2.destroyAllWindows()
