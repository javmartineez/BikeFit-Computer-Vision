"""Sistema de seguridad: contraseña de gestos (número de dedos).

Antes hay que guardar el rango HSV de la piel con fingers_test.py (data/skin_hsv.npz).
Uso: enseña la secuencia de dedos dentro del recuadro verde, de uno en uno.
  - Un gesto se registra cuando se mantiene STABLE_FRAMES frames seguidos.
  - Para repetir el mismo número hay que cambiar de gesto o sacar la mano entre medias.
  - Puño (0 dedos) o tecla 'r': borra la secuencia.
Teclas: 'q' o ESC sale.
"""
import cv2

from camera import Camera, FPSCounter, draw_fps
from fingers_test import ROI, load_skin_range, skin_mask, count_fingers

PASSWORD = [1, 2, 3]   # secuencia de dedos que desbloquea (hasta 4 gestos)
STABLE_FRAMES = 10     # frames seguidos con el mismo gesto para registrarlo (~0.7 s a 15 FPS)
RESET_GESTURE = 0      # puño: olvida la secuencia


class SequenceDecoder:
    """Memoriza los gestos registrados y los compara con la contraseña."""

    def __init__(self, password):
        self.password = password
        self.reset()
        self.state = "BLOQUEADO"

    def reset(self):
        self.sequence = []      # gestos registrados hasta ahora
        self.candidate = -1     # gesto que se está viendo
        self.count = 0          # frames seguidos viendo el candidato
        self.last = -1          # último gesto registrado (para no repetirlo sin querer)

    def update(self, n):
        """Recibe el número de dedos del frame (-1 = sin mano). Devuelve el gesto registrado o None."""
        if self.state == "DESBLOQUEADO":
            return None

        # Contamos cuántos frames seguidos se ve el mismo gesto
        if n == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = n, 1
        if n == -1:
            self.last = -1      # sacar la mano permite repetir el mismo número
            return None
        if self.count != STABLE_FRAMES or n == self.last:
            return None

        # Gesto registrado
        self.last = n
        if n == RESET_GESTURE:
            self.reset()
            self.last = n
            self.state = "BLOQUEADO"
            return n
        self.sequence.append(n)
        if len(self.sequence) == len(self.password):
            # Solo se comprueba al final, para no revelar qué gesto falla
            if self.sequence == self.password:
                self.state = "DESBLOQUEADO"
            else:
                self.state = "ERROR"
                self.sequence = []
        else:
            self.state = "BLOQUEADO"
        return n


def draw_status(frame, decoder, n):
    x0, y0, x1, y1 = ROI
    colors = {"BLOQUEADO": (0, 165, 255), "ERROR": (0, 0, 255), "DESBLOQUEADO": (0, 255, 0)}
    color = colors[decoder.state]
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
    cv2.putText(frame, "Sin mano" if n < 0 else f"Dedos: {n}", (x0, y0 - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    # Secuencia introducida: '*' por gesto registrado, '_' por los que faltan
    hidden = " ".join(["*"] * len(decoder.sequence) + ["_"] * (len(decoder.password) - len(decoder.sequence)))
    cv2.putText(frame, decoder.state, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    cv2.putText(frame, f"Clave: {hidden}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
    # Barra de progreso del gesto que se está manteniendo
    progress = min(decoder.count, STABLE_FRAMES) / STABLE_FRAMES if decoder.candidate >= 0 else 0
    cv2.rectangle(frame, (x0, y1 + 10), (x0 + int((x1 - x0) * progress), y1 + 25), color, -1)


if __name__ == "__main__":
    lower, upper = load_skin_range()
    decoder = SequenceDecoder(PASSWORD)
    fps_counter = FPSCounter()
    x0, y0, x1, y1 = ROI

    with Camera(0, 1280, 720) as cam:
        while True:
            frame = cam.read()
            if frame is None:
                break
            frame = cv2.flip(frame, 1)
            roi = frame[y0:y1, x0:x1]

            n, cnt, valleys = count_fingers(skin_mask(roi, lower, upper))
            registered = decoder.update(n)
            if registered is not None:
                print(f"Gesto registrado: {registered} -> secuencia {decoder.sequence}, estado {decoder.state}")

            if cnt is not None:
                cv2.drawContours(roi, [cnt], -1, (255, 0, 0), 2)
            draw_status(frame, decoder, n)
            draw_fps(frame, fps_counter.tick())

            cv2.imshow('Seguridad', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('r'):
                decoder.reset()
                decoder.state = "BLOQUEADO"

    cv2.destroyAllWindows()
