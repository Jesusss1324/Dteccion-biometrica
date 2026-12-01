"""
Detección de rostro, manos y dedos en tiempo real con Python + OpenCV.

Instalación:
    pip install opencv-python mediapipe==0.10.14

Uso:
    python deteccion_rostro_manos.py
    Presiona 'q' o ESC para salir.
"""

import math
import sys

import cv2
import mediapipe as mp

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
INDICE_CAMARA = 0
ANCHO, ALTO = 1280, 720

NOMBRES_DEDOS = ["Pulgar", "Indice", "Medio", "Anular", "Menique"]

# Índices de landmarks de MediaPipe: (TIP, PIP/IP) de cada dedo
# Pulgar: TIP=4, IP=3 | Índice: 8,6 | Medio: 12,10 | Anular: 16,14 | Meñique: 20,18
PUNTAS = [4, 8, 12, 16, 20]
ARTICULACIONES = [3, 6, 10, 14, 18]

VERDE = (0, 220, 0)
ROJO = (0, 0, 230)
AZUL = (255, 140, 0)
AMARILLO = (0, 230, 230)
BLANCO = (255, 255, 255)
NEGRO = (0, 0, 0)

mp_manos = mp.solutions.hands
mp_dibujo = mp.solutions.drawing_utils
mp_estilos = mp.solutions.drawing_styles


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------
def distancia(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def dedos_levantados(landmarks):
    """
    Devuelve una lista de 5 booleanos [pulgar, índice, medio, anular, meñique].

    El método es independiente de la orientación de la mano:
    - Índice, medio, anular y meñique: están levantados si la punta está más
      lejos de la muñeca que su articulación PIP.
    - Pulgar: está levantado si la punta está más lejos de la base del
      meñique (landmark 17) que su articulación IP.
    """
    lm = landmarks.landmark
    muneca = lm[0]
    estado = []

    # Pulgar
    estado.append(distancia(lm[4], lm[17]) > distancia(lm[3], lm[17]) * 1.15)

    # Resto de dedos
    for punta, pip in zip(PUNTAS[1:], ARTICULACIONES[1:]):
        estado.append(distancia(lm[punta], muneca) > distancia(lm[pip], muneca))

    return estado


def texto_con_fondo(img, texto, origen, escala=0.6, color=BLANCO, fondo=NEGRO, grosor=1):
    (w, h), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    x, y = origen
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base), fondo, -1)
    cv2.putText(img, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def detectar_rostros(frame_gris, clasificador):
    gris = cv2.equalizeHist(frame_gris)
    return clasificador.detectMultiScale(
        gris, scaleFactor=1.1, minNeighbors=6, minSize=(80, 80)
    )


def dibujar_panel(frame, conteo_izq, conteo_der):
    total = conteo_izq + conteo_der
    x, y, w, h = 10, 10, 300, 130
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), NEGRO, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(frame, (x, y), (x + w, y + h), BLANCO, 1)

    cv2.putText(frame, f"Mano izquierda: {conteo_izq}", (x + 12, y + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, AZUL, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Mano derecha:   {conteo_der}", (x + 12, y + 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, AMARILLO, 2, cv2.LINE_AA)
    cv2.putText(frame, f"TOTAL: {total}", (x + 12, y + 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, VERDE, 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    # RF01: abrir la cámara
    cap = cv2.VideoCapture(INDICE_CAMARA)
    if not cap.isOpened():
        print("Error: no se pudo abrir la cámara web.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)

    # RF02: clasificador de rostros de OpenCV (Haar Cascade)
    clasificador = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if clasificador.empty():
        print("Error: no se pudo cargar el clasificador facial.")
        sys.exit(1)

    # RF03: detector de manos (máximo 2)
    with mp_manos.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as manos:

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: no se pudo leer el fotograma.")
                break

            # Efecto espejo: así la mano izquierda del usuario aparece a la
            # izquierda y la etiqueta de MediaPipe coincide con la realidad.
            frame = cv2.flip(frame, 1)
            alto, ancho = frame.shape[:2]

            # ----- RF02: detección facial -----
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for (x, y, w, h) in detectar_rostros(gris, clasificador):
                cv2.rectangle(frame, (x, y), (x + w, y + h), VERDE, 2)
                texto_con_fondo(frame, "Cara detectada", (x, max(y - 8, 20)),
                                color=VERDE)

            # ----- RF03: detección de manos -----
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            resultado = manos.process(rgb)

            conteo = {"Left": 0, "Right": 0}

            if resultado.multi_hand_landmarks and resultado.multi_handedness:
                for landmarks, lateralidad in zip(
                    resultado.multi_hand_landmarks, resultado.multi_handedness
                ):
                    etiqueta = lateralidad.classification[0].label  # "Left"/"Right"
                    nombre_mano = "Izquierda" if etiqueta == "Left" else "Derecha"
                    color_mano = AZUL if etiqueta == "Left" else AMARILLO

                    # Puntos de referencia y conexiones
                    mp_dibujo.draw_landmarks(
                        frame,
                        landmarks,
                        mp_manos.HAND_CONNECTIONS,
                        mp_estilos.get_default_hand_landmarks_style(),
                        mp_estilos.get_default_hand_connections_style(),
                    )

                    # ----- RF04: identificación de dedos -----
                    estado = dedos_levantados(landmarks)
                    conteo[etiqueta] += sum(estado)

                    for i, (idx_punta, levantado) in enumerate(zip(PUNTAS, estado)):
                        lm = landmarks.landmark[idx_punta]
                        px, py = int(lm.x * ancho), int(lm.y * alto)
                        color = VERDE if levantado else ROJO

                        cv2.circle(frame, (px, py), 12, color, -1)
                        cv2.circle(frame, (px, py), 12, BLANCO, 2)
                        if levantado:
                            texto_con_fondo(frame, NOMBRES_DEDOS[i],
                                            (px + 14, py - 6), escala=0.5,
                                            color=VERDE)

                    # Etiqueta de la mano sobre la muñeca
                    mx = int(landmarks.landmark[0].x * ancho)
                    my = int(landmarks.landmark[0].y * alto)
                    texto_con_fondo(frame, f"Mano {nombre_mano}",
                                    (mx - 40, min(my + 30, alto - 10)),
                                    escala=0.65, color=color_mano)

            # ----- RF05: contadores -----
            dibujar_panel(frame, conteo["Left"], conteo["Right"])

            cv2.putText(frame, "Presiona 'q' o ESC para salir",
                        (10, alto - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        BLANCO, 1, cv2.LINE_AA)

            # RF01: mostrar la imagen y actualizar continuamente
            cv2.imshow("Deteccion de rostro y dedos", frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()