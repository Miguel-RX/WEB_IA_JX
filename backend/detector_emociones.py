import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# ── Índices de landmarks ─────────────────────────────────────────────────────
UPPER_LIP        = 13
LOWER_LIP        = 14
LEFT_MOUTH       = 61
RIGHT_MOUTH      = 291
LEFT_BROW_INNER  = 65
RIGHT_BROW_INNER = 295
LEFT_BROW_OUTER  = 70
RIGHT_BROW_OUTER = 300
LEFT_EYE_TOP     = 159
LEFT_EYE_BOTTOM  = 145
RIGHT_EYE_TOP    = 386
RIGHT_EYE_BOTTOM = 374
NOSE_TIP         = 1
CHIN             = 152

baseline = {
    "mouth_open": 0.0,
    "mouth_wide": 0.0,
    "brow_raise": 0.0,
    "brow_furrow": 0.0,
    "eye_open":   0.0
}
calibrated = False

# ── Estilo de malla: verde ───────────────────────────────────────────────────
MESH_DRAWING_SPEC = mp_drawing.DrawingSpec(
    color=(0, 255, 0), thickness=1, circle_radius=1)

# ── Face Mesh inicializado ──────────────────────────────────────────────────
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# ── Variables de calibración ────────────────────────────────────────────────
CALIB_SECONDS = 4
CALIB_FPS     = 30
CALIB_FRAMES  = CALIB_SECONDS * CALIB_FPS
calib_samples = []
calib_count   = 0

def get_point(landmarks, idx, w, h):
    """Obtiene las coordenadas (x, y) de un landmark específico."""
    lm = landmarks.landmark[idx]
    return np.array([lm.x * w, lm.y * h])

def extract_metrics(landmarks, w, h):
    """Extrae las métricas faciales del frame."""
    nose = get_point(landmarks, NOSE_TIP, w, h)
    chin = get_point(landmarks, CHIN,     w, h)
    norm = np.linalg.norm(chin - nose) + 1e-6

    ul         = get_point(landmarks, UPPER_LIP,   w, h)
    ll         = get_point(landmarks, LOWER_LIP,   w, h)
    mouth_open = np.linalg.norm(ll - ul) / norm

    lm_        = get_point(landmarks, LEFT_MOUTH,  w, h)
    rm_        = get_point(landmarks, RIGHT_MOUTH, w, h)
    mouth_wide = np.linalg.norm(rm_ - lm_) / norm

    lb         = get_point(landmarks, LEFT_BROW_INNER,  w, h)
    rb         = get_point(landmarks, RIGHT_BROW_INNER, w, h)
    le         = get_point(landmarks, LEFT_EYE_TOP,     w, h)
    re         = get_point(landmarks, RIGHT_EYE_TOP,    w, h)
    brow_raise = ((np.linalg.norm(lb - le) + np.linalg.norm(rb - re)) / 2) / norm

    # Distancia entre cejas internas (cejas juntas = enojado)
    brow_furrow = np.linalg.norm(rb - lb) / norm

    let_     = get_point(landmarks, LEFT_EYE_TOP,     w, h)
    leb_     = get_point(landmarks, LEFT_EYE_BOTTOM,  w, h)
    ret_     = get_point(landmarks, RIGHT_EYE_TOP,    w, h)
    reb_     = get_point(landmarks, RIGHT_EYE_BOTTOM, w, h)
    eye_open = ((np.linalg.norm(let_ - leb_) + np.linalg.norm(ret_ - reb_)) / 2) / norm

    return {
        "mouth_open":  mouth_open,
        "mouth_wide":  mouth_wide,
        "brow_raise":  brow_raise,
        "brow_furrow": brow_furrow,
        "eye_open":    eye_open
    }

def detect_emotion(metrics):
    """Detecta la emoción basada en las métricas faciales."""
    d_mouth_open  = metrics["mouth_open"]  - baseline["mouth_open"]
    d_mouth_wide  = metrics["mouth_wide"]  - baseline["mouth_wide"]
    d_brow_raise  = metrics["brow_raise"]  - baseline["brow_raise"]
    d_brow_furrow = metrics["brow_furrow"] - baseline["brow_furrow"]

    # Enojado: cejas juntas (furrow negativo) y boca cerrada
    if d_brow_furrow < -0.03 and d_mouth_open < 0.04:
        return "Persona Enojada", (0, 0, 255)
    # Sorprendido: cejas bajas + boca estrecha
    elif d_brow_raise < -0.02 and d_mouth_wide < -0.02:
        return "Persona Sorprendida", (0, 165, 255)
    # Feliz: boca ancha + boca poco abierta
    elif d_mouth_wide > 0.05 and d_mouth_open < 0.05:
        return "Persona Feliz", (0, 220, 0)
    # Triste: cejas muy bajas + boca cerrada
    elif d_brow_raise < -0.03 and d_mouth_open < 0.03:
        return "Persona Triste", (100, 100, 255)
    else:
        return "Persona Neutral", (200, 200, 200)

def draw_label(frame, text, color):
    """Dibuja texto grande arriba a la izquierda."""
    cv2.putText(frame, text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

def detectar_emociones(frame):

    global calibrated
    global calib_count
    global calib_samples
    global baseline

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    h, w = frame.shape[:2]

    results = face_mesh.process(frame_rgb)

    emotion_data = None

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            # SIEMPRE dibujar la malla
            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS,
                MESH_DRAWING_SPEC,
                MESH_DRAWING_SPEC
            )

            metrics = extract_metrics(face_landmarks, w, h)

            # ==================================================
            # CALIBRACIÓN AUTOMÁTICA
            # ==================================================

            if not calibrated:

                calib_samples.append(metrics)
                calib_count += 1

                segundos_restantes = max(
                    1,
                    int((CALIB_FRAMES - calib_count) / CALIB_FPS)
                )

                cv2.rectangle(frame, (0, 0), (w, 90), (0, 0, 0), -1)

                cv2.putText(
                    frame,
                    "CALIBRANDO: Mantenga rostro neutral",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Espere {segundos_restantes} segundos",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                progreso = int(
                    (calib_count / CALIB_FRAMES) * (w - 40)
                )

                cv2.rectangle(
                    frame,
                    (20, h - 30),
                    (w - 20, h - 10),
                    (50, 50, 50),
                    -1
                )

                cv2.rectangle(
                    frame,
                    (20, h - 30),
                    (20 + progreso, h - 10),
                    (0, 255, 100),
                    -1
                )

                if calib_count >= CALIB_FRAMES:

                    for key in baseline:

                        baseline[key] = float(
                            np.mean(
                                [s[key] for s in calib_samples]
                            )
                        )

                    calibrated = True

                    print(
                        "[OK] Calibración completada:",
                        baseline
                    )

            # ==================================================
            # DETECCIÓN DE EMOCIONES
            # ==================================================

            else:

                emotion, color = detect_emotion(metrics)

                emotion_data = {
                    "emotion": emotion,
                    "color": color,
                    "metrics": metrics
                }

                draw_label(frame, emotion, color)

    else:

        cv2.putText(
            frame,
            "No se detecta rostro",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    return frame, emotion_data
def reset_calibration():
    """Reinicia la calibración."""
    global calibrated, calib_count, calib_samples, baseline
    calibrated = False
    calib_count = 0
    calib_samples = []
    baseline = {k: 0.0 for k in baseline}