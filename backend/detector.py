import cv2
import mediapipe as mp

# Inicializamos MediaPipe una sola vez fuera de la función para no sobrecargar la memoria
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.6)

LABELS = [
    "Con_mascarilla",
    "Sin_mascarilla"
]   

face_mask = cv2.face.LBPHFaceRecognizer_create()
# se necesita el archivo XML generado por el entrenamiento, solicitarlo porque pesa mucho no se puede subir a GitHub
face_mask.read("backend/face_mask_model.xml")

def detectar_rostros(frame):
    height, width = frame.shape[:2]

    frame_RGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(frame_RGB)

    if results.detections is not None:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box

            # Añadimos un pequeño margen de seguridad para no cortar el rostro muy al ras
            margin_w = int(bbox.width * width * 0.1)
            margin_h = int(bbox.height * height * 0.1)

            xmin = int(bbox.xmin * width) - margin_w
            ymin = int(bbox.ymin * height) - margin_h
            w = int(bbox.width * width) + (margin_w * 2)
            h = int(bbox.height * height) + (margin_h * 2)

            # Control estricto de desborde de pantalla (evita crasheos de OpenCV)
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            w = min(w, width - xmin)
            h = min(h, height - ymin)

            if w <= 0 or h <= 0:
                continue

            face_image = frame[ymin:ymin+h, xmin:xmin+w]

            if face_image.size == 0:
                continue

            face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            face_image = cv2.equalizeHist(face_image)
            face_image = cv2.resize(face_image, (120, 120), interpolation=cv2.INTER_CUBIC)

            # Predicción LBPH
            label, distancia = face_mask.predict(face_image)

            # AJUSTE DE UMBRAL: Si la distancia es muy alta (ej. > 85), la predicción no es confiable.
            # Puedes ajustar este número (75-90) según qué tan bien se comporte tu modelo.
            if distancia > 85:
                color = (128, 128, 128) # Gris para rostros desconocidos/no confiables
                text = "No identificado"
            else:
                if label == 0:  
                    color = (255, 255, 0) # Celeste
                    text = "Mascarilla"
                else:
                    color = (0, 0, 255) # Rojo
                    text = "Sin Mascarilla"

            grosor = 2
            linea = 25

            # --- DIBUJAR MARCOS DE LAS ESQUINAS ---
            cv2.line(frame, (xmin, ymin), (xmin + linea, ymin), color, grosor)
            cv2.line(frame, (xmin, ymin), (xmin, ymin + linea), color, grosor)
            cv2.line(frame, (xmin+w, ymin), (xmin+w-linea, ymin), color, grosor)
            cv2.line(frame, (xmin+w, ymin), (xmin+w, ymin+linea), color, grosor)
            cv2.line(frame, (xmin, ymin+h), (xmin+linea, ymin+h), color, grosor)
            cv2.line(frame, (xmin, ymin+h), (xmin, ymin+h-linea), color, grosor)
            cv2.line(frame, (xmin+w, ymin+h), (xmin+w-linea, ymin+h), color, grosor)
            cv2.line(frame, (xmin+w, ymin+h), (xmin+w, ymin+h-linea), color, grosor)

            # Fondo para el texto (Mostramos la distancia real para calibrar)
            cv2.rectangle(frame, (xmin, ymin-35), (xmin+w, ymin), color, -1)
            cv2.putText(
                frame, f"{text} [Dist: {distancia:.0f}]", (xmin+10, ymin-10),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA
            )

    # Texto del encabezado general
    cv2.putText(
        frame, "Sistema Inteligente de Deteccion Facial", (20, 40),
        cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA
    )

    return frame