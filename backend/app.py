from flask import Flask, Response, jsonify
from flask_cors import CORS
import cv2

from backend.detector import detectar_rostros
from backend.detector_emociones import (
    detectar_emociones,
    reset_calibration
)

app = Flask(__name__)
CORS(app)

# Cámara compartida para todo el sistema
camera = cv2.VideoCapture(0)

# =====================================================
# STREAM MASCARILLA
# =====================================================

def generar_frames_mascarilla():

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        frame = detectar_rostros(frame)

        ret, buffer = cv2.imencode('.jpg', frame)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame_bytes +
            b'\r\n'
        )

# =====================================================
# STREAM EMOCIONES
# =====================================================

def generar_frames_emociones():

    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        frame, emotion_data = detectar_emociones(frame)

        ret, buffer = cv2.imencode('.jpg', frame)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame_bytes +
            b'\r\n'
        )

# =====================================================
# RUTAS VIDEO
# =====================================================

@app.route('/video_mascarilla')
def video_mascarilla():

    return Response(
        generar_frames_mascarilla(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/video_emociones')
def video_emociones():

    return Response(
        generar_frames_emociones(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# =====================================================
# REINICIAR CALIBRACIÓN
# =====================================================

@app.route('/reset_calibracion')
def reiniciar_calibracion():

    reset_calibration()

    return jsonify({
        "status": "ok",
        "message": "Calibración reiniciada"
    })

# =====================================================
# HOME
# =====================================================

@app.route('/')
def home():

    return "Servidor funcionando"

# =====================================================
# MAIN
# =====================================================

if __name__ == '__main__':

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )