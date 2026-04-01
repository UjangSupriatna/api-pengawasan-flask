import os
import cv2
import numpy as np
import csv
from flask import Flask, jsonify, request
from flask_cors import CORS
from datetime import datetime

# Inisialisasi aplikasi Flask
app = Flask(__name__)
CORS(app)

# Load cascade classifiers — path relatif (bisa jalan di mana saja)
CASCADE_DIR = os.path.join(os.path.dirname(__file__), 'cascade')

face_cascade_path = os.path.join(CASCADE_DIR, 'haarcascade_frontalface_default.xml')
profile_face_cascade_path = os.path.join(CASCADE_DIR, 'haarcascade_profileface.xml')
eye_cascade_path = os.path.join(CASCADE_DIR, 'haarcascade_eye.xml')

face_cascade = cv2.CascadeClassifier(face_cascade_path)
profile_face_cascade = cv2.CascadeClassifier(profile_face_cascade_path)
eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

# Folder penyimpanan file CSV hasil pengawasan
pengawasan_folder = os.path.join(os.path.dirname(__file__), 'pengawasan')
if not os.path.exists(pengawasan_folder):
    os.makedirs(pengawasan_folder)


def get_csv_filename(user_id):
    return os.path.join(pengawasan_folder, f"{user_id}_pengawasan.csv")


def save_to_csv(user_id, prediction):
    filename = get_csv_filename(user_id)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, user_id, 'User', prediction])


def predict_image_from_array(img_array, user_id):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

    # Deteksi wajah depan
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Kalau tidak ketemu wajah depan, coba profile
    if len(faces) == 0:
        faces = profile_face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        save_to_csv(user_id, 'Mencurigakan')
        return 'Mencurigakan'

    if len(faces) > 1:
        save_to_csv(user_id, 'Mencurigakan')
        return 'Mencurigakan'

    for (x, y, w, h) in faces:
        face_region = img_array[y:y+h, x:x+w]
        gray_face = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(gray_face)

        if len(eyes) == 0:
            save_to_csv(user_id, 'Mencurigakan')
            return 'Mencurigakan'

        save_to_csv(user_id, 'Normal')
        return 'Normal'

    save_to_csv(user_id, 'Mencurigakan')
    return 'Mencurigakan'


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    user_id = request.form.get('user_id')
    if not user_id:
        return jsonify({'error': 'User ID is required'})

    # Baca gambar dari stream
    in_memory_file = file.read()
    npimg = np.frombuffer(in_memory_file, np.uint8)
    img_array = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if img_array is None:
        return jsonify({'error': 'Invalid image format'})

    pred_label = predict_image_from_array(img_array, user_id)

    return jsonify({'prediction': pred_label})


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'api-pengawasan'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
