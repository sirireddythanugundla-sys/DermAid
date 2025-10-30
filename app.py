from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
import numpy as np
from werkzeug.utils import secure_filename
import os
import uuid  # Add this import
from datetime import datetime  # Add this import

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

MODEL_PATH = 'skin_disease_model.h5'
model = None

# Your actual disease classes from the dataset
class_names = [
    'BA-cellulitis',
    'BA-impetigo',
    'FU-athlete-foot',
    'FU-nail-fungus',
    'FU-ringworm',
    'PA-cutaneous-larva-migrans',
    'VI-chickenpox',
    'VI-shingles'
]

disease_info = {
    'BA-cellulitis': 'Cellulitis - A bacterial skin infection that causes redness, swelling, and tenderness. It typically affects the lower legs but can occur anywhere on the body.',
    'BA-impetigo': 'Impetigo - A highly contagious bacterial skin infection that mainly affects infants and children. It causes red sores that can break open, ooze fluid, and develop a honey-colored crust.',
    'FU-athlete-foot': 'Athlete\'s Foot (Tinea Pedis) - A fungal infection that usually begins between the toes. It causes itching, burning, and cracked, scaly skin.',
    'FU-nail-fungus': 'Nail Fungus (Onychomycosis) - A fungal infection that affects fingernails or toenails, causing discoloration, thickening, and crumbling of the nail.',
    'FU-ringworm': 'Ringworm (Tinea Corporis) - A fungal infection that causes a ring-shaped, red, scaly rash. Despite its name, it\'s not caused by a worm.',
    'PA-cutaneous-larva-migrans': 'Cutaneous Larva Migrans - A parasitic skin infection caused by hookworm larvae, creating a distinctive winding, threadlike rash.',
    'VI-chickenpox': 'Chickenpox (Varicella) - A highly contagious viral infection causing an itchy rash with small, fluid-filled blisters. Common in children.',
    'VI-shingles': 'Shingles (Herpes Zoster) - A viral infection causing a painful rash with blisters. It\'s caused by the reactivation of the chickenpox virus.'
}

disease_display_names = {
    'BA-cellulitis': 'Cellulitis',
    'BA-impetigo': 'Impetigo',
    'FU-athlete-foot': 'Athlete\'s Foot',
    'FU-nail-fungus': 'Nail Fungus',
    'FU-ringworm': 'Ringworm',
    'PA-cutaneous-larva-migrans': 'Cutaneous Larva Migrans',
    'VI-chickenpox': 'Chickenpox',
    'VI-shingles': 'Shingles'
}

def load_model():
    global model
    if model is None:
        model = tf.keras.models.load_model(MODEL_PATH)
    return model

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(image_path):
    try:
        # Clear any previous sessions
        tf.keras.backend.clear_session()
        
        model = load_model()
        
        # Load and preprocess the image
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        predicted_class_index = np.argmax(predictions[0])
        predicted_class_label = class_names[predicted_class_index]
        confidence = float(predictions[0][predicted_class_index]) * 100
        
        print(f"DEBUG - Predictions: {predictions[0]}")  # Debug line
        print(f"DEBUG - Predicted: {predicted_class_label}, Confidence: {confidence}%")  # Debug line
        
        return predicted_class_label, confidence
    
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None, None

# Clean up old uploaded files
def cleanup_old_files():
    try:
        upload_folder = app.config['UPLOAD_FOLDER']
        now = datetime.now().timestamp()
        for filename in os.listdir(upload_folder):
            filepath = os.path.join(upload_folder, filename)
            if os.path.isfile(filepath):
                file_age = now - os.path.getmtime(filepath)
                # Delete files older than 1 hour
                if file_age > 3600:
                    os.remove(filepath)
                    print(f"Deleted old file: {filename}")
    except Exception as e:
        print(f"Cleanup error: {e}")

@app.route('/')
def index():
    cleanup_old_files()  # Clean up old files on homepage visit
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('index'))
    
    file = request.files['file']
    
    if file.filename == '':
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        # Create unique filename to avoid caching
        original_filename = secure_filename(file.filename)
        file_extension = original_filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{uuid.uuid4().hex}.{file_extension}"
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        print(f"DEBUG - Processing file: {filepath}")  # Debug line
        
        # Make prediction
        predicted_disease, confidence = predict_image(filepath)
        
        if predicted_disease:
            display_name = disease_display_names.get(predicted_disease, predicted_disease)
            info = disease_info.get(predicted_disease, 'No additional information available.')
            
            # Add timestamp to prevent caching
            timestamp = int(datetime.now().timestamp())
            
            return render_template('result.html', 
                                 disease=display_name,
                                 confidence=confidence,
                                 info=info,
                                 image_path=unique_filename,
                                 timestamp=timestamp)
        else:
            return "Prediction failed. Please try again."
    
    return redirect(url_for('index'))

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)

