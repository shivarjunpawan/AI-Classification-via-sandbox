import os
import io
import base64
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from PIL import Image
import numpy as np

app = Flask(__name__)

# Load the trained model
model = tf.keras.models.load_model('checkpoints/best_model.keras')

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess image for model prediction"""
    img = Image.open(image_path)
    img = img.convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img)
    img_array = img_array.astype('float32')
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_image(image_path):
    """Make prediction on uploaded image"""
    try:
        # Preprocess the image
        processed_img = preprocess_image(image_path)
        
        # Make prediction
        prediction = model.predict(processed_img)[0][0]
        
        # Convert to probability
        dog_probability = float(prediction)
        cat_probability = 1.0 - dog_probability
        
        # Determine class
        if dog_probability > 0.5:
            predicted_class = "Dog"
            confidence = dog_probability
        else:
            predicted_class = "Cat"
            confidence = cat_probability
            
        return {
            'class': predicted_class,
            'confidence': confidence,
            'dog_probability': dog_probability,
            'cat_probability': cat_probability,
            'success': True
        }
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    if file:
        # Save the uploaded file temporarily
        filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filename)
        
        # Make prediction
        result = predict_image(filename)
        
        # Clean up the uploaded file
        os.remove(filename)
        
        return jsonify(result)

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)
