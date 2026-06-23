from flask import Flask, render_template, request, jsonify
import os
import numpy as np
from PIL import Image
import base64
from io import BytesIO

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    from tensorflow.keras.models import load_model
except ImportError:
    print("TensorFlow is not installed. Please install it using: pip install tensorflow")
    exit()

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Constants
IMG_WIDTH, IMG_HEIGHT = 128, 128

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model globally
MODEL = None

def load_prediction_model():
    """Load the trained model with proper error handling."""
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'cnn_drug_addiction_classifier_efficientnet.h5')
        
        if not os.path.exists(model_path):
            print(f"Model file not found at: {model_path}")
            return None
        
        model = load_model(model_path)
        print("Model loaded successfully!")
        return model
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return None

def preprocess_image(img):
    """Preprocess image for prediction."""
    # Convert to RGB if needed
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Resize the image
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    
    # Convert to numpy array and normalize
    img_array = np.array(img) / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def predict_image(img_array):
    """Make prediction on preprocessed image."""
    if MODEL is None:
        return None, None, "Model not loaded"
    
    try:
        # Make prediction
        prediction = MODEL.predict(img_array, verbose=0)
        
        # Get prediction probability
        confidence = float(prediction[0][0])
        
        # Determine class and confidence
        if confidence > 0.5:
            result = "Non-Addict"
            confidence_score = confidence
        else:
            result = "Addict"
            confidence_score = 1 - confidence
        
        return result, confidence_score, None
        
    except Exception as e:
        return None, None, str(e)

@app.route('/')
def index():
    """Render the main page."""
    model_loaded = MODEL is not None
    return render_template('index1.html', model_loaded=model_loaded)

@app.route('/predict_upload', methods=['POST'])
def predict_upload():
    """Handle uploaded image prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Open and process the image
        img = Image.open(file.stream)
        
        # Get image info
        img_info = {
            'size': f"{img.size[0]}x{img.size[1]}",
            'mode': img.mode,
            'format': img.format or 'Unknown'
        }
        
        # Preprocess and predict
        img_array = preprocess_image(img)
        result, confidence, error = predict_image(img_array)
        
        if error:
            return jsonify({'error': f'Prediction error: {error}'}), 500
        
        return jsonify({
            'result': result,
            'confidence': f"{confidence:.2%}",
            'confidence_raw': confidence,
            'image_info': img_info
        })
        
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

@app.route('/predict_camera', methods=['POST'])
def predict_camera():
    """Handle camera capture prediction."""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image data received'}), 400
        
        # Decode base64 image
        image_data = data['image'].split(',')[1]
        img = Image.open(BytesIO(base64.b64decode(image_data)))
        
        # Preprocess and predict
        img_array = preprocess_image(img)
        result, confidence, error = predict_image(img_array)
        
        if error:
            return jsonify({'error': f'Prediction error: {error}'}), 500
        
        return jsonify({
            'result': result,
            'confidence': f"{confidence:.2%}",
            'confidence_raw': confidence
        })
        
    except Exception as e:
        return jsonify({'error': f'Error processing camera image: {str(e)}'}), 500

if __name__ == '__main__':
    print("Loading model...")
    MODEL = load_prediction_model()
    
    if MODEL is None:
        print("WARNING: Model not loaded. Application will run but predictions will fail.")
    
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)