from flask import Flask, render_template, request, jsonify
import os
import base64
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import cv2
from werkzeug.utils import secure_filename

app = Flask(__name__, template_folder='template')

# Load your model
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'pomo.h5')
model = load_model(model_path)

def encode_image_base64(image_path):
    """Encodes an image file to Base64."""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

def process_image(img_path):
    """Processes the image and saves binary and disease-detected versions."""
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
    
    # Save images
    basepath = os.path.dirname(img_path)
    bw_path = os.path.join(basepath, 'bw_' + os.path.basename(img_path))
    disease_path = os.path.join(basepath, 'disease_' + os.path.basename(img_path))
    
    cv2.imwrite(bw_path, gray)
    cv2.imwrite(disease_path, thresh)
    
    return bw_path, disease_path

def model_predict(img_path, model):
    """Runs prediction using the model and returns result with confidence."""
    test_image = image.load_img(img_path, target_size=(224, 224))
    test_image = image.img_to_array(test_image) / 255.0
    test_image = np.expand_dims(test_image, axis=0)
    prediction = model.predict(test_image)
    
    # Extract the predicted class and confidence
    pred_class = prediction.argmax()
    confidence = prediction[0][pred_class]  # Get the confidence score for the predicted class
    return pred_class, confidence


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    f = request.files['file']
    basepath = os.path.dirname(os.path.abspath(__file__))
    upload_path = os.path.join(basepath, 'uploads')
    os.makedirs(upload_path, exist_ok=True)
    
    file_path = os.path.join(upload_path, secure_filename(f.filename))
    f.save(file_path)
    
    pred_class, confidence = model_predict(file_path, model)
    bw_path, disease_path = process_image(file_path)
    print(pred_class)
    categories = ['Anthracnose', 'Bacterial_Blight', 'Cercospora', 'Healthy']
    prediction = categories[pred_class]
    
    # Convert images to base64
    bw_image_base64 = encode_image_base64(bw_path)
    disease_image_base64 = encode_image_base64(disease_path)
    
    return jsonify({
        'prediction': prediction,
        'confidence': float(confidence),  # Convert to float for JSON serialization
        'normal_image': encode_image_base64(file_path),
        'bw_image': bw_image_base64,
        'disease_image': disease_image_base64
    })


if __name__ == '__main__':
    app.run(debug=True)
