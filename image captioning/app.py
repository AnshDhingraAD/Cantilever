import os
import numpy as np
import pickle
import json
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences

from flask import Flask, render_template, request, jsonify

class ProductionCaptionSystem:
    def __init__(self):
        self.inception_model = None
        self.model = None
        self.tokenizer = None
        self.max_length = 0
        self.vocab_size = 0
        self.word_to_idx = {}
        self.idx_to_word = {}
        
    def load_models(self):
        
        try:
            print(" Loading InceptionV3...")
            base_model = InceptionV3(weights='imagenet')
            self.inception_model = Model(inputs=base_model.input, 
                                       outputs=base_model.layers[-2].output)
            
            print("Loading trained caption model...")
            self.model = tf.keras.models.load_model('models/best_model.h5')
            
            print("Loading tokenizer...")
            with open('models/tokenizer.pkl', 'rb') as f:
                self.tokenizer = pickle.load(f)
            
            print("Loading configuration...")
            with open('models/config.json', 'r') as f:
                config = json.load(f)
                self.vocab_size = config['vocab_size']
                self.max_length = config['max_length']
            
            
            self.word_to_idx = self.tokenizer.word_index
            self.idx_to_word = {v: k for k, v in self.word_to_idx.items()}
            
            print(" All models loaded successfully!")
            return True
            
        except Exception as e:
            print(f" Error loading models: {e}")
            print("Make sure you've trained the model first!")
            return False
    
    def extract_features(self, img_path):
        
        image = load_img(img_path, target_size=(299, 299))
        image = img_to_array(image)
        image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
        image = preprocess_input(image)
        return self.inception_model.predict(image, verbose=0)
    
    def generate_caption(self, img_path):
        
        feature = self.extract_features(img_path)
        
        
        in_text = 'startseq'
        for i in range(self.max_length):
            sequence = self.tokenizer.texts_to_sequences([in_text])[0]
            sequence = pad_sequences([sequence], maxlen=self.max_length)
            
            pred = self.model.predict([feature, sequence], verbose=0)
            pred_idx = np.argmax(pred)
            
            word = self.idx_to_word.get(pred_idx, '')
            
            if word == '' or word == 'endseq':
                break
                
            in_text += ' ' + word
        
        return in_text.replace('startseq ', '')


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size


caption_system = ProductionCaptionSystem()
model_loaded = caption_system.load_models()

@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Image Captioning</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh; display: flex; align-items: center; justify-content: center;
            }
            .container {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
                border-radius: 20px; padding: 40px;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
                max-width: 600px; width: 90%; text-align: center;
            }
            h1 { color: #333; margin-bottom: 30px; font-size: 2.5rem; }
            .upload-area {
                border: 3px dashed #667eea; border-radius: 15px;
                padding: 40px 20px; margin: 30px 0;
                transition: all 0.3s ease; cursor: pointer;
                background: rgba(102, 126, 234, 0.05);
            }
            .upload-area:hover {
                border-color: #764ba2; background: rgba(118, 75, 162, 0.1);
                transform: translateY(-2px);
            }
            .upload-icon { font-size: 4rem; color: #667eea; margin-bottom: 20px; }
            .upload-text { font-size: 1.2rem; color: #555; margin-bottom: 10px; }
            input[type="file"] { display: none; }
            .btn {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white; border: none; padding: 15px 30px;
                border-radius: 50px; font-size: 1.1rem; font-weight: 600;
                cursor: pointer; transition: all 0.3s ease; margin: 20px 0;
                min-width: 200px;
            }
            .btn:hover { transform: translateY(-2px); box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3); }
            .btn:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
            .preview { max-width: 100%; max-height: 300px; border-radius: 15px; margin: 20px 0; }
            .result {
                margin-top: 30px; padding: 25px;
                background: rgba(102, 126, 234, 0.1);
                border-radius: 15px; border-left: 5px solid #667eea;
            }
            .caption { font-size: 1.3rem; color: #333; line-height: 1.6; font-style: italic; }
            .loading { display: inline-block; width: 20px; height: 20px;
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 50%; border-top-color: white;
                animation: spin 1s ease-in-out infinite;
            }
            @keyframes spin { to { transform: rotate(360deg); } }
            .error { color: #e74c3c; background: rgba(231, 76, 60, 0.1);
                padding: 15px; border-radius: 10px; border-left: 5px solid #e74c3c; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🖼️ AI Image Captioning</h1>
            <p style="color: #666; margin-bottom: 30px;">
                Upload an image and get an AI-generated caption!
            </p>
            
            <div class="upload-area" onclick="document.getElementById('imageFile').click()">
                <div class="upload-icon">📷</div>
                <div class="upload-text">Click to upload image</div>
                <div style="font-size: 0.9rem; color: #888;">Supports JPG, PNG, JPEG</div>
                <input type="file" id="imageFile" accept=".jpg,.jpeg,.png" required>
            </div>
            
            <div id="preview-container" style="display: none;">
                <img id="preview" class="preview">
                <br>
                <button class="btn" onclick="generateCaption()">
                    <span id="btn-text">Generate Caption</span>
                    <span id="loading" class="loading" style="display: none;"></span>
                </button>
            </div>
            
            <div id="result" class="result" style="display: none;">
                <h3 style="margin-bottom: 15px; color: #667eea;">Generated Caption:</h3>
                <div id="caption" class="caption"></div>
            </div>
            
            <div id="error" class="error" style="display: none;"></div>
        </div>

        <script>
            const fileInput = document.getElementById('imageFile');
            const previewContainer = document.getElementById('preview-container');
            const preview = document.getElementById('preview');
            const result = document.getElementById('result');
            const caption = document.getElementById('caption');
            const error = document.getElementById('error');
            const btnText = document.getElementById('btn-text');
            const loading = document.getElementById('loading');
            
            fileInput.addEventListener('change', function(e) {
                const file = e.target.files[0];
                if (file) {
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        preview.src = e.target.result;
                        previewContainer.style.display = 'block';
                        result.style.display = 'none';
                        error.style.display = 'none';
                    };
                    reader.readAsDataURL(file);
                }
            });
            
            function generateCaption() {
                const formData = new FormData();
                formData.append('image', fileInput.files[0]);
                
                // Show loading
                btnText.style.display = 'none';
                loading.style.display = 'inline-block';
                
                fetch('/predict', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        caption.textContent = '"' + data.caption + '"';
                        result.style.display = 'block';
                        error.style.display = 'none';
                    } else {
                        error.textContent = data.error || 'An error occurred';
                        error.style.display = 'block';
                        result.style.display = 'none';
                    }
                })
                .catch(err => {
                    error.textContent = 'Network error: ' + err.message;
                    error.style.display = 'block';
                    result.style.display = 'none';
                })
                .finally(() => {
                    btnText.style.display = 'inline';
                    loading.style.display = 'none';
                });
            }
        </script>
    </body>
    </html>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    if not model_loaded:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Please train the model first.'
        })
    
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image uploaded'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        
        temp_path = 'temp_upload.jpg'
        file.save(temp_path)
        
        
        generated_caption = caption_system.generate_caption(temp_path)
        
        
        os.remove(temp_path)
        
        return jsonify({'success': True, 'caption': generated_caption})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy' if model_loaded else 'model_not_loaded',
        'model_loaded': model_loaded
    })

if __name__ == '__main__':
    if model_loaded:
        print(" Starting server at http://localhost:5000")
        app.run(debug=False, host='0.0.0.0', port=5000)
    else:
        print("❌Cannot start server - model not loaded")
        print("Please run: python train.py start")