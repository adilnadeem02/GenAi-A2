"""
Flask Web Application for CycleGAN Face-Sketch Translation
Supports image upload, camera input, and automatic detection
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io
import base64
import os
from cyclegan_model import Generator
from utils import tensor_to_image, is_sketch

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Model paths
CHECKPOINT_DIR = '../checkpoints/cyclegan'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load models
G_AB = None  # Face -> Sketch
G_BA = None  # Sketch -> Face

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_models(checkpoint_path=None):
    """Load trained CycleGAN models"""
    global G_AB, G_BA
    
    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, 'checkpoint_latest.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Please train the model first using train_cyclegan.py")
        return False
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        
        G_AB = Generator(input_nc=3, output_nc=3, ngf=64, n_blocks=9).to(DEVICE)
        G_BA = Generator(input_nc=3, output_nc=3, ngf=64, n_blocks=9).to(DEVICE)
        
        G_AB.load_state_dict(checkpoint['G_AB_state_dict'])
        G_BA.load_state_dict(checkpoint['G_BA_state_dict'])
        
        G_AB.eval()
        G_BA.eval()
        
        print(f"Models loaded successfully from {checkpoint_path}")
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False


def preprocess_image(image, image_size=256):
    """Preprocess image for model input"""
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image)).convert('RGB')
    elif isinstance(image, str):
        image = Image.open(image).convert('RGB')
    
    # Resize if too large
    if max(image.size) > 1024:
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)
    return image_tensor, image


def postprocess_image(tensor):
    """Convert model output tensor to PIL Image"""
    # Denormalize
    tensor = tensor * 0.5 + 0.5
    tensor = torch.clamp(tensor, 0, 1)
    
    # Convert to numpy and then PIL
    numpy_image = tensor.squeeze(0).cpu().detach().permute(1, 2, 0).numpy()
    numpy_image = (numpy_image * 255).astype('uint8')
    
    return Image.fromarray(numpy_image)


def detect_image_type(image_tensor, model=None):
    """
    Detect whether input is a sketch or real face
    Uses simple heuristic based on edge density
    """
    try:
        is_sketch_image = is_sketch(image_tensor, threshold=0.3)
        return 'sketch' if is_sketch_image else 'face'
    except:
        # Default to face if detection fails
        return 'face'


def convert_image(image_tensor, direction='auto'):
    """Convert image using appropriate generator"""
    global G_AB, G_BA
    
    if G_AB is None or G_BA is None:
        raise ValueError("Models not loaded. Please train the model first.")
    
    with torch.no_grad():
        if direction == 'auto':
            # Auto-detect
            image_type = detect_image_type(image_tensor)
            direction = 'sketch_to_face' if image_type == 'sketch' else 'face_to_sketch'
        
        if direction == 'face_to_sketch':
            # Real face -> Sketch
            output = G_AB(image_tensor)
        elif direction == 'sketch_to_face':
            # Sketch -> Real face
            output = G_BA(image_tensor)
        else:
            raise ValueError(f"Invalid direction: {direction}")
        
        return postprocess_image(output), direction


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/convert', methods=['POST'])
def convert():
    """Handle image conversion request"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400
        
        # Get conversion direction
        direction = request.form.get('direction', 'auto')
        
        # Read image
        image_bytes = file.read()
        image_tensor, original_image = preprocess_image(image_bytes)
        
        # Convert image
        converted_image, used_direction = convert_image(image_tensor, direction)
        
        # Convert images to base64 for sending to client
        def image_to_base64(image):
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        original_b64 = image_to_base64(original_image)
        converted_b64 = image_to_base64(converted_image)
        
        return jsonify({
            'success': True,
            'original_image': original_b64,
            'converted_image': converted_b64,
            'direction': used_direction
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    models_loaded = G_AB is not None and G_BA is not None
    return jsonify({
        'status': 'ok' if models_loaded else 'models_not_loaded',
        'models_loaded': models_loaded,
        'device': str(DEVICE)
    })


def create_html_template():
    """Create HTML template for the web interface"""
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CycleGAN Face-Sketch Converter</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            padding: 40px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }
        
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 10px;
        }
        
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }
        
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            margin-bottom: 30px;
            transition: all 0.3s;
            cursor: pointer;
        }
        
        .upload-area:hover {
            border-color: #764ba2;
            background: #f8f9ff;
        }
        
        .upload-area.dragover {
            border-color: #764ba2;
            background: #f0f2ff;
        }
        
        #fileInput {
            display: none;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            font-size: 16px;
            margin: 10px;
            transition: transform 0.2s;
        }
        
        .btn:hover {
            transform: scale(1.05);
        }
        
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        
        .direction-selector {
            margin: 20px 0;
            text-align: center;
        }
        
        .direction-selector label {
            margin: 0 15px;
            font-weight: 500;
        }
        
        .image-preview {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-top: 30px;
        }
        
        .image-box {
            text-align: center;
        }
        
        .image-box h3 {
            margin-bottom: 15px;
            color: #333;
        }
        
        .image-box img {
            max-width: 100%;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .error {
            color: red;
            text-align: center;
            margin: 10px 0;
            padding: 10px;
            background: #ffe6e6;
            border-radius: 5px;
        }
        
        .camera-section {
            margin: 30px 0;
            text-align: center;
        }
        
        #video {
            max-width: 100%;
            border-radius: 10px;
            margin: 20px 0;
        }
        
        .camera-controls {
            margin: 20px 0;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎨 CycleGAN Face-Sketch Converter</h1>
        <p class="subtitle">Convert between real face images and sketches</p>
        
        <div class="upload-area" id="uploadArea">
            <p style="font-size: 18px; margin-bottom: 15px;">📁 Click or drag and drop an image here</p>
            <input type="file" id="fileInput" accept="image/*">
            <button class="btn" onclick="document.getElementById('fileInput').click()">Choose File</button>
        </div>
        
        <div class="direction-selector">
            <label>
                <input type="radio" name="direction" value="auto" checked> Auto-detect
            </label>
            <label>
                <input type="radio" name="direction" value="face_to_sketch"> Face → Sketch
            </label>
            <label>
                <input type="radio" name="direction" value="sketch_to_face"> Sketch → Face
            </label>
        </div>
        
        <div style="text-align: center;">
            <button class="btn" id="convertBtn" onclick="convertImage()" disabled>Convert Image</button>
        </div>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Processing image...</p>
        </div>
        
        <div class="error" id="error" style="display: none;"></div>
        
        <div class="image-preview" id="preview" style="display: none;">
            <div class="image-box">
                <h3>Original Image</h3>
                <img id="originalImg" alt="Original">
            </div>
            <div class="image-box">
                <h3>Converted Image</h3>
                <img id="convertedImg" alt="Converted">
            </div>
        </div>
        
        <div class="camera-section">
            <h3 style="margin-bottom: 20px;">📷 Camera Input</h3>
            <video id="video" autoplay style="display: none;"></video>
            <canvas id="canvas" style="display: none;"></canvas>
            <div class="camera-controls">
                <button class="btn" onclick="startCamera()">Start Camera</button>
                <button class="btn" onclick="captureImage()" id="captureBtn" style="display: none;">Capture & Convert</button>
                <button class="btn" onclick="stopCamera()" id="stopBtn" style="display: none;">Stop Camera</button>
            </div>
        </div>
    </div>
    
    <script>
        let stream = null;
        let selectedFile = null;
        
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const convertBtn = document.getElementById('convertBtn');
        const loading = document.getElementById('loading');
        const error = document.getElementById('error');
        const preview = document.getElementById('preview');
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        
        // File input handling
        fileInput.addEventListener('change', function(e) {
            if (e.target.files.length > 0) {
                selectedFile = e.target.files[0];
                convertBtn.disabled = false;
                preview.style.display = 'none';
                error.style.display = 'none';
                
                // Show preview
                const reader = new FileReader();
                reader.onload = function(e) {
                    document.getElementById('originalImg').src = e.target.result;
                    preview.style.display = 'grid';
                };
                reader.readAsDataURL(selectedFile);
            }
        });
        
        // Drag and drop
        uploadArea.addEventListener('dragover', function(e) {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', function() {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', function(e) {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            
            if (e.dataTransfer.files.length > 0) {
                fileInput.files = e.dataTransfer.files;
                fileInput.dispatchEvent(new Event('change'));
            }
        });
        
        // Camera functions
        async function startCamera() {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: true });
                video.srcObject = stream;
                video.style.display = 'block';
                document.getElementById('captureBtn').style.display = 'inline-block';
                document.getElementById('stopBtn').style.display = 'inline-block';
            } catch (err) {
                alert('Error accessing camera: ' + err.message);
            }
        }
        
        function stopCamera() {
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
                stream = null;
                video.style.display = 'none';
                document.getElementById('captureBtn').style.display = 'none';
                document.getElementById('stopBtn').style.display = 'none';
            }
        }
        
        function captureImage() {
            if (!video.videoWidth) return;
            
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0);
            
            canvas.toBlob(function(blob) {
                selectedFile = new File([blob], 'capture.png', { type: 'image/png' });
                convertBtn.disabled = false;
                
                // Show preview
                const reader = new FileReader();
                reader.onload = function(e) {
                    document.getElementById('originalImg').src = e.target.result;
                    preview.style.display = 'grid';
                };
                reader.readAsDataURL(blob);
            });
        }
        
        // Convert image
        async function convertImage() {
            if (!selectedFile) return;
            
            loading.style.display = 'block';
            error.style.display = 'none';
            convertBtn.disabled = true;
            
            const formData = new FormData();
            formData.append('image', selectedFile);
            
            const direction = document.querySelector('input[name="direction"]:checked').value;
            formData.append('direction', direction);
            
            try {
                const response = await fetch('/convert', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (data.success) {
                    document.getElementById('convertedImg').src = 'data:image/png;base64,' + data.converted_image;
                    preview.style.display = 'grid';
                } else {
                    throw new Error(data.error || 'Conversion failed');
                }
            } catch (err) {
                error.textContent = 'Error: ' + err.message;
                error.style.display = 'block';
            } finally {
                loading.style.display = 'none';
                convertBtn.disabled = false;
            }
        }
    </script>
</body>
</html>'''
    
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    os.makedirs(templates_dir, exist_ok=True)
    
    with open(os.path.join(templates_dir, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(html_content)


if __name__ == '__main__':
    # Create HTML template
    create_html_template()
    
    # Try to load models
    checkpoint_path = os.path.join(CHECKPOINT_DIR, 'checkpoint_latest.pth')
    if not load_models(checkpoint_path):
        print("Warning: Models not loaded. The app will run but conversion will fail.")
        print(f"Please train the model first or specify a checkpoint path.")
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
