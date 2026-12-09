from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import json

app = Flask(__name__)

# Model Architecture matching train_model.py
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 18 * 18, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

MODEL_PATH = 'brain_tumor_model.pth'
model = None
class_indices = {}
labels = {}
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_model_if_exists():
    global model, class_indices, labels
    if os.path.exists('class_indices.json') and not class_indices:
        with open('class_indices.json', 'r') as f:
            class_indices = json.load(f)
            labels = {v: k for k, v in class_indices.items()}
            
    if os.path.exists(MODEL_PATH) and model is None and labels:
        try:
            model = SimpleCNN(num_classes=len(labels))
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            model.to(device)
            model.eval()
        except Exception as e:
            print(f"Error loading model: {e}")

UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/prediction')
def prediction():
    accuracy = "Not Trained Yet"
    if os.path.exists('accuracy.txt'):
        with open('accuracy.txt', 'r') as f:
            accuracy = f.read().strip()
    return render_template('prediction.html', accuracy=accuracy)

@app.route('/predict', methods=['POST'])
def predict():
    load_model_if_exists()
    
    if model is None:
        return jsonify({'error': 'Model is not trained or loaded yet. Please wait for training to finish.'}), 500
        
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        try:
            # Preprocess the image
            img = Image.open(filepath).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
                
            predicted_class_idx = predicted_idx.item()
            predicted_class = labels.get(predicted_class_idx, "Unknown")
            confidence_val = confidence.item() * 100
            
            # Formatting class name
            if predicted_class == 'notumor':
                predicted_class_display = 'No Tumor'
            else:
                predicted_class_display = predicted_class.capitalize() + ' Tumor'
                
            return jsonify({
                'prediction': predicted_class_display,
                'confidence': f"{confidence_val:.2f}%"
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
