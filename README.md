# Urban Sound Classifier

## 📌 Project Description
This project is a Deep Learning based system that classifies urban sounds such as traffic, sirens, drilling, and street music using audio data.

## 🚀 Features
- Audio classification using MFCC features
- Deep Neural Network (DNN)
- Batch Normalization and Dropout
- Flask API for prediction

## 🛠️ Technologies Used
- Python
- TensorFlow / Keras
- Librosa
- Flask
- NumPy, Pandas

## 📂 Project Structure
UrbanSoundClassifier/
│
├── dataset/
├── model/
├── train.py
├── app.py
├── requirements.txt
└── README.md

## ▶️ How to Run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Train model
python train.py

### 3. Run API
python app.py

## 📊 Output
The model predicts:
- Sound category
- Probability score

## 💡 Example Output
{
  "class": "siren",
  "probability": 0.92
}

## 🎯 Conclusion
This project helps in automatic classification of urban sounds and can be used in smart city applications.
Note: Dataset is not included due to size. Please download UrbanSound8K dataset separately.