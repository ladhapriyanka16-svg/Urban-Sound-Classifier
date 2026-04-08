import librosa
import numpy as np
from tensorflow import keras

model = keras.models.load_model("my_model.keras")

file_path = "test.wav"

audio, sample_rate = librosa.load(file_path)

mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
mfccs_scaled = np.mean(mfccs.T, axis=0)
mfccs_scaled = mfccs_scaled.reshape(1, -1)

prediction = model.predict(mfccs_scaled)

classes = np.load("classes.npy", allow_pickle=True)

predicted_index = np.argmax(prediction)

print("Predicted class:", classes[predicted_index])