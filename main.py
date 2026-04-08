import os
import librosa
import numpy as np

# Folder where your audio files are stored
data_path = "dataset/UrbanSound8K/sample_audio"

features = []
labels = []

for file in os.listdir(data_path):
    if file.endswith(".wav"):
        file_path = os.path.join(data_path, file)

        audio, sample_rate = librosa.load(file_path)

        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs.T, axis=0)

        features.append(mfccs_scaled)

        # ✅ FIXED LABEL LOGIC
        if "dog" in file.lower():
            label = "dog"
        elif "traffic" in file.lower():
            label = "traffic"
        elif "children" in file.lower() or "kids" in file.lower():
            label = "children"
        else:
            label = "other"

        labels.append(label)

print("Total samples:", len(features))
print("Example feature shape:", features[0].shape)
print("Labels:", labels)

np.save("features.npy", np.array(features))
np.save("labels.npy", np.array(labels))