import streamlit as st
import torch
import torch.nn as nn
from torchvision import models
import librosa
import numpy as np
import tempfile
import os

# --- 1. ESC-50 Dictionary ---
# Maps the model's 0-49 numerical output back to human-readable strings
ESC50_CLASSES = {
    0: 'Dog', 1: 'Rooster', 2: 'Pig', 3: 'Cow', 4: 'Frog', 5: 'Cat', 6: 'Hen', 7: 'Insects', 
    8: 'Sheep', 9: 'Crow', 10: 'Rain', 11: 'Sea waves', 12: 'Crackling fire', 13: 'Crickets', 
    14: 'Chirping birds', 15: 'Water drops', 16: 'Wind', 17: 'Pouring water', 18: 'Toilet flush', 
    19: 'Thunderstorm', 20: 'Crying baby', 21: 'Sneezing', 22: 'Clapping', 23: 'Breathing', 
    24: 'Coughing', 25: 'Footsteps', 26: 'Laughing', 27: 'Brushing teeth', 28: 'Snoring', 
    29: 'Drinking, sipping', 30: 'Door knock', 31: 'Mouse click', 32: 'Keyboard typing', 
    33: 'Door, wood creaks', 34: 'Can opening', 35: 'Washing machine', 36: 'Vacuum cleaner', 
    37: 'Clock alarm', 38: 'Clock tick', 39: 'Glass breaking', 40: 'Helicopter', 41: 'Chainsaw', 
    42: 'Siren', 43: 'Car horn', 44: 'Engine', 45: 'Train', 46: 'Church bells', 47: 'Airplane', 
    48: 'Fireworks', 49: 'Hand saw'
}

# --- 2. Feature Extraction Pipeline ---
def extract_stacked_features(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    
    # Generate the 3-channel "Rich Image"
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=128)
    
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_padded = np.zeros((128, contrast.shape[1]))
    contrast_padded[:contrast.shape[0], :] = contrast

    # Enforce width of 157
    mel_db = mel_db[:, :157]
    mfcc = mfcc[:, :157]
    contrast_final = contrast_padded[:, :157]

    stacked = np.stack([mel_db, mfcc, contrast_final], axis=0)
    stacked = (stacked - np.min(stacked)) / (np.max(stacked) - np.min(stacked) + 1e-6)
    
    # Add a batch dimension -> (1, 3, 128, 157)
    return torch.tensor(stacked, dtype=torch.float32).unsqueeze(0) 

# --- 3. Model Loading (Cached for performance) ---
@st.cache_resource
def load_model():
    model = models.mobilenet_v3_large(weights=None)
    
    # 2. Swap the classifier head to match our 50 categories
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 50)
    
    # 3. Load the weights (Even though the filename says resnet, we know it's MobileNet!)
    model.load_state_dict(torch.load("resnet50_esc50_champion.pth", map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

# --- 4. Streamlit UI ---
st.set_page_config(page_title="ESC-50 Classifier", page_icon="🎧")
st.title("🎧 Environmental Sound Classifier")
st.write("Upload an audio clip to see what our ResNet50 model hears!")

uploaded_file = st.file_uploader("Upload a .wav file", type=["wav"])

if uploaded_file is not None:
    # Display an audio player in the app
    st.audio(uploaded_file, format='audio/wav')
    
    if st.button("Analyze Audio"):
        with st.spinner("Extracting features and running ResNet50..."):
            
            # Create a temporary file on the disk for librosa
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tfile:
                tfile.write(uploaded_file.read())
                temp_path = tfile.name
            
            try:
                # Run the pipeline
                X = extract_stacked_features(temp_path)
                
                # Predict
                with torch.no_grad():
                    output = model(X)
                    # Apply Softmax to get confidence percentages
                    probabilities = torch.nn.functional.softmax(output[0], dim=0)
                    pred_idx = torch.argmax(probabilities).item()
                    confidence = probabilities[pred_idx].item() * 100
                    
                prediction_name = ESC50_CLASSES.get(pred_idx, "Unknown")
                
                # Display Results
                st.success("Analysis Complete!")
                st.metric(label="Predicted Sound", value=prediction_name, delta=f"{confidence:.2f}% Confidence")
                
            except Exception as e:
                st.error(f"Error processing audio: {e}")
            finally:
                # Clean up the physical file to save space
                os.remove(temp_path)