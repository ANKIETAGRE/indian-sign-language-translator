import streamlit as st
import cv2
import time
import sys
import os

# Ensure the parent directory is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.realtime_predict import ISLPredictor
from app.text_to_speech import speak

st.set_page_config(page_title="ISL Translator", page_icon="🤟", layout="wide")

st.title("🤟 Indian Sign Language Translator")
st.markdown("A real-time AI-powered translator for Indian Sign Language.")

# Initialize session state for word formation
if 'current_word' not in st.session_state:
    st.session_state.current_word = ""
if 'last_letter' not in st.session_state:
    st.session_state.last_letter = None
if 'last_time' not in st.session_state:
    st.session_state.last_time = time.time()

predictor = ISLPredictor()

if predictor.model is None:
    st.warning("⚠️ Model not found! Please collect data and run `train_model.py` first.")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Live Webcam Feed")
    run = st.checkbox("Start Webcam")
    FRAME_WINDOW = st.image([])

with col2:
    st.markdown("### Translation")
    letter_placeholder = st.empty()
    word_placeholder = st.empty()
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔊 Speak Word"):
            if st.session_state.current_word.strip():
                speak(st.session_state.current_word)
                st.session_state.current_word = "" # Optional: auto clear after speaking
                
    with col_btn2:
        if st.button("🗑️ Clear"):
            st.session_state.current_word = ""

if run:
    cap = cv2.VideoCapture(0)
    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture video from webcam.")
            break
            
        frame = cv2.flip(frame, 1)
        
        # Process frame
        processed_frame, predicted_letter = predictor.predict_frame(frame)
        
        # Word formation logic (with cooldown to prevent spamming)
        current_time = time.time()
        if predicted_letter and current_time - st.session_state.last_time > 1.5:
            if predicted_letter != st.session_state.last_letter:
                if predicted_letter.upper() == 'SPACE':
                    st.session_state.current_word += " "
                elif predicted_letter.upper() == 'CLEAR':
                    st.session_state.current_word = ""
                elif predicted_letter.upper() == 'DELETE':
                    st.session_state.current_word = st.session_state.current_word[:-1]
                else:
                    st.session_state.current_word += predicted_letter
                
                st.session_state.last_letter = predicted_letter
                st.session_state.last_time = current_time
        
        # Update UI
        FRAME_WINDOW.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB))
        letter_placeholder.markdown(f"**Detected Letter:** <span style='color:green; font-size:24px;'>{predicted_letter if predicted_letter else '-'}</span>", unsafe_allow_html=True)
        word_placeholder.markdown(f"**Current Word:** <br/><div style='padding:10px; border:2px solid #ddd; border-radius:10px; font-size:32px; font-weight:bold;'>{st.session_state.current_word}</div>", unsafe_allow_html=True)
        
    cap.release()
else:
    st.info("Webcam stopped. Check the box to start translation.")
