import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import os
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

DATASET_PATH = 'dataset/isl_landmarks.csv'
SAMPLES_PER_CLASS = 1000 # Number of frames to capture per letter

def collect_data(letter):
    os.makedirs('dataset', exist_ok=True)
    
    cap = cv2.VideoCapture(0)
    print(f"Prepare to record gestures for letter: {letter}")
    print("Press 's' to start recording. Press 'q' to quit.")
    
    recording = False
    samples_collected = 0
    data = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                if recording and samples_collected < SAMPLES_PER_CLASS:
                    # Extract 63 features (21 landmarks * 3 coordinates)
                    row = []
                    for lm in hand_landmarks.landmark:
                        row.extend([lm.x, lm.y, lm.z])
                    row.append(letter)
                    data.append(row)
                    samples_collected += 1
                    
        cv2.putText(frame, f"Letter: {letter} | Samples: {samples_collected}/{SAMPLES_PER_CLASS}", 
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Data Collection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') and not recording:
            recording = True
            print("Recording started...")
        elif key == ord('q'):
            break
            
        if samples_collected >= SAMPLES_PER_CLASS:
            print("Finished collecting samples.")
            break
            
    cap.release()
    cv2.destroyAllWindows()
    
    if data:
        # Save to CSV
        columns = []
        for i in range(21):
            columns.extend([f'x{i+1}', f'y{i+1}', f'z{i+1}'])
        columns.append('label')
        
        df = pd.DataFrame(data, columns=columns)
        
        if os.path.exists(DATASET_PATH):
            df.to_csv(DATASET_PATH, mode='a', header=False, index=False)
        else:
            df.to_csv(DATASET_PATH, index=False)
        print(f"Saved {len(data)} samples to {DATASET_PATH}")

if __name__ == "__main__":
    letter = input("Enter the letter to record (A-Z, Space, Clear, Delete): ").strip().upper()
    collect_data(letter)
