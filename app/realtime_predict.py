import cv2
import numpy as np
import os
import pickle
from keras.models import load_model
import mediapipe as mp
import urllib.request

HAND_CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),
                    (10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),
                    (17,18),(18,19),(19,20)]

class ISLPredictor:
    def __init__(self):
        task_path = 'models/hand_landmarker.task'
        if not os.path.exists(task_path):
            print("Downloading MediaPipe Hand Landmarker model...")
            url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
            urllib.request.urlretrieve(url, task_path)

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=task_path),
            num_hands=2,
            running_mode=VisionRunningMode.IMAGE)
        
        self.landmarker = HandLandmarker.create_from_options(options)
        
        self.model = None
        self.label_encoder = None
        
        model_path = 'models/isl_model.h5'
        encoder_path = 'models/label_encoder.pkl'
        
        if os.path.exists(model_path) and os.path.exists(encoder_path):
            self.model = load_model(model_path)
            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
                
    def extract_features(self, hand_landmarks_list, handedness_list):
        features = np.zeros(127)
        if not hand_landmarks_list:
            return features.reshape(1, -1)
            
        features[0] = 1.0 if len(hand_landmarks_list) >= 2 else 0.0
        
        for hand_landmarks, handedness in zip(hand_landmarks_list, handedness_list):
            label = handedness[0].category_name # "Left" or "Right"
            start_idx = 1 if label == 'Left' else 64
            idx = start_idx
            for lm in hand_landmarks:
                features[idx] = lm.x
                features[idx+1] = lm.y
                features[idx+2] = lm.z
                idx += 3
        return features.reshape(1, -1)
        
    def draw_landmarks(self, frame, hand_landmarks):
        h, w, c = frame.shape
        # Draw connections
        for connection in HAND_CONNECTIONS:
            lm1 = hand_landmarks[connection[0]]
            lm2 = hand_landmarks[connection[1]]
            pt1 = (int(lm1.x * w), int(lm1.y * h))
            pt2 = (int(lm2.x * w), int(lm2.y * h))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
            
        # Draw joints
        for lm in hand_landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 5, (255, 0, 0), cv2.FILLED)
        
    def predict_frame(self, frame):
        """Processes a single BGR frame, draws landmarks, and predicts the ISL letter."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.landmarker.detect(mp_image)
        
        prediction_text = None
        
        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                self.draw_landmarks(frame, hand_landmarks)
                
            if self.model is not None:
                features = self.extract_features(results.hand_landmarks, results.handedness)
                pred_probs = self.model.predict(features, verbose=0)
                class_idx = np.argmax(pred_probs, axis=1)[0]
                confidence = pred_probs[0][class_idx]
                
                if confidence > 0.8: # Only confident predictions
                    label_val = self.label_encoder.inverse_transform([class_idx])[0]
                    # The dataset provides integer labels 0-25. Map them to A-Z.
                    if isinstance(label_val, (int, np.integer)):
                        prediction_text = chr(int(label_val) + 65)
                    else:
                        prediction_text = str(label_val)
        
        return frame, prediction_text
