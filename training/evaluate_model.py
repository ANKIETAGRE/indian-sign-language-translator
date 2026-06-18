import os
import sys
import numpy as np
from keras.models import load_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processing.data_loader import load_data, get_features_and_labels
from data_processing.preprocess import preprocess_data

def evaluate():
    dataset_path = 'dataset/isl_landmarks.csv'
    model_path = 'models/isl_model.h5'
    encoder_path = 'models/label_encoder.pkl'
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Train the model first.")
        return
        
    print("Loading data and model...")
    df = load_data(dataset_path)
    X, Y = get_features_and_labels(df)
    
    _, _, X_test, _, _, Y_test, _ = preprocess_data(X, Y)
    
    model = load_model(model_path)
    with open(encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
        
    print("Evaluating on test set...")
    Y_pred_probs = model.predict(X_test)
    Y_pred = np.argmax(Y_pred_probs, axis=1)
    Y_true = np.argmax(Y_test, axis=1)
    
    accuracy = accuracy_score(Y_true, Y_pred)
    precision = precision_score(Y_true, Y_pred, average='weighted')
    recall = recall_score(Y_true, Y_pred, average='weighted')
    f1 = f1_score(Y_true, Y_pred, average='weighted')
    
    print("-" * 30)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("-" * 30)
    
    print("Confusion Matrix:")
    print(confusion_matrix(Y_true, Y_pred))

if __name__ == '__main__':
    evaluate()
