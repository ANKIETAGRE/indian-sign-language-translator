import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical

def preprocess_data(X, Y):
    """Preprocesses the features and labels for the neural network."""
    # Encode labels to integers
    label_encoder = LabelEncoder()
    Y_encoded = label_encoder.fit_transform(Y)
    
    # One-hot encode the labels
    num_classes = len(np.unique(Y_encoded))
    Y_onehot = to_categorical(Y_encoded, num_classes=num_classes)
    
    # Split the data: 70% train, 15% validation, 15% test
    # First, split off the 30% for val/test
    X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y_onehot, test_size=0.3, random_state=42, stratify=Y_encoded)
    
    # Split the 30% equally into val and test (15% each of the original)
    X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5, random_state=42)
    
    return X_train, X_val, X_test, Y_train, Y_val, Y_test, label_encoder
