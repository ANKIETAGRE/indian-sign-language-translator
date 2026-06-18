import os
import sys
import pickle
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.callbacks import EarlyStopping, ModelCheckpoint

# Add parent directory to path so we can import data_processing
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processing.data_loader import load_data, get_features_and_labels
from data_processing.preprocess import preprocess_data

def build_model(input_shape, num_classes):
    """Builds the deep neural network architecture."""
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_shape,)),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def main():
    dataset_path = 'dataset/isl_landmarks.csv'
    model_save_path = 'models/isl_model.h5'
    encoder_save_path = 'models/label_encoder.pkl'
    
    os.makedirs('models', exist_ok=True)
    
    print("Loading data...")
    try:
        df = load_data(dataset_path)
    except FileNotFoundError as e:
        print(e)
        return

    X, Y = get_features_and_labels(df)
    
    print("Preprocessing data...")
    X_train, X_val, X_test, Y_train, Y_val, Y_test, label_encoder = preprocess_data(X, Y)
    
    # Save the label encoder classes so we can decode predictions later
    with open(encoder_save_path, 'wb') as f:
        pickle.dump(label_encoder, f)
        
    num_classes = Y_train.shape[1]
    input_shape = X_train.shape[1]
    
    print(f"Building model... Input shape: {input_shape}, Classes: {num_classes}")
    model = build_model(input_shape, num_classes)
    model.summary()
    
    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    checkpoint = ModelCheckpoint(model_save_path, monitor='val_accuracy', save_best_only=True, verbose=1)
    
    print("Training model...")
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=100,
        batch_size=32,
        callbacks=[early_stop, checkpoint]
    )
    
    print("Training complete!")

if __name__ == '__main__':
    main()
