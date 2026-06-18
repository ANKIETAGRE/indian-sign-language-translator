# 🤟 Indian Sign Language Translator

A real-time Indian Sign Language (ISL) Translator that recognizes hand gestures using Computer Vision and Deep Learning, converts them into text, and generates speech output for seamless communication.

---

# 📌 Overview

Communication between hearing-impaired individuals and non-sign-language users can be challenging. This project aims to bridge that gap by translating Indian Sign Language gestures into readable text and audible speech.

The system uses MediaPipe for hand landmark detection and a Deep Neural Network for gesture classification, enabling real-time sign recognition through a webcam.

---

# 🚀 Features

### 🤟 Real-Time Sign Recognition

* Detects Indian Sign Language gestures from a webcam.
* Supports A–Z alphabet recognition.
* Provides instant predictions.

### 👋 Hand Landmark Detection

* Uses MediaPipe Hands.
* Extracts 21 hand landmarks.
* Generates 63 landmark features (x, y, z coordinates).

### 🧠 Deep Learning Classifier

* Multi-layer Perceptron (MLP) built with TensorFlow/Keras.
* Fast inference ideal for live video feeds.

### 🔊 Text-to-Speech (TTS)

* Uses `pyttsx3` for offline speech synthesis.
* Reads words aloud when you construct them.

### 🌐 Streamlit Web App

* User-friendly web interface for starting the camera and seeing translations.
