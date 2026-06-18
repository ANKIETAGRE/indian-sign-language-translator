import pyttsx3
import threading

def speak(text):
    """Speaks the given text using pyttsx3 in a separate thread so it doesn't block the video stream."""
    def run_speech():
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")
            
    thread = threading.Thread(target=run_speech)
    thread.start()
