from audio_capture.capture import AudioCapture
import time

def main():
    print("Starting audio capture...")
    audio_capture = AudioCapture()
    audio_capture.start()

    try:
        while True:
            chunk = audio_capture.read_chunk()
            if chunk:
                print(f"Read chunk of size: {len(chunk)}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("Stopping audio capture...")
        audio_capture.stop()

if __name__ == "__main__":
    main()