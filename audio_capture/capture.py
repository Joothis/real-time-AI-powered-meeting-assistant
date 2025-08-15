import pyaudio

class AudioCapture:
    def __init__(self, chunk_size=1024, sample_format=pyaudio.paInt16, channels=1, fs=44100):
        self.chunk_size = chunk_size
        self.sample_format = sample_format
        self.channels = channels
        self.fs = fs
        self.p = pyaudio.PyAudio()
        self.stream = None

    def start(self):
        self.stream = self.p.open(format=self.sample_format,
                                channels=self.channels,
                                rate=self.fs,
                                frames_per_buffer=self.chunk_size,
                                input=True)

    def stop(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()

    def read_chunk(self):
        if self.stream:
            return self.stream.read(self.chunk_size)
        return None
