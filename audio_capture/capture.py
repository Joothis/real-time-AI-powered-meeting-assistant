#!/usr/bin/env python3
"""
Enhanced Audio Capture System
Features: WebRTC integration, noise reduction, voice activity detection
"""

import pyaudio
import numpy as np
import webrtcvad
import collections
import threading
import queue
import time
import logging
from typing import Optional, Callable, List, Tuple
import wave
import io
from scipy import signal
import noisereduce as nr

logger = logging.getLogger(__name__)

class VoiceActivityDetector:
    """Voice Activity Detection using WebRTC VAD"""
    
    def __init__(self, aggressiveness: int = 3, sample_rate: int = 16000):
        """
        Initialize VAD
        
        Args:
            aggressiveness: VAD aggressiveness (0-3, higher = more aggressive)
            sample_rate: Audio sample rate (8000, 16000, 32000, or 48000)
        """
        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = sample_rate
        
        # Frame duration options: 10ms, 20ms, 30ms
        self.frame_duration_ms = 30
        self.frame_size = int(sample_rate * self.frame_duration_ms / 1000)
        
        # Voice activity buffers
        self.speech_frames = collections.deque(maxlen=50)  # ~1.5 seconds at 30ms frames
        self.silence_frames = collections.deque(maxlen=10)  # ~300ms
        
    def is_speech(self, audio_frame: bytes) -> bool:
        """
        Determine if audio frame contains speech
        
        Args:
            audio_frame: Raw audio bytes (16-bit PCM)
            
        Returns:
            True if frame contains speech
        """
        try:
            # Ensure frame is correct size
            expected_bytes = self.frame_size * 2  # 16-bit = 2 bytes per sample
            if len(audio_frame) != expected_bytes:
                return False
                
            return self.vad.is_speech(audio_frame, self.sample_rate)
            
        except Exception as e:
            logger.warning(f"VAD error: {e}")
            return False
    
    def process_audio_chunk(self, audio_chunk: bytes) -> Tuple[bool, List[bytes]]:
        """
        Process larger audio chunk and return speech status and frames
        
        Args:
            audio_chunk: Raw audio data
            
        Returns:
            Tuple of (has_speech, speech_frames)
        """
        frames = []
        chunk_has_speech = False
        
        # Split chunk into VAD-compatible frames
        frame_bytes = self.frame_size * 2
        for i in range(0, len(audio_chunk), frame_bytes):
            frame = audio_chunk[i:i + frame_bytes]
            if len(frame) == frame_bytes:
                is_speech = self.is_speech(frame)
                frames.append(frame)
                
                if is_speech:
                    self.speech_frames.append(frame)
                    chunk_has_speech = True
                else:
                    self.silence_frames.append(frame)
        
        return chunk_has_speech, frames
    
    def get_speech_probability(self) -> float:
        """Get probability of recent speech activity (0.0 to 1.0)"""
        if not self.speech_frames:
            return 0.0
            
        recent_frames = list(self.speech_frames)[-20:]  # Last 20 frames
        speech_count = sum(1 for frame in recent_frames if self.is_speech(frame))
        
        return speech_count / len(recent_frames) if recent_frames else 0.0

class NoiseReducer:
    """Audio noise reduction using spectral gating"""
    
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.noise_profile = None
        self.adaptation_rate = 0.1
        
    def reduce_noise(self, audio_data: np.ndarray, stationary: bool = True) -> np.ndarray:
        """
        Reduce noise in audio data
        
        Args:
            audio_data: Audio samples as numpy array
            stationary: Whether noise is stationary
            
        Returns:
            Noise-reduced audio
        """
        try:
            # Use noisereduce library for spectral gating
            reduced_noise = nr.reduce_noise(
                y=audio_data, 
                sr=self.sample_rate,
                stationary=stationary,
                prop_decrease=0.8
            )
            return reduced_noise
            
        except Exception as e:
            logger.warning(f"Noise reduction error: {e}")
            return audio_data
    
    def adaptive_filter(self, audio_data: np.ndarray) -> np.ndarray:
        """Apply adaptive noise filtering"""
        # Simple high-pass filter to remove low-frequency noise
        try:
            # Design high-pass filter (removes frequencies below 80Hz)
            sos = signal.butter(4, 80, btype='high', fs=self.sample_rate, output='sos')
            filtered_audio = signal.sosfilt(sos, audio_data)
            return filtered_audio.astype(audio_data.dtype)
            
        except Exception as e:
            logger.warning(f"Adaptive filter error: {e}")
            return audio_data

class AudioBuffer:
    """Circular audio buffer with smart chunking"""
    
    def __init__(self, max_duration_seconds: float = 30.0, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.max_samples = int(max_duration_seconds * sample_rate)
        self.buffer = np.zeros(self.max_samples, dtype=np.int16)
        self.write_position = 0
        self.samples_written = 0
        self.lock = threading.Lock()
        
    def add_audio(self, audio_data: np.ndarray):
        """Add audio data to the circular buffer"""
        with self.lock:
            data_length = len(audio_data)
            
            # Handle buffer wraparound
            if self.write_position + data_length <= self.max_samples:
                self.buffer[self.write_position:self.write_position + data_length] = audio_data
            else:
                # Split write across buffer boundary
                first_part_length = self.max_samples - self.write_position
                second_part_length = data_length - first_part_length
                
                self.buffer[self.write_position:] = audio_data[:first_part_length]
                self.buffer[:second_part_length] = audio_data[first_part_length:]
            
            self.write_position = (self.write_position + data_length) % self.max_samples
            self.samples_written += data_length
    
    def get_recent_audio(self, duration_seconds: float) -> np.ndarray:
        """Get recent audio from buffer"""
        with self.lock:
            samples_needed = int(duration_seconds * self.sample_rate)
            samples_needed = min(samples_needed, self.samples_written, self.max_samples)
            
            if samples_needed == 0:
                return np.array([], dtype=np.int16)
            
            # Calculate start position
            start_position = (self.write_position - samples_needed) % self.max_samples
            
            if start_position + samples_needed <= self.max_samples:
                return self.buffer[start_position:start_position + samples_needed].copy()
            else:
                # Handle wraparound
                first_part = self.buffer[start_position:].copy()
                second_part = self.buffer[:samples_needed - len(first_part)].copy()
                return np.concatenate([first_part, second_part])

class EnhancedAudioCapture:
    """Enhanced audio capture with VAD, noise reduction, and smart buffering"""
    
    def __init__(
        self,
        chunk_size: int = 1024,
        sample_format: int = pyaudio.paInt16,
        channels: int = 1,
        sample_rate: int = 44100,
        enable_vad: bool = True,
        enable_noise_reduction: bool = True,
        vad_aggressiveness: int = 2,
        callback: Optional[Callable] = None
    ):
        self.chunk_size = chunk_size
        self.sample_format = sample_format
        self.channels = channels
        self.sample_rate = sample_rate
        self.enable_vad = enable_vad
        self.enable_noise_reduction = enable_noise_reduction
        
        # PyAudio setup
        self.p = pyaudio.PyAudio()
        self.stream = None
        
        # Audio processing components
        if enable_vad:
            # VAD works best at 16kHz
            vad_sample_rate = min(sample_rate, 16000)
            self.vad = VoiceActivityDetector(vad_aggressiveness, vad_sample_rate)
        else:
            self.vad = None
            
        if enable_noise_reduction:
            self.noise_reducer = NoiseReducer(sample_rate)
        else:
            self.noise_reducer = None
        
        # Audio buffer
        self.audio_buffer = AudioBuffer(max_duration_seconds=60.0, sample_rate=sample_rate)
        
        # Processing queues
        self.raw_audio_queue = queue.Queue(maxsize=100)
        self.processed_audio_queue = queue.Queue(maxsize=50)
        
        # Control flags
        self.is_running = False
        self.processing_thread = None
        
        # Callback for real-time audio events
        self.audio_callback = callback
        
        # Statistics
        self.stats = {
            'total_chunks': 0,
            'speech_chunks': 0,
            'silence_chunks': 0,
            'processing_time': 0.0
        }
    
    def list_audio_devices(self):
        """List available audio input devices"""
        devices = []
        for i in range(self.p.get_device_count()):
            device_info = self.p.get_device_info_by_index(i)
            if device_info['maxInputChannels'] > 0:
                devices.append({
                    'index': i,
                    'name': device_info['name'],
                    'sample_rate': device_info['defaultSampleRate'],
                    'channels': device_info['maxInputChannels']
                })
        return devices
    
    def start(self, device_index: Optional[int] = None):
        """Start audio capture"""
        try:
            self.stream = self.p.open(
                format=self.sample_format,
                channels=self.channels,
                rate=self.sample_rate,
                frames_per_buffer=self.chunk_size,
                input=True,
                input_device_index=device_index,
                stream_callback=self._audio_callback if self.audio_callback else None
            )
            
            self.is_running = True
            
            # Start processing thread
            self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
            self.processing_thread.start()
            
            logger.info(f"Audio capture started: {self.sample_rate}Hz, {self.channels} channels")
            
        except Exception as e:
            logger.error(f"Failed to start audio capture: {e}")
            raise
    
    def stop(self):
        """Stop audio capture"""
        self.is_running = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=2.0)
        
        self.p.terminate()
        logger.info("Audio capture stopped")
    
    def read_chunk(self) -> Optional[Tuple[bytes, bool, dict]]:
        """
        Read processed audio chunk
        
        Returns:
            Tuple of (audio_bytes, is_speech, metadata) or None
        """
        try:
            return self.processed_audio_queue.get_nowait()
        except queue.Empty:
            return None
    
    def get_recent_audio(self, duration_seconds: float = 5.0) -> np.ndarray:
        """Get recent audio from buffer"""
        return self.audio_buffer.get_recent_audio(duration_seconds)
    
    def get_statistics(self) -> dict:
        """Get capture and processing statistics"""
        stats = self.stats.copy()
        if stats['total_chunks'] > 0:
            stats['speech_ratio'] = stats['speech_chunks'] / stats['total_chunks']
            stats['avg_processing_time'] = stats['processing_time'] / stats['total_chunks']
        else:
            stats['speech_ratio'] = 0.0
            stats['avg_processing_time'] = 0.0
        
        if self.vad:
            stats['speech_probability'] = self.vad.get_speech_probability()
        
        return stats
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """PyAudio stream callback"""
        if self.is_running and not self.raw_audio_queue.full():
            self.raw_audio_queue.put((in_data, time.time()))
        
        return (in_data, pyaudio.paContinue)
    
    def _processing_loop(self):
        """Main audio processing loop"""
        logger.info("Audio processing loop started")
        
        while self.is_running:
            try:
                # Read from PyAudio stream if no callback
                if not self.audio_callback:
                    if self.stream and self.stream.is_active():
                        audio_data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                        timestamp = time.time()
                        self.raw_audio_queue.put((audio_data, timestamp))
                
                # Process queued audio
                try:
                    audio_data, timestamp = self.raw_audio_queue.get(timeout=0.1)
                    self._process_audio_chunk(audio_data, timestamp)
                except queue.Empty:
                    continue
                    
            except Exception as e:
                logger.error(f"Processing loop error: {e}")
                time.sleep(0.1)
        
        logger.info("Audio processing loop ended")
    
    def _process_audio_chunk(self, audio_data: bytes, timestamp: float):
        """Process a single audio chunk"""
        start_time = time.time()
        
        # Convert to numpy array
        audio_array = np.frombuffer(audio_data, dtype=np.int16)
        
        # Add to buffer
        self.audio_buffer.add_audio(audio_array)
        
        # Voice Activity Detection
        is_speech = True  # Default if VAD disabled
        vad_metadata = {}
        
        if self.vad and self.enable_vad:
            # Resample for VAD if needed
            if self.sample_rate != 16000:
                # Simple decimation for VAD (not ideal but functional)
                decimation_factor = self.sample_rate // 16000
                vad_audio = audio_array[::decimation_factor]
                vad_audio_bytes = vad_audio.astype(np.int16).tobytes()
            else:
                vad_audio_bytes = audio_data
            
            is_speech, speech_frames = self.vad.process_audio_chunk(vad_audio_bytes)
            vad_metadata = {
                'speech_probability': self.vad.get_speech_probability(),
                'speech_frames': len(speech_frames)
            }
        
        # Noise Reduction
        processed_audio = audio_array
        if self.noise_reducer and self.enable_noise_reduction and is_speech:
            # Apply noise reduction only to speech segments
            audio_float = audio_array.astype(np.float32) / 32768.0
            reduced_audio = self.noise_reducer.reduce_noise(audio_float)
            
            # Apply adaptive filtering
            filtered_audio = self.noise_reducer.adaptive_filter(reduced_audio)
            
            # Convert back to int16
            processed_audio = (filtered_audio * 32768.0).astype(np.int16)
        
        # Prepare processed chunk
        processed_bytes = processed_audio.tobytes()
        
        # Metadata
        metadata = {
            'timestamp': timestamp,
            'sample_rate': self.sample_rate,
            'channels': self.channels,
            'chunk_size': len(processed_bytes),
            'is_speech': is_speech,
            'processing_time': time.time() - start_time,
            'vad_metadata': vad_metadata
        }
        
        # Update statistics
        self.stats['total_chunks'] += 1
        if is_speech:
            self.stats['speech_chunks'] += 1
        else:
            self.stats['silence_chunks'] += 1
        self.stats['processing_time'] += metadata['processing_time']
        
        # Add to processed queue
        if not self.processed_audio_queue.full():
            self.processed_audio_queue.put((processed_bytes, is_speech, metadata))
        
        # Call external callback if provided
        if self.audio_callback:
            try:
                self.audio_callback(processed_bytes, is_speech, metadata)
            except Exception as e:
                logger.warning(f"Audio callback error: {e}")

class AudioFileCapture:
    """Capture audio from files for testing and batch processing"""
    
    def __init__(self, file_path: str, chunk_duration_ms: int = 50):
        self.file_path = file_path
        self.chunk_duration_ms = chunk_duration_ms
        self.is_running = False
        
        # Load audio file
        self.audio_data, self.sample_rate = self._load_audio_file()
        self.current_position = 0
        
        # Calculate chunk size
        self.chunk_size = int(self.sample_rate * chunk_duration_ms / 1000)
        
    def _load_audio_file(self) -> Tuple[np.ndarray, int]:
        """Load audio file and convert to appropriate format"""
        try:
            # Try to load with wave first
            if self.file_path.endswith('.wav'):
                with wave.open(self.file_path, 'rb') as wav_file:
                    frames = wav_file.readframes(-1)
                    sample_rate = wav_file.getframerate()
                    channels = wav_file.getnchannels()
                    
                    audio_data = np.frombuffer(frames, dtype=np.int16)
                    if channels > 1:
                        # Convert to mono by taking first channel
                        audio_data = audio_data[::channels]
                    
                    return audio_data, sample_rate
            else:
                # Try to use scipy for other formats
                from scipy.io import wavfile
                sample_rate, audio_data = wavfile.read(self.file_path)
                
                if audio_data.dtype != np.int16:
                    # Convert to int16
                    if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
                        audio_data = (audio_data * 32767).astype(np.int16)
                    else:
                        audio_data = audio_data.astype(np.int16)
                
                # Convert to mono if stereo
                if len(audio_data.shape) > 1:
                    audio_data = audio_data[:, 0]
                
                return audio_data, sample_rate
                
        except Exception as e:
            logger.error(f"Failed to load audio file {self.file_path}: {e}")
            raise
    
    def start(self):
        """Start file-based audio capture"""
        self.is_running = True
        self.current_position = 0
        logger.info(f"Started file capture: {self.file_path}")
    
    def stop(self):
        """Stop file-based audio capture"""
        self.is_running = False
        logger.info("File capture stopped")
    
    def read_chunk(self) -> Optional[bytes]:
        """Read next chunk from audio file"""
        if not self.is_running or self.current_position >= len(self.audio_data):
            return None
        
        # Get next chunk
        end_position = min(self.current_position + self.chunk_size, len(self.audio_data))
        chunk = self.audio_data[self.current_position:end_position]
        self.current_position = end_position
        
        # Pad chunk if necessary
        if len(chunk) < self.chunk_size:
            chunk = np.pad(chunk, (0, self.chunk_size - len(chunk)), 'constant')
        
        return chunk.tobytes()
    
    def get_progress(self) -> float:
        """Get playback progress (0.0 to 1.0)"""
        if len(self.audio_data) == 0:
            return 1.0
        return self.current_position / len(self.audio_data)
    
    def get_duration(self) -> float:
        """Get total duration in seconds"""
        return len(self.audio_data) / self.sample_rate if self.sample_rate > 0 else 0.0

class WebRTCAudioCapture:
    """WebRTC-enabled audio capture with browser integration"""
    
    def __init__(self, port: int = 8080):
        self.port = port
        self.audio_queue = queue.Queue()
        self.is_running = False
        
    def start_web_server(self):
        """Start web server for WebRTC audio capture"""
        # This would integrate with a web framework like Flask/FastAPI
        # For brevity, showing the concept
        
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>WebRTC Audio Capture</title>
        </head>
        <body>
            <h1>AI Meeting Assistant - WebRTC Capture</h1>
            <button id="startBtn">Start Recording</button>
            <button id="stopBtn">Stop Recording</button>
            <div id="status">Ready</div>
            
            <script>
                let mediaRecorder;
                let websocket;
                
                document.getElementById('startBtn').onclick = async () => {
                    try {
                        const stream = await navigator.mediaDevices.getUserMedia({ 
                            audio: {
                                sampleRate: 44100,
                                channelCount: 1,
                                echoCancellation: true,
                                noiseSuppression: true,
                                autoGainControl: true
                            } 
                        });
                        
                        websocket = new WebSocket('ws://localhost:8081');
                        
                        mediaRecorder = new MediaRecorder(stream, {
                            mimeType: 'audio/webm;codecs=opus'
                        });
                        
                        mediaRecorder.ondataavailable = (event) => {
                            if (event.data.size > 0 && websocket.readyState === WebSocket.OPEN) {
                                websocket.send(event.data);
                            }
                        };
                        
                        mediaRecorder.start(100); // 100ms chunks
                        document.getElementById('status').textContent = 'Recording...';
                        
                    } catch (err) {
                        console.error('Error accessing microphone:', err);
                    }
                };
                
                document.getElementById('stopBtn').onclick = () => {
                    if (mediaRecorder) {
                        mediaRecorder.stop();
                        websocket.close();
                        document.getElementById('status').textContent = 'Stopped';
                    }
                };
            </script>
        </body>
        </html>
        """
        
        return html_content

class AudioQualityMonitor:
    """Monitor and analyze audio quality metrics"""
    
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.quality_history = collections.deque(maxlen=100)
        
    def analyze_chunk(self, audio_data: np.ndarray) -> dict:
        """Analyze audio quality metrics"""
        metrics = {}
        
        try:
            # RMS (Root Mean Square) - volume level
            rms = np.sqrt(np.mean(audio_data.astype(np.float32) ** 2))
            metrics['rms'] = float(rms)
            metrics['db'] = 20 * np.log10(rms + 1e-10)  # Avoid log(0)
            
            # Zero crossing rate - indicates speech vs noise
            zero_crossings = np.sum(np.diff(np.sign(audio_data)) != 0)
            metrics['zero_crossing_rate'] = zero_crossings / len(audio_data)
            
            # Signal-to-noise ratio estimate
            signal_power = np.var(audio_data.astype(np.float32))
            noise_floor = np.percentile(np.abs(audio_data), 10)  # Bottom 10% as noise estimate
            snr = 10 * np.log10(signal_power / (noise_floor ** 2 + 1e-10))
            metrics['snr_estimate'] = float(snr)
            
            # Clipping detection
            max_val = np.max(np.abs(audio_data))
            clipping_ratio = np.sum(np.abs(audio_data) >= 32700) / len(audio_data)
            metrics['max_amplitude'] = int(max_val)
            metrics['clipping_ratio'] = float(clipping_ratio)
            
            # Spectral features (basic)
            fft = np.fft.fft(audio_data.astype(np.float32))
            magnitude_spectrum = np.abs(fft[:len(fft)//2])
            
            # Spectral centroid (brightness measure)
            freqs = np.fft.fftfreq(len(audio_data), 1/self.sample_rate)[:len(fft)//2]
            spectral_centroid = np.sum(freqs * magnitude_spectrum) / (np.sum(magnitude_spectrum) + 1e-10)
            metrics['spectral_centroid'] = float(spectral_centroid)
            
            # Quality score (0-100)
            quality_score = self._calculate_quality_score(metrics)
            metrics['quality_score'] = quality_score
            
            # Add to history
            self.quality_history.append(metrics)
            
        except Exception as e:
            logger.warning(f"Quality analysis error: {e}")
            metrics = {'quality_score': 50}  # Default neutral score
        
        return metrics
    
    def _calculate_quality_score(self, metrics: dict) -> float:
        """Calculate overall quality score (0-100)"""
        score = 50.0  # Start with neutral
        
        # Penalize clipping
        if metrics['clipping_ratio'] > 0.01:  # >1% clipping
            score -= 30
        
        # Reward good SNR
        snr = metrics.get('snr_estimate', 0)
        if snr > 20:
            score += 20
        elif snr > 10:
            score += 10
        elif snr < 5:
            score -= 20
        
        # Check amplitude levels
        db = metrics.get('db', -60)
        if -20 <= db <= -3:  # Good range
            score += 15
        elif db > -3:  # Too loud
            score -= 10
        elif db < -40:  # Too quiet
            score -= 15
        
        # Zero crossing rate (speech indicator)
        zcr = metrics.get('zero_crossing_rate', 0)
        if 0.1 <= zcr <= 0.3:  # Good for speech
            score += 10
        
        return max(0, min(100, score))
    
    def get_quality_trends(self) -> dict:
        """Get quality trends over recent history"""
        if not self.quality_history:
            return {}
        
        recent_scores = [m['quality_score'] for m in list(self.quality_history)[-20:]]
        
        return {
            'current_quality': recent_scores[-1] if recent_scores else 50,
            'average_quality': np.mean(recent_scores),
            'quality_trend': np.polyfit(range(len(recent_scores)), recent_scores, 1)[0] if len(recent_scores) > 1 else 0,
            'samples': len(self.quality_history)
        }

# Integration example
class SmartAudioCapture:
    """High-level audio capture with all enhancements"""
    
    def __init__(self, config: dict = None):
        self.config = config or self._get_default_config()
        
        # Initialize components
        self.enhanced_capture = EnhancedAudioCapture(
            chunk_size=self.config['chunk_size'],
            sample_rate=self.config['sample_rate'],
            channels=self.config['channels'],
            enable_vad=self.config['enable_vad'],
            enable_noise_reduction=self.config['enable_noise_reduction'],
            vad_aggressiveness=self.config['vad_aggressiveness']
        )
        
        self.quality_monitor = AudioQualityMonitor(self.config['sample_rate'])
        
        # Event handlers
        self.on_speech_detected = None
        self.on_silence_detected = None
        self.on_quality_change = None
        
    def _get_default_config(self) -> dict:
        """Get default configuration"""
        return {
            'chunk_size': 1024,
            'sample_rate': 44100,
            'channels': 1,
            'enable_vad': True,
            'enable_noise_reduction': True,
            'vad_aggressiveness': 2,
            'quality_threshold': 60
        }
    
    def start_capture(self, device_index: Optional[int] = None):
        """Start smart audio capture"""
        self.enhanced_capture.start(device_index)
        logger.info("Smart audio capture started")
    
    def stop_capture(self):
        """Stop audio capture"""
        self.enhanced_capture.stop()
        logger.info("Smart audio capture stopped")
    
    def process_audio_stream(self):
        """Main processing loop with smart features"""
        while self.enhanced_capture.is_running:
            chunk_data = self.enhanced_capture.read_chunk()
            
            if chunk_data:
                audio_bytes, is_speech, metadata = chunk_data
                
                # Convert to numpy for analysis
                audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
                
                # Quality analysis
                quality_metrics = self.quality_monitor.analyze_chunk(audio_array)
                
                # Combine metadata
                full_metadata = {**metadata, **quality_metrics}
                
                # Event handling
                if is_speech and self.on_speech_detected:
                    self.on_speech_detected(audio_bytes, full_metadata)
                elif not is_speech and self.on_silence_detected:
                    self.on_silence_detected(audio_bytes, full_metadata)
                
                # Quality change events
                if (quality_metrics['quality_score'] < self.config['quality_threshold'] and 
                    self.on_quality_change):
                    self.on_quality_change(quality_metrics)
            
            time.sleep(0.01)  # Small delay
    
    def get_comprehensive_status(self) -> dict:
        """Get comprehensive capture status"""
        capture_stats = self.enhanced_capture.get_statistics()
        quality_trends = self.quality_monitor.get_quality_trends()
        
        return {
            'capture_statistics': capture_stats,
            'quality_trends': quality_trends,
            'is_running': self.enhanced_capture.is_running,
            'configuration': self.config
        }

# Usage example
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    def speech_handler(audio_bytes, metadata):
        print(f"Speech detected! Quality: {metadata['quality_score']:.1f}, "
              f"SNR: {metadata['snr_estimate']:.1f} dB")
    
    def silence_handler(audio_bytes, metadata):
        print(f"Silence detected. Quality: {metadata['quality_score']:.1f}")
    
    def quality_handler(quality_metrics):
        print(f"⚠️ Quality issue: Score = {quality_metrics['quality_score']:.1f}")
    
    # Initialize smart capture
    capture = SmartAudioCapture()
    capture.on_speech_detected = speech_handler
    capture.on_silence_detected = silence_handler
    capture.on_quality_change = quality_handler
    
    try:
        print("Starting smart audio capture...")
        print("Available devices:")
        for device in capture.enhanced_capture.list_audio_devices():
            print(f"  {device['index']}: {device['name']}")
        
        capture.start_capture()
        
        # Start processing in a separate thread
        processing_thread = threading.Thread(target=capture.process_audio_stream)
        processing_thread.daemon = True
        processing_thread.start()
        
        # Monitor status
        while True:
            time.sleep(5)
            status = capture.get_comprehensive_status()
            print(f"\nStatus: {status['capture_statistics']['total_chunks']} chunks, "
                  f"Quality: {status['quality_trends'].get('current_quality', 0):.1f}")
    
    except KeyboardInterrupt:
        print("\nStopping capture...")
        capture.stop_capture()
        print("Capture stopped.")