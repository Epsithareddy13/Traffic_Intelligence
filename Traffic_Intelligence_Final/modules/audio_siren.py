"""
Feature A: Audio Siren Detection & Synthetic Siren Generator
Analyzes audio spectrum to detect emergency vehicle sirens (wail / yelp patterns)
in the 600 Hz - 1800 Hz range and provides sample audio generators.
"""
import numpy as np
import scipy.io.wavfile as wavfile
from pathlib import Path
from typing import Tuple
from config import AUDIO_CONFIG, AUDIO_SAMPLES_DIR

class SirenDetector:
    """
    Spectral siren detector analyzing dominant frequency peaks and energy concentration.
    Can analyze incoming live audio chunks or pre-recorded .wav clips.
    """
    def __init__(self, sample_rate: int = AUDIO_CONFIG["SAMPLE_RATE"]):
        self.sample_rate = sample_rate
        self.freq_min = AUDIO_CONFIG["FREQ_MIN"]
        self.freq_max = AUDIO_CONFIG["FREQ_MAX"]
        self.threshold = AUDIO_CONFIG["CONFIDENCE_THRESHOLD"]
        self.history_peaks = []
        self.max_history = 15

    def analyze_chunk(self, audio_chunk: np.ndarray) -> Tuple[bool, float, float]:
        """
        Analyzes an audio slice (1D numpy array of float32 or int16).
        Returns: (is_siren_detected: bool, confidence: float, dominant_freq_hz: float)
        """
        if len(audio_chunk) < 512:
            return False, 0.0, 0.0

        # Convert to float normalized [-1, 1]
        if audio_chunk.dtype == np.int16:
            data = audio_chunk.astype(np.float32) / 32768.0
        else:
            data = audio_chunk.astype(np.float32)

        # Apply Hanning window
        windowed = data * np.hanning(len(data))

        # Real FFT
        fft_vals = np.abs(np.fft.rfft(windowed))
        freqs = np.fft.rfftfreq(len(data), d=1.0 / self.sample_rate)

        # Total energy vs Siren band energy
        total_energy = np.sum(fft_vals ** 2) + 1e-9
        siren_mask = (freqs >= self.freq_min) & (freqs <= self.freq_max)
        siren_energy = np.sum(fft_vals[siren_mask] ** 2)

        band_ratio = float(siren_energy / total_energy)

        # Find dominant peak within siren band
        siren_indices = np.where(siren_mask)[0]
        if len(siren_indices) == 0:
            return False, 0.0, 0.0

        peak_idx = siren_indices[np.argmax(fft_vals[siren_mask])]
        dominant_freq = float(freqs[peak_idx])

        # Track frequency movement (sirens sweep frequency over time)
        self.history_peaks.append(dominant_freq)
        if len(self.history_peaks) > self.max_history:
            self.history_peaks.pop(0)

        # Siren variance check: siren sweeps up and down
        std_freq = float(np.std(self.history_peaks)) if len(self.history_peaks) >= 5 else 0.0
        sweep_bonus = min(0.3, (std_freq / 250.0) * 0.3)

        confidence = min(1.0, (band_ratio * 1.3) + sweep_bonus)
        is_siren = (confidence >= self.threshold) and (dominant_freq >= self.freq_min)

        return is_siren, round(confidence, 2), round(dominant_freq, 1)

    def analyze_wav_file(self, wav_path: Path) -> Tuple[bool, float, float]:
        """Reads a .wav file and checks if a siren is present."""
        if not Path(wav_path).exists():
            return False, 0.0, 0.0
        sr, data = wavfile.read(str(wav_path))
        if len(data.shape) > 1:
            data = data[:, 0] # Use single channel
        return self.analyze_chunk(data)


def create_synthetic_siren_wav(filename: str = "ambulance_siren.wav", duration_sec: float = 5.0) -> Path:
    """
    Generates a realistic synthetic ambulance 'wail' audio file for instant testing.
    Modulates a sinusoidal carrier between 750 Hz and 1450 Hz with harmonics.
    """
    sr = AUDIO_CONFIG["SAMPLE_RATE"]
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)

    # 0.4 Hz sweep rate (wail pattern: low -> high -> low)
    sweep_rate = 0.5 # 2-second cycle
    f_carrier = 1100 + 350 * np.sin(2 * np.pi * sweep_rate * t)

    # Phase integration for instantaneous frequency
    phase = 2 * np.pi * np.cumsum(f_carrier) / sr
    signal = 0.7 * np.sin(phase) + 0.25 * np.sin(2 * phase) # Fundamental + 2nd harmonic

    # Normalize to 16-bit PCM
    signal_int16 = (signal / np.max(np.abs(signal)) * 30000).astype(np.int16)

    out_path = AUDIO_SAMPLES_DIR / filename
    wavfile.write(str(out_path), sr, signal_int16)
    return out_path

def create_synthetic_traffic_noise_wav(filename: str = "ambient_traffic.wav", duration_sec: float = 5.0) -> Path:
    """
    Generates background ambient traffic white/pink noise without sirens.
    """
    sr = AUDIO_CONFIG["SAMPLE_RATE"]
    num_samples = int(sr * duration_sec)
    noise = np.random.normal(0, 0.15, num_samples)
    noise_int16 = (noise / np.max(np.abs(noise)) * 18000).astype(np.int16)

    out_path = AUDIO_SAMPLES_DIR / filename
    wavfile.write(str(out_path), sr, noise_int16)
    return out_path
