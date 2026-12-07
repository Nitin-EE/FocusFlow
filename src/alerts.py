import subprocess
import winsound
import io
import wave
import struct
import numpy as np


class AlertManager:
    def __init__(self, cooldown_sec=5.0):
        self.cooldown_sec = cooldown_sec
        self.last_alert_time = 0.0
        self.beep_wav = self._create_beep_wav()

    def _create_beep_wav(self, freq=1400, duration_ms=350, sample_rate=44100):
        num_samples = int(sample_rate * (duration_ms / 1000.0))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            frames = bytearray()
            for i in range(num_samples):
                val = int(32767 * 0.8 * np.sin(2 * np.pi * freq * i / sample_rate))
                frames.extend(struct.pack("<h", val))
            wav_file.writeframes(bytes(frames))
        return buf.getvalue()

    def trigger_voice(self, message, current_time):
        if current_time - self.last_alert_time >= self.cooldown_sec:
            ps_cmd = (
                f'Add-Type -AssemblyName System.Speech; '
                f'$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
                f'$synth.Rate = 1; '
                f'$synth.Speak("{message}");'
            )
            subprocess.Popen(["powershell", "-WindowStyle", "Hidden", "-Command", ps_cmd])
            self.last_alert_time = current_time

    def trigger_beep(self):
        winsound.PlaySound(self.beep_wav, winsound.SND_MEMORY | winsound.SND_ASYNC)
