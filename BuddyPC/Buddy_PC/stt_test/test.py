import sounddevice as sd
import numpy as np
import whisper

model = whisper.load_model("tiny")

fs = 16000
chunk_duration = 3
energy_threshold = 0.01

print("🎤 Continuous listening started...\n")

while True:
    try:
        audio = sd.rec(int(chunk_duration * fs),
                       samplerate=fs,
                       channels=1,
                       dtype='float32')
        sd.wait()

        audio = np.squeeze(audio)

        audio = audio * 3.0   # amplify


        rms = np.sqrt(np.mean(audio**2))
        print("RMS:", rms)   # 👈 DEBUG LINE

        if rms < energy_threshold:
            print("Silence")
            continue

        print("🔊 Speech detected")

        result = model.transcribe(
            audio,
            fp16=False,
            language="en"
        )

        text = result["text"].strip()

        if text:
            print("📝", text)

    except KeyboardInterrupt:
        break
