import asyncio
import websockets
import numpy as np
from faster_whisper import WhisperModel

print("Loading Whisper model...")
model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
print("STT Server started...")

HOST = "0.0.0.0"
PORT = 8765


async def handle_client(websocket):
    print("Pi connected")
    try:
        async for message in websocket:
            audio = np.frombuffer(message, dtype=np.float32).copy()
            if len(audio) == 0:
                continue
            print("🔄 Transcribing...")
            segments, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=True)
            text = " ".join(s.text for s in segments).strip()
            print("📝", text)
            await websocket.send(text)
    except Exception as e:
        print("Client disconnected:", e)


async def main():
    async with websockets.serve(handle_client, HOST, PORT, max_size=10 * 1024 * 1024):
        await asyncio.Future()

asyncio.run(main())
