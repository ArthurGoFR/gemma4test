import collections
import requests
import sounddevice as sd
import numpy as np
import torch
import re
import json
import threading
import queue
import time
from piper import PiperVoice
from faster_whisper import WhisperModel
from pynput import keyboard

# --- Config ---
OLLAMA_MODEL  = "gemma4:26b"
OLLAMA_URL    = "http://localhost:11434/api/chat"
PIPER_MODEL   = "fr_FR-upmc-medium.onnx"  # multi-speaker : jessica(0) / pierre(1)
PIPER_SPEAKER = 1                          # pierre (homme)
SPEED         = 1.2
OUTPUT_DEVICE = 4   # Bose QC Headphones (sortie)
MIC_DEVICE    = 1   # WO Mic Device (smartphone)
MIC_RATE      = 16_000  # Whisper attend du 16 kHz

STT_MODEL   = "large-v3"
STT_DEVICE  = "cpu"
STT_COMPUTE = "int8"

SENTENCE_END           = re.compile(r'(?<=[.!?…])\s+')
MAX_WORDS_BEFORE_FLUSH = 30

# --- Init TTS ---
print(f"Chargement de Piper ({PIPER_MODEL})...")
tts_pipeline = PiperVoice.load(PIPER_MODEL)
SAMPLE_RATE = tts_pipeline.config.sample_rate
print(f"Piper prêt. Sample rate : {SAMPLE_RATE} Hz")

# --- Init STT ---
print("Chargement de Whisper large-v3 (CPU)...")
stt_model = WhisperModel(STT_MODEL, device=STT_DEVICE, compute_type=STT_COMPUTE)
print("Whisper prêt.")

history          = []
stop_event       = threading.Event()
user_input_queue = queue.Queue()

# --- Enregistrement micro ---
recording        = False
recorded_frames  = []

def start_recording():
    global recording, recorded_frames
    if recording:
        return
    recorded_frames = []
    recording = True
    print("\n[Enregistrement... appuie sur Espace pour envoyer]", end="", flush=True)

def stop_and_transcribe():
    global recording
    if not recording:
        return
    recording = False
    print(" [Transcription...]", end="", flush=True)
    if not recorded_frames:
        return
    audio = np.concatenate(recorded_frames).flatten()
    if np.abs(audio).max() > 0:
        audio = audio / np.abs(audio).max()
    segments, _ = stt_model.transcribe(audio, language="fr", beam_size=5)
    text = " ".join(s.text for s in segments).strip()
    if text:
        print(f"\nToi (voix) : {text}")
        user_input_queue.put(text)
    else:
        print("\n[rien compris]")

def mic_callback(indata, frames, time_info, status):
    if recording:
        recorded_frames.append(indata.copy())

mic_stream = sd.InputStream(
    samplerate=MIC_RATE, channels=1, dtype="float32",
    device=MIC_DEVICE, callback=mic_callback, blocksize=1024,
)
mic_stream.start()

# --- Clavier ---
def on_press(key):
    try:
        if key.char == 'p':
            stop_event.set()
    except AttributeError:
        if key == keyboard.Key.space:
            if not recording:
                start_recording()
            else:
                threading.Thread(target=stop_and_transcribe, daemon=True).start()

def on_release(key):
    pass

keyboard.Listener(on_press=on_press, on_release=on_release, daemon=True).start()

# --- Saisie texte (thread séparé pour ne pas bloquer) ---
def stdin_thread():
    while True:
        try:
            line = input()
            if line.strip():
                user_input_queue.put(line.strip())
        except EOFError:
            break

threading.Thread(target=stdin_thread, daemon=True).start()


# --- Nettoyage texte ---
def clean_text(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*",     r"\1", text)
    text = re.sub(r"`(.+?)`",        r"\1", text)
    text = re.sub(r"#{1,6}\s",       "",    text)
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    text = re.sub(r"\n{2,}",         ". ",  text)
    text = re.sub(r"[*_~|]",         "",    text)
    return text.strip()


# --- Synthèse audio ---
def make_audio(text: str) -> np.ndarray | None:
    from piper.config import SynthesisConfig
    chunks = list(tts_pipeline.synthesize(
        text, syn_config=SynthesisConfig(length_scale=1.0 / SPEED, speaker_id=PIPER_SPEAKER)
    ))
    if not chunks:
        return None
    return np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)


# --- Pipeline principal : Gemma + Kokoro ---
def chat_and_speak(user_message: str) -> str:
    history.append({"role": "user", "content": user_message})
    stop_event.clear()

    tts_queue   = queue.Queue()
    reply_parts = []

    audio_deque = collections.deque()
    audio_lock  = threading.Lock()
    cur_chunk   = [np.array([], dtype=np.float32)]
    cur_pos     = [0]

    def audio_callback(outdata, frames, time_info, status):
        outdata.fill(0)
        offset, remaining = 0, frames
        while remaining > 0:
            if cur_pos[0] >= len(cur_chunk[0]):
                with audio_lock:
                    if audio_deque:
                        cur_chunk[0] = audio_deque.popleft()
                        cur_pos[0] = 0
                    else:
                        break
            n = min(len(cur_chunk[0]) - cur_pos[0], remaining)
            outdata[offset:offset+n, 0] = cur_chunk[0][cur_pos[0]:cur_pos[0]+n]
            cur_pos[0] += n
            offset     += n
            remaining  -= n

    stream = sd.OutputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32",
        device=OUTPUT_DEVICE, callback=audio_callback, blocksize=2048,
    )
    stream.start()

    def stream_thread():
        response = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "messages": history,
            "stream": True,
            "think": False,
        }, stream=True)

        buffer = ""
        print("Gemma : ", end="", flush=True)

        for line in response.iter_lines():
            if stop_event.is_set():
                break
            if not line:
                continue
            data  = json.loads(line)
            chunk = data.get("message", {}).get("content", "")
            print(chunk, end="", flush=True)
            reply_parts.append(chunk)
            buffer += chunk

            parts = SENTENCE_END.split(buffer)
            if len(parts) > 1:
                for sentence in parts[:-1]:
                    s = clean_text(sentence)
                    if s:
                        tts_queue.put(s)
                buffer = parts[-1]
            elif len(buffer.split()) >= MAX_WORDS_BEFORE_FLUSH:
                s = clean_text(buffer)
                if s:
                    tts_queue.put(s)
                buffer = ""

            if data.get("done"):
                break

        print()
        if not stop_event.is_set():
            s = clean_text(buffer)
            if s:
                tts_queue.put(s)
        tts_queue.put(None)

    def tts_thread():
        while True:
            try:
                text = tts_queue.get(timeout=0.1)
            except queue.Empty:
                if stop_event.is_set():
                    return
                continue
            if text is None or stop_event.is_set():
                return
            audio = make_audio(text)
            if audio is not None and not stop_event.is_set():
                with audio_lock:
                    audio_deque.append(audio)

    t1 = threading.Thread(target=stream_thread, daemon=True)
    t2 = threading.Thread(target=tts_thread,    daemon=True)
    t1.start(); t2.start()
    t1.join();  t2.join()

    while not stop_event.is_set():
        with audio_lock:
            done = len(audio_deque) == 0 and cur_pos[0] >= len(cur_chunk[0])
        if done:
            break
        time.sleep(0.05)

    stream.stop()
    stream.close()

    full_reply = "".join(reply_parts)
    history.append({"role": "assistant", "content": full_reply})
    return full_reply


# --- Boucle principale ---
print("\n=== Chat vocal avec Gemma 4 + Kokoro TTS + Whisper STT ===")
print("Espace pour démarrer/arrêter l'enregistrement | P pour couper | 'quit' pour quitter\n")

while True:
    try:
        user_input = user_input_queue.get()
    except KeyboardInterrupt:
        print("\nAu revoir !")
        break

    if user_input.lower() in ("quit", "exit", "q"):
        print("Au revoir !")
        mic_stream.stop()
        break

    chat_and_speak(user_input)
