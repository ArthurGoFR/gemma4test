import base64
import collections
import json
import os
import re
import threading
import queue
import time

import numpy as np
import requests
import sounddevice as sd
from piper import PiperVoice
from piper.config import SynthesisConfig
from faster_whisper import WhisperModel
from pynput import keyboard

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# --- Config ---
OLLAMA_MODEL  = "gemma4:26b"
OLLAMA_URL    = "http://localhost:11434/api/chat"
PIPER_MODEL   = "fr_FR-upmc-medium.onnx"
PIPER_SPEAKER = 1
SPEED         = 1.2
OUTPUT_DEVICE = 4
MIC_DEVICE    = 1
MIC_RATE      = 16_000

GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]

SYSTEM_PROMPT = (
    "Tu es un assistant vocal qui aide l'utilisateur à gérer sa boîte mail Gmail. "
    "Tu peux lister les emails et lire leur contenu. "
    "Réponds toujours en français, de façon concise et naturelle à l'oral. "
    "Évite les listes à puces, préfère des phrases courtes."
)

# --- Gmail ---
def get_gmail_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", GMAIL_SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", GMAIL_SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as f:
            f.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)

def tool_list_emails(service, query="", max_results=10):
    result = service.users().messages().list(
        userId="me", q=query, maxResults=int(max_results)
    ).execute()
    messages = result.get("messages", [])
    emails = []
    for msg in messages:
        m = service.users().messages().get(
            userId="me", id=msg["id"], format="metadata",
            metadataHeaders=["Subject", "From", "Date"]
        ).execute()
        headers = {h["name"]: h["value"] for h in m["payload"]["headers"]}
        emails.append({
            "id": msg["id"],
            "subject": headers.get("Subject", "(sans sujet)"),
            "from": headers.get("From", ""),
            "date": headers.get("Date", ""),
            "snippet": m.get("snippet", ""),
        })
    return emails

def tool_get_email(service, message_id):
    m = service.users().messages().get(
        userId="me", id=message_id, format="full"
    ).execute()
    headers = {h["name"]: h["value"] for h in m["payload"]["headers"]}
    body = ""

    def extract_body(payload):
        nonlocal body
        if payload.get("mimeType") == "text/plain":
            data = payload.get("body", {}).get("data", "")
            if data:
                body += base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
        for part in payload.get("parts", []):
            extract_body(part)

    extract_body(m["payload"])
    return {
        "id": message_id,
        "subject": headers.get("Subject", ""),
        "from": headers.get("From", ""),
        "date": headers.get("Date", ""),
        "body": body[:4000],
    }

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_emails",
            "description": (
                "Liste les emails de la boîte Gmail. Accepte un filtre de recherche "
                "au format Gmail (ex: 'is:unread', 'from:boss@example.com', 'subject:facture')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Filtre Gmail (vide = derniers emails)"},
                    "max_results": {"type": "integer", "description": "Nombre max d'emails (défaut: 10)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_email",
            "description": "Récupère le contenu complet d'un email à partir de son ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string", "description": "ID de l'email"},
                },
                "required": ["message_id"],
            },
        },
    },
]

# --- Init TTS ---
print(f"Chargement de Piper ({PIPER_MODEL})...")
tts_pipeline = PiperVoice.load(PIPER_MODEL)
SAMPLE_RATE = tts_pipeline.config.sample_rate
print(f"Piper prêt. Sample rate : {SAMPLE_RATE} Hz")

# --- Init STT ---
print("Chargement de Whisper large-v3 (CPU)...")
stt_model = WhisperModel("large-v3", device="cpu", compute_type="int8")
print("Whisper prêt.")

# --- Init Gmail ---
print("Connexion Gmail...")
gmail_service = get_gmail_service()
print("Gmail prêt.")

history = [{"role": "system", "content": SYSTEM_PROMPT}]
stop_event       = threading.Event()
user_input_queue = queue.Queue()
recording        = False
recorded_frames  = []

# --- Audio helpers ---
def clean_text(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*",     r"\1", text)
    text = re.sub(r"`(.+?)`",        r"\1", text)
    text = re.sub(r"#{1,6}\s",       "",    text)
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    text = re.sub(r"\n{2,}",         ". ",  text)
    text = re.sub(r"[*_~|]",         "",    text)
    return text.strip()

def make_audio(text: str) -> np.ndarray | None:
    chunks = list(tts_pipeline.synthesize(
        text, syn_config=SynthesisConfig(length_scale=1.0 / SPEED, speaker_id=PIPER_SPEAKER)
    ))
    if not chunks:
        return None
    return np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)

def speak(text: str):
    stop_event.clear()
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

    sentences = re.split(r'(?<=[.!?…])\s+', clean_text(text))
    for sentence in sentences:
        if stop_event.is_set():
            break
        audio = make_audio(sentence)
        if audio is not None:
            with audio_lock:
                audio_deque.append(audio)

    while not stop_event.is_set():
        with audio_lock:
            done = len(audio_deque) == 0 and cur_pos[0] >= len(cur_chunk[0])
        if done:
            break
        time.sleep(0.05)

    stream.stop()
    stream.close()

# --- Enregistrement micro ---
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

# --- Saisie texte ---
def stdin_thread():
    while True:
        try:
            line = input()
            if line.strip():
                user_input_queue.put(line.strip())
        except EOFError:
            break

threading.Thread(target=stdin_thread, daemon=True).start()

SENTENCE_END           = re.compile(r'(?<=[.!?…])\s+')
MAX_WORDS_BEFORE_FLUSH = 30

def _execute_tools(tool_calls):
    for tc in tool_calls:
        fn   = tc["function"]["name"]
        args = tc["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        print(f"[Outil : {fn}({args})]")
        if fn == "list_emails":
            result = tool_list_emails(gmail_service, **args)
        elif fn == "get_email":
            result = tool_get_email(gmail_service, **args)
        else:
            result = {"error": f"Outil inconnu : {fn}"}
        history.append({
            "role": "tool",
            "content": json.dumps(result, ensure_ascii=False),
        })

# --- Boucle agentique ---
def agent_turn(user_message: str):
    history.append({"role": "user", "content": user_message})

    while True:
        stop_event.clear()
        tts_queue   = queue.Queue()
        reply_parts = []
        buffer      = ""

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

        stream_out = sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            device=OUTPUT_DEVICE, callback=audio_callback, blocksize=2048,
        )
        stream_out.start()

        def tts_thread_fn():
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

        tts_t = threading.Thread(target=tts_thread_fn, daemon=True)
        tts_t.start()

        # Streaming LLM
        resp = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "messages": history,
            "tools": TOOLS,
            "stream": True,
            "think": False,
        }, stream=True)

        tool_calls_received = None
        print("Agent : ", end="", flush=True)

        for line in resp.iter_lines():
            if stop_event.is_set():
                break
            if not line:
                continue
            data = json.loads(line)
            msg  = data.get("message", {})

            if msg.get("tool_calls"):
                tool_calls_received = msg["tool_calls"]

            chunk = msg.get("content", "")
            if chunk:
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
        tts_queue.put(None)
        tts_t.join()

        if tool_calls_received:
            stream_out.stop()
            stream_out.close()
            history.append({"role": "assistant", "content": "", "tool_calls": tool_calls_received})
            _execute_tools(tool_calls_received)
            continue  # boucle → réponse finale en streaming

        # Réponse texte : attendre la fin de l'audio
        if not stop_event.is_set():
            s = clean_text(buffer)
            if s:
                with audio_lock:
                    audio = make_audio(s)
            if audio is not None:
                audio_deque.append(audio)

        while not stop_event.is_set():
            with audio_lock:
                done = len(audio_deque) == 0 and cur_pos[0] >= len(cur_chunk[0])
            if done:
                break
            time.sleep(0.05)

        stream_out.stop()
        stream_out.close()
        history.append({"role": "assistant", "content": "".join(reply_parts)})
        break

# --- Main ---
print("\n=== Agent Mail vocal — Gemma4 + Gmail ===")
print("Espace pour parler | P pour couper | 'quit' pour quitter\n")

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

    agent_turn(user_input)
