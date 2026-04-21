# gemma4test — Assistant vocal local

Deux applications vocales entièrement locales basées sur la même stack audio.

## Stack commune

| Composant | Détail |
|-----------|--------|
| LLM | Gemma 4 27B via Ollama (`gemma4:26b`) |
| TTS | Piper (`fr_FR-upmc-medium`, voix Pierre) |
| STT | Faster-Whisper `large-v3` int8 CPU |
| GPU | NVIDIA RTX 5070 Ti (16 GB VRAM) |
| Python | 3.12 (venv géré par uv) |
| Micro | WO Mic Device (smartphone, device 1) |
| Sortie | Bose QC Headphones (device 4) |

## Applications

### `chat_tts.py` — Chat vocal libre
Pipeline : **Whisper** (STT) → **Gemma 4** (LLM, streaming) → **Piper** (TTS)

### `agent_mail.py` — Agent Gmail
Pipeline : **Whisper** (STT) → **Gemma 4** (tool calling) → **Gmail API** → **Piper** (TTS)

Outils disponibles : `list_emails(query, max_results)`, `get_email(message_id)`

Nécessite `credentials.json` (OAuth Google, **ne pas commiter**) — `token.json` généré au premier lancement.

## Environnement

Le venv est créé avec `uv` (Python 3.12 embarqué) car PyTorch ne supporte pas encore Python 3.14.

```bash
# Créer le venv
python -m uv venv .venv --python 3.12

# PyTorch CUDA
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128 --python .venv/Scripts/python.exe

# Dépendances communes
uv pip install piper-tts soundfile sounddevice faster-whisper librosa pynput --python .venv/Scripts/python.exe

# Dépendances agent mail
uv pip install google-auth-oauthlib google-api-python-client --python .venv/Scripts/python.exe
```

Les modèles Piper (`.onnx`) se téléchargent depuis HuggingFace `rhasspy/piper-voices`.

## Lancer

```bash
# Chat vocal
.venv/Scripts/python.exe chat_tts.py

# Agent mail
.venv/Scripts/python.exe agent_mail.py
```

Ollama doit tourner en arrière-plan avec le modèle chargé.

## Raccourcis (communs aux deux apps)

| Touche | Action |
|--------|--------|
| Espace | Toggle enregistrement (1er appui = start, 2e = stop + envoi) |
| P | Coupe la parole immédiatement |
| `quit` | Quitter |

La saisie texte reste disponible en parallèle du mode vocal.

## Architecture audio (commune)

```
Micro (WO Mic, 16 kHz) → sd.InputStream → Faster-Whisper → texte

texte → Ollama /api/chat stream
      → découpe par phrases → tts_queue

tts_queue → Piper CPU → audio_deque

audio_deque → sd.OutputStream continu (22050 Hz, gapless)
```

Trois threads en parallèle : streaming LLM / synthèse TTS / lecture audio.

## Consommation VRAM

| Composant | VRAM |
|-----------|------|
| Gemma 4 27B (Ollama) | ~14.5 GB |
| Piper (CPU) | 0 MB |
| **Total** | ~14.5 GB / 16 GB |

Faster-Whisper tourne sur CPU (RAM ~1.5 GB), Piper aussi.

## Configuration (`chat_tts.py` et `agent_mail.py`)

```python
PIPER_MODEL   = "fr_FR-upmc-medium.onnx"  # jessica(0) / pierre(1)
PIPER_SPEAKER = 1                          # pierre (homme)
SPEED         = 1.2
OUTPUT_DEVICE = 4   # Bose QC Headphones (sortie)
MIC_DEVICE    = 1   # WO Mic Device (smartphone)
```
