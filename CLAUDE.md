# gemma4test — Assistant vocal local

Pipeline de conversation vocale entièrement local :
**Whisper** (STT) → **Gemma 4** (LLM) → **Kokoro** (TTS)

## Stack

| Composant | Détail |
|-----------|--------|
| LLM | Gemma 4 27B via Ollama (`gemma4:26b`) |
| TTS | Kokoro-82M (`ff_siwis`, français) |
| STT | Faster-Whisper `large-v3` int8 CPU |
| GPU | NVIDIA RTX 5070 Ti (16 GB VRAM) |
| Python | 3.12 (venv géré par uv) |

## Environnement

Le venv est créé avec `uv` (Python 3.12 embarqué) car PyTorch ne supporte pas encore Python 3.14.

```bash
# Créer le venv
python -m uv venv .venv --python 3.12

# Installer les dépendances
uv_bin="$APPDATA/Python/Python314/Scripts/uv.exe"
$uv_bin pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128 --python .venv/Scripts/python.exe
$uv_bin pip install kokoro soundfile sounddevice faster-whisper librosa pynput --python .venv/Scripts/python.exe
```

## Lancer

```bash
.venv/Scripts/python.exe chat_tts.py
```

Ollama doit tourner en arrière-plan avec le modèle chargé.

## Raccourcis

| Touche | Action |
|--------|--------|
| F10 (maintenir) | Enregistrement micro (push-to-talk) |
| F10 (relâcher) | Transcription + envoi à Gemma |
| F12 | Coupe la parole immédiatement |
| `quit` | Quitter le programme |

La saisie texte reste disponible en parallèle du mode vocal.

## Architecture

```
Micro → sd.InputStream (16 kHz)
      → Faster-Whisper large-v3 CPU (int8) → texte

texte → Ollama /api/chat stream (think=false)
      → découpe par phrases → tts_queue

tts_queue → Kokoro GPU → audio_deque

audio_deque → sd.OutputStream continu (24 kHz, gapless)
```

Trois threads en parallèle : streaming LLM / synthèse TTS / lecture audio.
Le flux audio est un `sd.OutputStream` avec callback pour éviter les grésillements entre chunks.

## Consommation VRAM

| Composant | VRAM |
|-----------|------|
| Gemma 4 27B (Ollama) | ~14.5 GB |
| Kokoro-82M | ~573 MB |
| **Total** | ~15.1 GB / 16 GB |

Faster-Whisper tourne sur CPU (RAM ~1.5 GB), sans impact VRAM.

## Configuration (`chat_tts.py`)

```python
VOICE         = "ff_siwis"   # voix Kokoro
SPEED         = 1.2           # vitesse lecture
OUTPUT_DEVICE = 4             # Bose QC Headphones (sortie)
MIC_DEVICE    = 2             # Bose QC Headphones (entrée)
```
