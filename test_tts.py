from kokoro import KPipeline
import sounddevice as sd
import soundfile as sf
import torch

# Détection du device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Utilisation de : {device.upper()}")

# Initialisation du pipeline Kokoro
# Langues dispo : 'a' = American English, 'b' = British English,
#                 'f' = French, 'e' = Spanish, 'p' = Portuguese,
#                 'j' = Japanese, 'z' = Mandarin Chinese
pipeline = KPipeline(lang_code='f')  # Français

text = "Bonjour ! Je suis Kokoro, un modèle de synthèse vocale. Je vais bientôt être connecté à Gemma pour vous parler."

print("Génération de la parole...")
samples_list = []

for _, _, audio in pipeline(text, voice='ff_siwis', speed=1.0):
    samples_list.append(audio)

import numpy as np
audio_full = np.concatenate(samples_list)

# Sauvegarde
sf.write("output.wav", audio_full, 24000)
print("Fichier sauvegardé : output.wav")

# Lecture directe
print("Lecture en cours...")
sd.play(audio_full, samplerate=24000)
sd.wait()
print("Terminé.")
