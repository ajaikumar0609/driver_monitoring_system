#!/usr/bin/env python3
"""
generate_audio.py — Pre-generate all Tamil .mp3 alert files using gTTS.

Run this ONCE (needs internet) before the first deployment:
    python generate_audio.py

After running, the audio/ folder will contain all .mp3 files and
the DMS system will play them fully offline.
"""

import os
import sys

AUDIO_DIR = os.path.join(os.path.dirname(__file__), "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

AUDIO_FILES = {
    "thungathinga.mp3": "தூங்காதீங்க! விழி துறந்து பாருங்க!",
    "kottavi.mp3":      "கொட்டாவி வருது! ஓரம் நிறுத்துங்க!",
    "wrong_way.mp3":    "தவறான திசையில் போகிறீர்கள்! திரும்புங்க!",
    "phone.mp3":        "போன் வேண்டாம்! ரோட்ட பாருங்க!",
    "danger.mp3":       "ஆபத்து! உடனே நிறுத்துங்க!",
    # Advanced feature alerts
    "head_nod.mp3":    "தலை சாயுது! வாகனம் நிறுத்தி ஓய்வு எடுங்க!",
    "high_blink.mp3":  "கண்கள் சோர்வாக இருக்கிறது! கவனமாக ஓட்டுங்க!",
    "no_seatbelt.mp3": "சீட் பெல்ட் போடுங்க! உயிர் பாதுகாப்பு முக்கியம்!",
}

try:
    from gtts import gTTS
except ImportError:
    print("ERROR: gTTS not installed. Run:  pip install gTTS")
    sys.exit(1)

for filename, tamil_text in AUDIO_FILES.items():
    out_path = os.path.join(AUDIO_DIR, filename)
    if os.path.exists(out_path):
        print(f"  [SKIP]  {filename}  (already exists)")
        continue
    try:
        print(f"  [GEN]   {filename}  →  {tamil_text[:40]}…")
        tts = gTTS(text=tamil_text, lang="ta")
        tts.save(out_path)
        print(f"          Saved to {out_path}")
    except Exception as e:
        print(f"  [FAIL]  {filename}: {e}")

print("\nDone. All audio files are in the audio/ folder.")
print("The DMS system will now play them offline.")
