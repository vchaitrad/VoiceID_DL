import os, shutil

SRC = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch\app_v2"
DST = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch\app"

files = [
    "streamlit_app.py",
    os.path.join("services", "backend.py"),
    os.path.join("assets", "theme.css"),
    os.path.join("assets", "logo.svg"),
]
for rel in files:
    s = os.path.join(SRC, rel)
    d = os.path.join(DST, rel)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    shutil.copy2(s, d)
    print('copied', rel)

# demo wavs already exist in app/demo; copy anyway to be safe
for f in os.listdir(os.path.join(SRC, 'demo')):
    shutil.copy2(os.path.join(SRC, 'demo', f), os.path.join(DST, 'demo', f))
print('demo copied')

# remove stale pycache in app
import glob
for p in glob.glob(os.path.join(DST, '**', '__pycache__', '*'), recursive=True):
    os.remove(p)
print('done')
