"""Checks that this Python has everything the class demo needs; changes nothing."""
import importlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "work", "vis"))
need = {"consa": "CoNSA (pip install -e .. from this folder)", "cst_python": "cst_python", "mujoco": "mujoco",
        "numpy": "numpy", "scipy": "scipy", "PIL": "pillow", "matplotlib": "matplotlib", "cv2": "opencv-python",
        "trimesh": "trimesh", "collada": "pycollada", "piper": "piper-tts"}
missing = []
for mod, pkg in need.items():
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(pkg)
print("Python used:", sys.executable, sys.version.split()[0])
if sys.version_info < (3, 10):
    missing.append("Python 3.10 or newer")
try:
    from sink import ffmpeg_exe
    ffmpeg_exe()
except Exception:
    missing.append("imageio-ffmpeg (only needed to save videos)")
if missing:
    print("Missing:", ", ".join(missing))
    print("Run SETUP_ONCE.bat on Windows, or see README.md (Installation) on macOS and Linux.")
    sys.exit(1)
print("All packages found.")
r = subprocess.run([sys.executable, os.path.join(HERE, "get_assets.py"), "--check"], capture_output=True, text=True)
print("Drawings (robots, person, voices):", "downloaded" if r.returncode == 0 else "not downloaded yet - run: python get_assets.py")
sys.exit(0 if r.returncode == 0 else 2)
