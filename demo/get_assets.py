"""Downloads what the class demo draws, from the original sources at fixed versions, into assets/.

    python get_assets.py          robots, gripper, person and voices (about 150 MB, once)
    python get_assets.py --ycb    also the scanned YCB apple, orange and tennis ball (about 60 MB)
    python get_assets.py --check  only check what is already there

Nothing here is stored in the CoNSA repository. Every file is checked against the SHA-256 in
assets_manifest.tsv. Licences of the downloads (each folder keeps its licence file):
  Universal Robots ur_description (BSD-3), Rethink baxter_common (BSD), Elephant Robotics
  mycobot_ros (BSD-2 and BSD-3), Robotiq 2F-85 from MuJoCo Menagerie (BSD), MakeHuman 1.x base mesh,
  targets and rig (CC0), Piper voices: LJSpeech (public domain) and LibriTTS-R (CC BY 4.0),
  YCB object set (CC BY 4.0).
"""
import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
YCB = ["013_apple", "017_orange", "056_tennis_ball"]
YCB_URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{}_google_16k.tgz"


def url(kind, repo, rev, rel):
    if kind == "gh":
        return f"https://raw.githubusercontent.com/{repo}/{rev}/{rel}"
    return f"https://huggingface.co/{repo}/resolve/{rev}/{rel}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(u, tries=4):
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(u, timeout=120) as r:
                return r.read()
        except Exception as e:          # network hiccup: try again
            last = e
    raise RuntimeError(f"could not download {u}: {last}")


def manifest():
    rows = []
    for line in open(os.path.join(HERE, "assets_manifest.tsv"), encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            rows.append(line.rstrip("\n").split("\t"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ycb", action="store_true", help="also download the scanned YCB fruit and ball")
    ap.add_argument("--check", action="store_true", help="only check, download nothing")
    A = ap.parse_args()
    rows = manifest()
    bad, got = [], 0
    for path, kind, repo, rev, rel, want in rows:
        dst = os.path.join(ASSETS, *path.split("/"))
        if os.path.exists(dst) and sha256(dst) == want:
            continue
        if A.check:
            bad.append(path)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        data = fetch(url(kind, repo, rev, rel))
        if hashlib.sha256(data).hexdigest() != want:
            bad.append(path)
            print(f"  [!] {path}: the source changed (checksum differs); kept it anyway")
        with open(dst, "wb") as f:
            f.write(data)
        got += 1
        print(f"  {got:3d}  {path}", flush=True)
    # ur5.urdf: generated once with xacro from ur_description (BSD), stored in the repository
    shutil.copy(os.path.join(HERE, "work", "vis", "ur5.urdf"), os.path.join(ASSETS, "ur5.urdf"))
    if A.ycb and not A.check:
        objmesh = os.path.join(HERE, "work", "video", "objmesh")
        for o in YCB:
            if os.path.exists(os.path.join(objmesh, o, "extents.npy")):
                continue
            print(f"  YCB {o} ...", flush=True)
            with tarfile.open(fileobj=io.BytesIO(fetch(YCB_URL.format(o))), mode="r:gz") as t:
                t.extractall(os.path.join(ASSETS, "ycb"), filter="data")
        env = dict(os.environ, CONSA_HOME=HERE)
        if os.path.isdir(os.path.join(ASSETS, "ycb")):
            subprocess.run([sys.executable, os.path.join(HERE, "work", "video", "prep_objmesh.py"), *YCB], check=True, env=env)
            shutil.rmtree(os.path.join(ASSETS, "ycb"))      # keep only the converted meshes
    if A.check:
        print("all assets present" if not bad else f"{len(bad)} file(s) missing or changed; run: python get_assets.py")
    else:
        print(f"done: {got} file(s) downloaded" + (f", {len(bad)} with a changed checksum" if bad else ", all checksums match"))
    return 1 if bad and A.check else 0


if __name__ == "__main__":
    sys.exit(main())
