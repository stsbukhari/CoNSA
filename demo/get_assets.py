"""Downloads what the class demo draws, from the original sources at fixed versions, into assets/.

    python get_assets.py          robots, gripper, person and voices (about 150 MB, once)
    python get_assets.py --ycb    also the scanned YCB apple, orange and tennis ball (about 60 MB)
    python get_assets.py --tasks  also the objects for the tabletop exercises and the two skills
                                  (9 YCB scans, about 50 MB, converted once; needs trimesh and coacd)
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
# YCB scans for the tabletop exercises (work/sim/scene_ycb.py), with the SHA-256 of each download
YCB_TASKS = {
    "012_strawberry": "377955b6d931541fd5dc082eefbdd686ea835cbea7f5e3ab6c1bfb8c60499012",
    "014_lemon": "5b18a5c7b097893cbd1a5c12ef8ee03aa0b62d300a9610377f1b131575da5a45",
    "015_peach": "f0079b7f6ca8b8413cf38e6859a059453c2d12c76e5089c0c2dff6c68f9718bd",
    "018_plum": "f9cf1e4c6b7a1106d1635d8ec9fd6e21fe453e6e71ea7f4ef5b794ab0cb93d34",
    "040_large_marker": "393d956da5f6cfe50614829faf4755bdb786c7db95abc1488f3b60505b1e2740",
    "057_racquetball": "cf27a509bb0d1cd883c34845d8e8ec6c99c4994978944536516e58c58c0c5133",
    "058_golf_ball": "03fe82a744fdd3faa5f36f22e6fc90c00d300969ed7f3357dc75e19a71ea40ad",
    "062_dice": "c13a7c2933214030b0020f0cf6c60808320f77d81d119c7813a4322a6c9ca65f",
    "065-a_cups": "86fb2b59cf9cc570bc5680d9886eb662f3178675485adaa8fa407d3628ad9e3f",
}
TASK_ASSETS = os.path.join(HERE, "work", "sim", "assets", "ycb")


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


def get_task_objects(bad):
    """Download the YCB scans, check them, and convert them into work/sim/assets/ycb (the same
    conversion as the experiments: resting pose, textured visual mesh, convex collision parts).
    Then make the plain demo objects (glass, mug, spoon, pill bottle, pill box)."""
    import tempfile
    if all(os.path.exists(os.path.join(TASK_ASSETS, k, "asset.json"))
           for k in ("strawberry", "cup", "golf_ball", "glass", "pill_box")):
        return 0
    tmp, n = tempfile.mkdtemp(), 0
    for o, want in YCB_TASKS.items():
        print(f"  YCB {o} ...", flush=True)
        data = fetch(YCB_URL.format(o))
        if hashlib.sha256(data).hexdigest() != want:
            bad.append(o)
            print(f"  [!] {o}: the source changed (checksum differs); kept it anyway")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            t.extractall(tmp, filter="data")
        n += 1
    tools = os.path.join(HERE, "work", "sim", "tools")
    subprocess.run([sys.executable, os.path.join(tools, "build_ycb_assets.py"), tmp], check=True)
    subprocess.run([sys.executable, os.path.join(tools, "make_demo_objects.py")], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ycb", action="store_true", help="also download the scanned YCB fruit and ball")
    ap.add_argument("--tasks", action="store_true", help="also the objects for the exercises and skills")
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
    if A.tasks and not A.check:
        got += get_task_objects(bad)
    if A.check:
        print("all assets present" if not bad else f"{len(bad)} file(s) missing or changed; run: python get_assets.py")
    else:
        print(f"done: {got} file(s) downloaded" + (f", {len(bad)} with a changed checksum" if bad else ", all checksums match"))
    return 1 if bad and A.check else 0


if __name__ == "__main__":
    sys.exit(main())
