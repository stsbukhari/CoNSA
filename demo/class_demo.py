"""CoNSA class demo: a person asks a simulated robot for something. CoNSA's reference agent
handles the request in one cognitive cycle whose stages follow Bloom's revised taxonomy, the
MuJoCo physics runs the grasp and the hand-over, and the run is shown with voices, as a video
or in a live window.

    python class_demo.py                                   asks step by step
    python class_demo.py --robot baxter --text "I am thirsty." --time evening --scene "can,cup,watch,bottle"
    python class_demo.py --robot ur5 --index 0 --view flow --save
    python class_demo.py --robot ur5 --index 0 --no-video  only the agent and the physics (seconds)

What is real and what is drawn
  * Real: the CoNSA agent (consa.robotics.ReferenceAgent: codelets, memories, Bloom-stage cycle,
    semantic network, feasibility and repair rules, episodic memory) and the MuJoCo physics of
    the arm, gripper and objects. The outcome (handed over, dropped, unreachable, one retry by
    Monitor) is read from the physics, failures included.
  * Approximate: the physics arms are simplified models of the three robots; the robots'
    published meshes and a Robotiq 2F-85 gripper are drawn on top of the physics motion.
  * Drawn only: the person (not in the physics, not seen by the camera). The request text goes
    straight to the agent (no speech recognition). Robot sentences are templates filled with
    the run's perception, decision and outcome. Both voices are synthetic.
  * No language model is loaded; learning across runs is by episodic memory (--memory).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["CONSA_HOME"] = ROOT
PY = sys.executable
W = os.path.join(ROOT, "work", "video")
ROBOTS = {"1": "ur5", "2": "baxter", "3": "mybuddy"}
# The objects the demo can show: one per 3D model that get_assets.py downloads, so the list is fixed by
# the assets, not by the reasoning (any request is accepted). The full list is in demo/README.md.
OBJECTS = ["apple", "ball", "banana", "book", "bottle", "can", "cup", "glasses case", "marker", "orange", "pen",
           "phone", "remote", "soap", "sponge", "toy block", "watch"]
MYBUDDY_SKIP = {"book", "glasses case", "remote", "bottle"}      # too large for the small arm (as in the experiments)
MEMORY = os.path.join(ROOT, "out", "episodic_memory.json")


def ask(q, default, check=None, hint=""):
    """Ask until the answer is valid; Enter takes the default."""
    while True:
        a = input(f"{q} [{default}]: ").strip() or str(default)
        if check is None:
            return a
        v = check(a)
        if v is not None:
            return v
        print(f"  Sorry, I did not understand '{a}'. {hint}")


def choice(options):
    def f(a):
        if a in options:
            return options[a]
        if a.lower() in options.values():
            return a.lower()
        return None
    return f


def int_in(lo, hi):
    return lambda a: int(a) if a.isdigit() and lo <= int(a) <= hi else None


def objects_check(robot):
    usable = [o for o in OBJECTS if robot != "mybuddy" or o not in MYBUDDY_SKIP]

    def f(a):
        if a.isdigit():                                  # a count: pick that many at random
            n = int(a)
            if 2 <= n <= 6:
                pick = random.sample(usable, n)
                print("  On the table:", ", ".join(pick))
                return ",".join(pick)
            return None
        names = []
        for part in a.replace(";", ",").split(","):
            p = part.strip().lower()
            if not p:
                continue
            if p.isdigit() and 1 <= int(p) <= len(OBJECTS):
                p = OBJECTS[int(p) - 1]
            if p not in OBJECTS:
                return None
            names.append(p)
        names = list(dict.fromkeys(names))
        return ",".join(names) if 2 <= len(names) <= 6 else None
    return f


def prepared():
    return json.load(open(os.path.join(ROOT, "prepared_requests.json"), encoding="utf-8"))


def assets_ok():
    return subprocess.run([PY, os.path.join(ROOT, "get_assets.py"), "--check"], capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=list(ROBOTS.values()))
    ap.add_argument("--index", type=int, default=None, help="a prepared request (see prepared_requests.json)")
    ap.add_argument("--text", help="your own request, e.g. \"I am thirsty.\"")
    ap.add_argument("--time", default="evening", choices=["morning", "afternoon", "evening"])
    ap.add_argument("--scene", default="can,remote,cup,watch,bottle", help="2 to 6 objects, comma separated")
    ap.add_argument("--wanted", default=None, help="the object the person really wanted (feedback for Evaluate)")
    ap.add_argument("--view", choices=["talk", "flow", "both"], default=None)
    ap.add_argument("--person", default="P1", help="drawn person P1..P6 (P1, P3, P5 women; P2, P4, P6 men)")
    ap.add_argument("--seed", type=int, default=0, help="object sizes and positions")
    ap.add_argument("--memory", choices=["keep", "forget", "off"], default="keep",
                    help="keep: remember feedback from earlier runs (out/episodic_memory.json); forget: start empty; off: no memory file")
    ap.add_argument("--no-rules", action="store_true", help="switch the feasibility rules off (to show what they prevent)")
    ap.add_argument("--knowledge", choices=["demo", "conceptnet"], default="demo",
                    help="demo: the small household_kb.csv; conceptnet: the full English ConceptNet "
                         "(build it once with: python -m consa conceptnet)")
    ap.add_argument("--save", action="store_true", help="also save the video(s) to the out folder")
    ap.add_argument("--no-window", action="store_true", help="only save videos")
    ap.add_argument("--play", action="store_true", help="make the video(s) first, then play them with the default player")
    ap.add_argument("--no-video", action="store_true", help="run the agent and the physics only, without drawing")
    A = ap.parse_args()
    interactive = A.robot is None
    print("\nCoNSA class demo (simulation)\n")
    if interactive:
        A.robot = ask("Robot: 1 UR5, 2 Baxter, 3 myBuddy 280", "1", choice(ROBOTS), "Type 1, 2 or 3.")
        mode = ask("Request: 1 pick a prepared one, 2 type your own", "1", choice({"1": "1", "2": "2"}), "Type 1 or 2.")
        if mode == "1":
            eps = prepared()
            for k, e in enumerate(eps):
                print(f"  {k:3d}  \"{e['utterance']}\" ({e['time']}; on the table: {', '.join(e['scene'])})")
            A.index = ask("Number from the list", "0", int_in(0, len(eps) - 1), f"Type a number from 0 to {len(eps) - 1}.")
        else:
            A.text = ask("What does the person say?", "I am thirsty.", lambda a: a if any(c.isalpha() for c in a) else None, "Type a sentence.")
            A.time = ask("Time of day: 1 morning, 2 afternoon, 3 evening", "3",
                         choice({"1": "morning", "2": "afternoon", "3": "evening"}), "Type 1, 2 or 3.")
            print("Objects:", "  ".join(f"{k + 1} {o}" for k, o in enumerate(OBJECTS)))
            if A.robot == "mybuddy":
                print("  (myBuddy's table leaves out book, glasses case, remote and bottle: too large for the small arm)")
            A.scene = ask("Objects on the table: names or numbers, comma separated (2 to 6), or just how many for a random set",
                          "can,remote,cup,watch,bottle", objects_check(A.robot),
                          "Use object names or numbers from the list, e.g. 7,5,6 or cup,bottle,can, or a count from 2 to 6.")
            w = ask("Which object did the person really want? (Enter to skip; used as feedback in Evaluate)", "-",
                    lambda a: a if a == "-" or a in A.scene.split(",") else None, "Type one of the objects on the table, or -.")
            A.wanted = None if w == "-" else w
        if os.path.exists(MEMORY):
            A.memory = ask("Remember earlier runs (episodic memory)? 1 yes, 2 start empty", "1",
                           choice({"1": "keep", "2": "forget"}), "Type 1 or 2.")
        A.view = ask("Show: 1 conversation, 2 data flow on the architecture, 3 both, 4 nothing (console only)", "1",
                     choice({"1": "talk", "2": "flow", "3": "both", "4": "none"}), "Type 1, 2, 3 or 4.")
        if A.view == "none":
            A.no_video = True
        else:
            A.person = ask("Drawn person P1..P6 (P1, P3, P5 women; P2, P4, P6 men)", A.person,
                           lambda a: a.upper() if a.upper() in {f"P{k}" for k in range(1, 7)} else None, "Type P1 to P6.")
            how = ask("How: 1 make a video, then play it (smooth, with sound; takes a few minutes)  2 live window now (may stutter on a slow PC)",
                      "1", choice({"1": "video", "2": "live"}), "Type 1 or 2.")
            A.play = how == "video"
    if A.index is None and not A.text:
        A.index = 0
    A.view = A.view if A.view not in (None, "none") else "talk"
    if A.text and objects_check(A.robot)(A.scene) is None:
        sys.exit(f"Unknown objects in --scene '{A.scene}'. Use 2 to 6 of: {', '.join(OBJECTS)}")
    if A.robot == "mybuddy" and A.text:
        skipped = [o for o in A.scene.split(",") if o.strip() in MYBUDDY_SKIP]
        if skipped:
            print(f"note: myBuddy's table leaves out {', '.join(skipped)} (too large for the small arm)")
    if not A.no_video and not assets_ok():
        sys.exit("The drawings (robots, person, voices) are not downloaded yet. Run once:  python get_assets.py\n"
                 "Or add --no-video to run only the agent and the physics.")

    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    if A.memory == "forget" and os.path.exists(MEMORY):
        os.remove(MEMORY)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log = os.path.join(ROOT, "out", f"{stamp}_{A.robot}_run.pkl")
    cmd = [PY, os.path.join(W, "consa_run.py"), "--robot", A.robot, "--seed", str(A.seed), "--out", log]
    cmd += ["--text", A.text, "--time", A.time, "--scene", A.scene] + (["--wanted", A.wanted] if A.wanted else []) \
        if A.text else ["--index", str(A.index)]
    if A.memory != "off":
        cmd += ["--memory", MEMORY]
    if A.no_rules:
        cmd += ["--no-rules"]
    if A.knowledge == "conceptnet":
        cmd += ["--kb", "conceptnet"]
    print("\nRunning the CoNSA agent and the physics on this computer (one cognitive cycle):\n")
    if subprocess.run(cmd).returncode != 0:
        sys.exit("\nThe CoNSA run stopped with an error (see above). Nothing was changed.")
    if A.no_video:
        print(f"\nThe run is logged in {log}. Draw it later with: python {os.path.join('work', 'video', 'render_log2.py')} {log} out.mp4")
        return
    label = "class demo · " + (f"prepared request {A.index}" if not A.text else "typed request")
    common = ["--person", A.person, "--label", label]
    if A.save and not A.no_window:
        A.play = True          # a saved run is played from the file (smooth, with sound)
    if A.play:
        A.save = True
    live = [] if (A.no_window or A.play) else ["--live"]
    views = ["talk", "flow"] if A.view == "both" else [A.view]
    for v in views:
        out = [os.path.join(ROOT, "out", f"{stamp}_{A.robot}_{v}.mp4")] if (A.save or A.no_window or A.play) else []
        script = "render_log2.py" if v == "talk" else "flow_video.py"
        print(f"\n{'Making' if out and not live else 'Showing'} the {'conversation' if v == 'talk' else 'data flow'}"
              + (" (press Esc to close the window)" if live else " video") + " ...")
        if subprocess.run([PY, os.path.join(W, script), log, *out, *live, *common]).returncode != 0:
            sys.exit("\nShowing the run stopped with an error (see above).")
        if out:
            print("saved", out[0])
            if A.play and not A.no_window:
                print("Playing it now in your video player.")
                try:
                    os.startfile(out[0]) if sys.platform == "win32" else subprocess.Popen(
                        ["open" if sys.platform == "darwin" else "xdg-open", out[0]])
                except Exception as e:
                    print("Could not open a player:", e, "- open the file above yourself.")


if __name__ == "__main__":
    main()
