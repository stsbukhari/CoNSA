# CoNSA class demo

A person asks a simulated robot for something ("I am thirsty."). CoNSA's reference agent
handles the request in **one cognitive cycle whose six stages follow Bloom's revised taxonomy**
(Remember, Understand, Apply, Analyze, Evaluate, Create). MuJoCo physics then runs the grasp
and the hand-over. You watch the result with two voices, either as a video or in a live window. The
robot can be a **UR5**, a **Baxter** or a **myBuddy 280**.

There are two ways to show a run:

* **Conversation:** the room, the person and the robot, with a chat panel.
* **Data flow:** the architecture diagram lights up codelet by codelet, showing the memory
  objects each one reads and writes, with the real values from the run.

Run the same request twice to watch the robot learn. The first time it may bring the wrong
object. *Evaluate* stores the person's feedback in episodic memory. The next time,
*Understand* recalls the feedback and the robot brings the right one.

![Three of the six drawn people, with the UR5](../docs/images/demo_conversation.jpg)

![Data-flow view](../docs/images/demo_data_flow.jpg)

---

## 1. What you need

| | Version | Why |
| --- | --- | --- |
| Windows 10/11, macOS or Linux | | |
| **Python** | **3.10 to 3.13** (tested on 3.13) | python.org; on Windows tick *Add python.exe to PATH* |
| Disk space | about 400 MB | packages plus downloaded drawings |
| Internet | once, for setup | packages and drawings are downloaded |
| GPU | **not needed** | everything runs on the CPU |

Python packages (installed for you by the setup; versions it was tested with in brackets):

| Package | For | Tested |
| --- | --- | --- |
| `consa` (this repository) | the cognitive architecture | 0.2.0 |
| `cst_python` | CST's core, used by CoNSA | 0.3.0 |
| `mujoco` | physics and 3-D drawing | 4.2.0 |
| `numpy`, `scipy` | maths, rotations | 2.5, 1.18 |
| `pillow`, `matplotlib` | panels, fonts, the architecture diagram | 13.0, 3.11 |
| `trimesh`, `pycollada` | reading the robots' mesh files | 5.2, 0.9 |
| `opencv-python` | the live window | 5.1 |
| `piper-tts` | the two synthetic voices | 1.9 |
| `imageio-ffmpeg` | saving videos (brings its own ffmpeg) | 0.8 |

The list is in [`requirements.txt`](requirements.txt). The demo does not need PyTorch, Neo4j,
a language model or any experiment data.

## 2. Install (once)

First get the repository. Either clone it (`git clone https://github.com/stsbukhari/CoNSA.git`) or
unzip the `CoNSA.zip` your teacher gave you. The demo is in the `demo` folder.

### Windows

Double-click **`SETUP_ONCE.bat`** in the `demo` folder. It does the following:

1. Finds your Python. It tries `C:\Python313` first, then the `py` launcher, then `python`.
2. Makes a `.venv` folder inside `demo`. Your own Python is not changed. Packages you already have
   keep their versions, and only the missing ones are added, inside `.venv`.
3. Installs CoNSA from the folder above (`pip install -e ..`) and the packages listed above.
4. Downloads the drawings into `demo\assets`: robot meshes, the gripper, the person and the
   voices, about 150 MB. They come from their original sources at fixed versions, and every
   file is checked against a checksum.
5. Runs `check_env.py`, which should end with *All packages found* and *downloaded*.

### macOS and Linux

```bash
cd demo
python3 -m venv .venv
source .venv/bin/activate
pip install -e .. -r requirements.txt
python get_assets.py            # the drawings, about 150 MB, once
python check_env.py
```

On a Linux server with no screen, use `opencv-python-headless` instead of `opencv-python`. Also
install `libegl1`, which lets MuJoCo draw without a window.

Optional: `python get_assets.py --ycb` also downloads scanned meshes of a real apple, orange and
tennis ball from the YCB object set, about 60 MB. Without them, these objects are drawn as
coloured shapes.

## 3. Run

### Windows

Double-click **`RUN_DEMO.bat`**. It asks you, step by step:

1. **Robot:** UR5, Baxter or myBuddy 280.
2. **Request:** pick a prepared one, or type your own sentence, time of day, the objects on the
   table, and optionally which object the person really wanted (the feedback).
3. **Memory:** remember earlier runs, or start empty. This question appears only after a first run.
4. **Show:** the conversation, the data flow, both, or nothing (console only, a few seconds).
5. **Drawn person:** P1 to P6. P1, P3 and P5 are women; P2, P4 and P6 are men.
6. **How:** make a video and then play it, or a live window. The video is smooth, has sound and
   is best for class. The live window can stutter on a slow PC.

The console prints every codelet as it runs, grouped by Bloom stage, with what it wrote. Then it
prints the **stage report**:

```
REMEMBER    saw 4 objects: cup_1, bottle_2, book_3, apple_4
UNDERSTAND  built the situation graph (8 concepts) and found 4 knowledge paths, strongest:
            thirsty -CausesDesire-> drink ; drink -UsedFor-> cup; reasoner ranks bottle_2 first (margin 0.32);
            remembered: last time 'I am thirsty.' at evening, the person wanted the cup
APPLY       rules found no problem; chose cup_1; tried to grasp and hand over cup_1: handed_over
ANALYZE     (nothing ran)
EVALUATE    feedback: the choice was right; stored episode 2
CREATE      (nothing ran)
```

**`MAKE_SAMPLE_VIDEOS.bat`** saves backup videos to `demo\out` for class without opening a window.
It includes the "learns from feedback" pair.

### Any system: the command line

```bash
python class_demo.py                                   # asks step by step
python class_demo.py --robot ur5 --index 0 --memory forget --view talk --play
python class_demo.py --robot ur5 --index 0 --memory keep --view flow --play    # same request again: recalled
python class_demo.py --robot baxter --text "I want to write a note." --time morning \
                     --scene "pen,cup,apple,book" --wanted pen --view both --play
python class_demo.py --robot mybuddy --index 7 --no-video                      # agent and physics only
python class_demo.py --help                                                    # every option
```

| Option | Meaning |
| --- | --- |
| `--robot ur5\|baxter\|mybuddy` | the robot |
| `--index N` | prepared request N from [`prepared_requests.json`](prepared_requests.json) |
| `--text "..." --time morning\|afternoon\|evening --scene "a,b,c"` | your own request and table (2 to 6 objects) |
| `--wanted OBJECT` | what the person really wanted: the feedback that Evaluate stores |
| `--memory keep\|forget\|off` | episodic memory across runs (`out/episodic_memory.json`) |
| `--no-rules` | switch the feasibility rules off, to show what they prevent |
| `--view talk\|flow\|both` | conversation, data flow or both |
| `--person P1..P6` | the drawn person |
| `--play` / `--save` / `--no-window` / `--no-video` | make then play, save too, only save, no drawing |
| `--seed N` | object sizes and positions on the table |
| `--knowledge demo\|conceptnet` | the demo's small knowledge file, or the full English ConceptNet |

Objects you can use are apple, ball, banana, book, bottle, can, cup, glasses case, marker,
orange, pen, phone, remote, soap, sponge, toy block and watch. The list is fixed because the
physics needs a shape, size and mass for every object (`work/sim/scene.py`); the agent itself
accepts any object (try `python -m consa ask`). myBuddy's table leaves out book,
glasses case, remote and bottle, because they are too large for the small arm.

### Skills and tabletop exercises

Two multi-step skills and five tabletop exercises run on the same physics. Each step is one
cycle of a small CoNSA mind (`consa.core.entities.CycleMind`) with four codelets: Perceive
(remember: the camera finds the item), Rules (apply: refuse an item out of reach, empty the hand
before a new grasp), Execute (apply: the step's motor action) and Monitor (analyze: check the
step with the robot's own sensing, then look again and retry once).

Get the objects once: `python get_assets.py --tasks` (9 YCB scans, about 50 MB, converted on
your computer; needs `pip install coacd`). Then:

```
python work/skills/skill_run.py --list
python work/skills/skill_run.py --skill set_the_table --robot ur5 --seed 0 --out out/table.pkl
python work/skills/skill_run.py --skill medicine_tray --robot baxter --seed 0 --out out/tray.pkl
python work/skills/ex_run.py --exercise sort_by_colour --robot ur5 --seed 0 --out out/colour.pkl
python work/skills/skill_video.py out/tray.pkl out/tray.mp4     # the video, with the person and voices
python work/skills/skill_video.py out/tray.pkl --live           # or play it in a window
```

`python work/skills/exercises.py --quick` runs the exercises against plain scripts (a script with no
checks, a script that retries, CoNSA without Monitor, CoNSA without rules) and writes the
results to `out/`. Set `CONSA_PREVIEW=1` for faster, lower-quality drawing.

| Name | What the robot does | Robots |
|---|---|---|
| `set_the_table` | puts the mug, the glass and the spoon on their places | UR5, Baxter |
| `medicine_tray` | puts the pill bottle and the pill box in the tray, then hands over the glass | UR5, Baxter; myBuddy (pill box only) |
| `sort_by_category` | food items in one bin, the rest in the other | all |
| `sort_by_colour` | warm-coloured items in one bin, the rest in the other | all |
| `match_to_sample` | the copy of each sample item on the mat in front of it; the odd item stays | all |
| `finished_box` | items taken left to right into the finished box | all |
| `follow_order` | three named items on slots 1, 2, 3 in the order given | all |

On seeds 0 to 2, `set_the_table` and `medicine_tray` finish 3 of 3 times on UR5 and Baxter,
and `medicine_tray` finishes 2 of 3 on myBuddy. On UR5 seed 0, 4 of the 5 exercises finish;
`finished_box` stops at an item that is out of the arm's reach, as the reach rule says it should.
The exercises copy the layout of structured tabletop tasks described in the special-education
literature (items on the left, a finished box on the right). Here they are a simulation demo of
multi-step tasks only. They make no claim about teaching or helping any learner.

Skill steps are listed in `work/skills/demo_skills.json`. You can add your own skills as `.json`
files in `work/skills/local_skills/`; the runner reads them too, and that folder is not part of
the repository.

## 4. What is real and what is drawn (say this in class)

* **Real:** the CoNSA agent from this repository, `consa.robotics.ReferenceAgent`, with its
  codelets, memories, Bloom-stage cycle, semantic network, feasibility and repair rules and
  episodic memory. The MuJoCo physics of the arm, the gripper and the objects is also real. The
  outcome (handed over, dropped, grasp failed, unreachable, then one retry by Monitor) is read
  from the physics, and failures are shown as they happen.
* **Approximate:** the physics arms are simplified models of the three robots. The robots'
  published meshes and a Robotiq 2F-85 gripper are drawn on top of the physics motion. myBuddy's
  scaled arm often cannot reach. This is a known limit of the model, not of the robot.
* **Drawn only:** the person, who is not in the physics and is not seen by the robot's camera.
  The request text goes straight to the agent, with no speech recognition. The robot's
  sentences are templates filled in from the run's perception, decision and outcome. Both voices
  are synthetic.
* **Knowledge:** the robot's semantic network is [`household_kb.csv`](household_kb.csv), about
  80 hand-written edges in ConceptNet's relation vocabulary. It is not ConceptNet. It was written
  for the demo's objects and extended by hand until the prepared requests and the everyday requests
  in `tests/test_demo.py` gave sensible answers, so it is fitted to them: for honest results with
  your own words, run with `--knowledge conceptnet` (full English ConceptNet, built once with
  `python -m consa conceptnet`; about 11 of 20 new everyday requests answered correctly, see
  `benchmarks/everyday_requests.py`). A word that is
  not in it leaves the robot with no evidence, so it abstains. **Add a line, and the robot
  understands a new word.** This makes a good class exercise.
  The reasoner matches words, not meaning. A word that is also an object's name counts as
  asking for that object, so in "Let us watch a movie" with no remote on the table, the robot
  offers the watch. This is a good starting point for discussing why a learned reasoner helps.
* **Not loaded:** a language model. Deliberation and Learning do not run. Learning across runs
  comes from episodic memory.

## 5. When something goes wrong

| Message | What to do |
| --- | --- |
| `Python was not found` | Install Python 3.10 to 3.13 from python.org, tick *Add python.exe to PATH*, and run `SETUP_ONCE.bat` again. |
| `Missing: ...` from `check_env.py` | Run `SETUP_ONCE.bat` again, or `pip install -e .. -r requirements.txt` in your environment. |
| `The drawings ... are not downloaded yet` | `python get_assets.py`. Behind a university proxy, set `HTTPS_PROXY` first. |
| `the source changed (checksum differs)` | An upstream file changed. The demo usually still works; please report it. |
| `Failed to import OpenGL backend` (Linux) | `sudo apt install libegl1`, or set `MUJOCO_GL=osmesa` after `sudo apt install libosmesa6`. |
| The live window stutters | Choose *make a video, then play it*. |
| No sound in the live window | Use the saved video. On Linux, `aplay` (alsa-utils) is needed. |
| Piper voice fails on Windows | The demo falls back to the Windows voices automatically. |
| myBuddy says it cannot reach | Expected for many objects (see above); try UR5 or Baxter, or another `--seed`. |
| The robot abstains on your sentence | Its words are not in `household_kb.csv`; add an edge. |

## 6. How it fits together

```
class_demo.py        asks the questions, then runs:
  work/video/consa_run.py   CoNSA's ReferenceAgent on the MuJoCo world, logs every codelet step,
                            memory write and physics frame to out/*_run.pkl
  work/video/render_log2.py the conversation view (room, person, voices) from the log
  work/video/flow_video.py  the data-flow view on the architecture diagram, from the log
work/sim/            MuJoCo scene, arm models, grasp planner, camera; consa_world.py makes it a CoNSA world;
                     tasks.py and scene_ycb.py add bins, slots and the small objects for the skills
work/skills/         skill_run.py (the two skills), ex_run.py and exercises.py (the five exercises),
                     skill_video.py (their video)
work/vis/            drawing: robot meshes over the physics arm, Robotiq gripper, the person, the room
work/fig/            the architecture diagram
get_assets.py        downloads the drawings listed in assets_manifest.tsv (source, version, checksum)
```

The logging in `consa_run.py` only observes. It does not change what the agent decides. A run
can be drawn again later: `python work/video/render_log2.py out/<run>.pkl out/again.mp4`.

## 7. Credits and licences

The demo code is part of CoNSA (LGPL-3.0). It uses MuJoCo (Apache-2.0) and CST-Python 0.3.0
(LGPL-3.0). The drawings are **not stored in this repository**. `get_assets.py` downloads them
from their original sources, and each folder keeps its licence file:

* Universal Robots `ur_description`, from ros-industrial/universal_robot (BSD-3). `work/vis/ur5.urdf`
  was generated from it with xacro; its licence is in `work/vis/ur5.urdf.LICENSE`.
* Rethink Robotics `baxter_common` (BSD).
* Elephant Robotics `mycobot_ros` (`mycobot_description`: BSD-2; the repository: BSD-3).
* Robotiq 2F-85 model from MuJoCo Menagerie (BSD, from ROS-Industrial).
* MakeHuman 1.x base mesh, targets and rig (CC0).
* Piper voices: LJSpeech (public domain) and LibriTTS-R (CC BY 4.0).
* Optional: YCB object set meshes (CC BY 4.0; Calli et al., 2015), for the drawn fruit and,
  with `--tasks`, the objects of the exercises (converted with CoACD, MIT).
* Room textures (`work/video/*.png`) were made for this project.
