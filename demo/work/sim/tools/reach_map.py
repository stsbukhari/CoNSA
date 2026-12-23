import sys, os, numpy as np, json
sys.path.insert(0, os.getcwd())
from episode import Sim
import robot as R
res = {}
xs = np.round(np.arange(0.06, 0.66, 0.02), 3); ys = np.round(np.arange(-0.40, 0.41, 0.02), 3)
for rb in ("ur5", "mybuddy", "baxter"):
    sim = Sim(rb, ["cup"], seed=0); a = sim.arm
    ah = sim.approach_h; z = sim.table_z + 0.025
    ok = {}
    for x in xs:
        for y in ys:
            good = True
            for yaw in (0, np.pi / 4, np.pi / 2, -np.pi / 4):
                rot = R.rot_from_yaw_down(yaw)
                q1, o1 = a.ik(np.array([x, y, z + ah]), rot, restarts=3)
                if not o1: good = False; break
                q2, o2 = a.ik(np.array([x, y, z]), rot, q0=q1, restarts=3)
                if not o2: good = False; break
            ok[f"{x},{y}"] = good
    res[rb] = ok
    print(rb, sum(ok.values()), "of", len(ok), flush=True)
json.dump(res, open(sys.argv[1], "w"))
