"""A realistic seated person for the render model (visual only: no collision, no mass,
never in the robot's camera model).

Body: MakeHuman 1.x base mesh, macro targets, skeleton and skin weights (all CC0,
github.com/makehumancommunity/makehuman). Clothes are shells grown from the body
(shirt, trousers from the tights helper, shoes) and hair from the hair helper.
The mesh is posed by linear blend skinning every frame and re-uploaded to the GPU,
so the right arm can reach for the hand-over point, the head can turn and the jaw
can move while the person talks.
"""
import json, os

_xp = lambda p: os.path.join(os.environ.get("CONSA_HOME", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), p[2:]) if p.startswith("~/") else os.path.expanduser(p)  # package root
import numpy as np
from scipy.spatial.transform import Rotation as Rot

MH = _xp("~/assets/mh/mhrepo/makehuman/data")
G = 'contype="0" conaffinity="0" group="1"'


def _obj(path):
    V, F, grp = [], {}, None
    for ln in open(path):
        if ln.startswith("v "):
            V.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("g "):
            grp = ln.split()[1]
        elif ln.startswith("f "):
            F.setdefault(grp, []).append([int(t.split("/")[0]) - 1 for t in ln.split()[1:]])
    return np.array(V), F


def _target(path):
    idx, dv = [], []
    for ln in open(path):
        if ln[:1].isdigit():
            p = ln.split(); idx.append(int(p[0])); dv.append([float(x) for x in p[1:4]])
    return np.array(idx, int), np.array(dv).reshape(-1, 3)


def _tri(faces):
    out = []
    for f in faces:
        for k in range(1, len(f) - 1):
            out.append([f[0], f[k], f[k + 1]])
    return np.array(out, int)


def _normals(V, T):
    n = np.zeros_like(V)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for k in range(3):
        np.add.at(n, T[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def _rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else Rot.from_rotvec(np.pi * np.array([1, 0, 0])).as_matrix()
    return Rot.from_rotvec(v / np.linalg.norm(v) * np.arctan2(np.linalg.norm(v), c)).as_matrix()


def _clip(T, f):
    """keep the part of triangle mesh T where the per-vertex field f > 0, cutting
    triangles along f = 0. Returns (triangles over new vertices, sparse M) with
    new_vertices = M @ old_vertices."""
    import scipy.sparse as sp
    rows, cols, vals, key = [], [], [], {}
    def vid(u, v=None, t=0.0):
        k = (u,) if v is None else ((u, v, t) if u < v else (v, u, 1 - t))
        k = (k[0],) if v is None else (k[0], k[1])
        if k not in key:
            key[k] = len(key)
            if v is None: rows.append(key[k]); cols.append(u); vals.append(1.0)
            else:
                a, b = (u, v) if u < v else (v, u); tt = f[a] / (f[a] - f[b])
                rows.extend([key[k], key[k]]); cols.extend([a, b]); vals.extend([1 - tt, tt])
        return key[k]
    out = []
    for tri in T:
        ins = f[tri] > 0
        if ins.all(): out.append([vid(int(i)) for i in tri])
        elif ins.any():
            a, b, c = [int(i) for i in tri]
            for r in range(3):           # rotate so the odd-one-out vertex is first
                if ins[r] != ins[(r + 1) % 3] and ins[r] != ins[(r + 2) % 3]:
                    a, b, c = [int(tri[(r + j) % 3]) for j in range(3)]; odd_in = ins[r]; break
            ab, ac = vid(a, b), vid(a, c)
            if odd_in: out.append([vid(a), ab, ac])
            else: out += [[ab, vid(b), vid(c)], [ab, vid(c), ac]]
    M = sp.csr_matrix((vals, (rows, cols)), shape=(len(key), len(f)))
    return np.array(out, int), M


def _smooth01(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


UPPER = ("spine", "clavicle", "breast", "shoulder", "upperarm", "lowerarm", "wrist", "neck01")   # long sleeves to the wrist
LOWER = ("pelvis", "upperleg", "lowerleg", "root")
FEET = ("foot", "toe")


class Person:
    """gender 'male' or 'female'. Coordinates: MuJoCo world, metres.
    seat: (x, y, z) of the seat surface under the hips; yaw: direction the person faces."""

    def __init__(self, seat, yaw, gender="male", shirt=(0.30, 0.42, 0.52), trousers=(0.16, 0.17, 0.21),
                 skin=(0.78, 0.60, 0.50), hair=(0.12, 0.08, 0.06), old=0.0, race=None, hair_style=None, seed=0):
        V, F = _obj(f"{MH}/3dobjs/base.obj")
        T = f"{MH}/targets/macrodetails"
        race = race or {"african": 1 / 3, "asian": 1 / 3, "caucasian": 1 / 3}
        tg = [(f"{T}/universal-{gender}-young-averagemuscle-averageweight.target", 1.0 - old),
              (f"{T}/universal-{gender}-old-averagemuscle-averageweight.target", old)]
        tg += [(f"{T}/{r}-{gender}-young.target", w * (1 - old)) for r, w in race.items()]
        if gender == "female":
            tg += [(f"{MH}/targets/breast/female-young-averagemuscle-averageweight-mincup-averagefirmness.target", 1.0)]
        tg += [(f"{T}/{r}-{gender}-old.target", w * old) for r, w in race.items()]
        self.gender = gender; self.rng = np.random.default_rng(seed)
        hair_style = hair_style or ("short" if gender == "male" else "bob")
        for p, w in tg:
            i, dv = _target(p); V[i] += w * dv
        self.F = F
        # MakeHuman: y up, facing +z, decimetres  ->  MuJoCo: z up, facing +x, metres
        V = np.stack([V[:, 2], V[:, 0], V[:, 1]], 1) * 0.1
        sk = json.load(open(f"{MH}/rigs/default.mhskel"))
        J = {k: V[v].mean(0) for k, v in sk["joints"].items()}
        self.bones = {k: dict(head=J[b["head"]], tail=J[b["tail"]], parent=b["parent"]) for k, b in sk["bones"].items()}
        order, seen = [], set()
        def visit(b):
            if b in seen: return
            p = self.bones[b]["parent"]
            if p: visit(p)
            seen.add(b); order.append(b)
        for b in self.bones: visit(b)
        self.order = order
        W = json.load(open(f"{MH}/rigs/default_weights.mhw"))["weights"]
        self.bi = {b: i for i, b in enumerate(order)}
        rows, cols, vals = [], [], []
        for b, lst in W.items():
            for v, w in lst:
                rows.append(v); cols.append(self.bi[b]); vals.append(w)
        self.Wv = np.array(rows); self.Wb = np.array(cols); self.Ww = np.array(vals)
        wsum = np.bincount(self.Wv, self.Ww, len(V)); self.Ww = self.Ww / np.maximum(wsum[self.Wv], 1e-9)
        dom = np.zeros(len(V), int); best = np.zeros(len(V))
        for v, b, w in zip(self.Wv, self.Wb, self.Ww):
            if w > best[v]: best[v] = w; dom[v] = b
        self.dom = np.array(order)[dom]
        # lift so the hip joints sit 0.10 m above the seat surface, origin between the hips
        hip = (self.bones["upperleg01.L"]["head"] + self.bones["upperleg01.R"]["head"]) / 2
        self.rest = V - hip
        for b in self.bones.values():
            b["head"] = b["head"] - hip; b["tail"] = b["tail"] - hip
        self.R0 = Rot.from_euler("z", yaw).as_matrix(); self.p0 = np.array(seat) + [0, 0, 0.10]
        # parts: (name, faces, offset along normal, rgba)
        body = _tri(F["body"]); dm = self.dom
        def has(v, keys): return np.array([any(s.startswith(k) for k in keys) for s in dm[v]])
        allin = lambda T, keys: has(T.ravel(), keys).reshape(T.shape).all(1)
        anyin = lambda T, keys: has(T.ravel(), keys).reshape(T.shape).any(1)
        hipz = self.rest[:, 2]
        shirtT = body[allin(body, UPPER) | (allin(body, UPPER + ("root", "pelvis")) & (hipz[body].min(1) > -0.07))]
        shoeT = body[anyin(body, FEET)]
        tights = _tri(F["helper-tights"]); tights = tights[allin(tights, LOWER + ("spine05",))]
        # short hair grown from the scalp: head-weighted skin above the brow, and behind the ears
        Hh = self.bones["head"]["head"]; eyez = self.bones["eye.L"]["head"][2] if "eye.L" in self.bones else Hh[2] + 0.08
        Ee = self.rest[np.unique(_tri(F["helper-l-eye"]))].mean(0); Ee[1] = 0
        X, Z = self.rest[:, 0], self.rest[:, 2]
        Y = self.rest[:, 1]
        back, side, front = {"short": (-0.06, 0.010, 0.048), "receding": (-0.05, 0.025, 0.075), "bob": (-0.10, -0.060, 0.030)}[hair_style]
        xr = X - Ee[0]
        low = np.interp(xr, [-0.12, -0.085, -0.045, -0.022], [back, side, side, front])
        front_curve = 0.012 * _smooth01(np.abs(Y), 0.02, 0.06)          # hairline lower at the temples
        f = (Z - Ee[2]) - (low - front_curve * (xr > -0.045))
        ear = _smooth01(np.abs(Y), 0.060, 0.070) * _smooth01(Z - Ee[2], -0.075, -0.06) * (1 - _smooth01(Z - Ee[2], 0.02, 0.035)) \
              * _smooth01(xr, -0.11, -0.09) * (1 - _smooth01(xr, -0.03, -0.015))
        f = f - 0.2 * ear
        f[~np.isin(dm, ["head", "neck03", "neck02", "neck01", "jaw"])] = -1
        hairT, hairM = _clip(body, f)
        self.clipM = {"hair": hairM}
        eyes = np.vstack([_tri(F["helper-l-eye"]), _tri(F["helper-r-eye"])])
        iris = []
        for side in ("l", "r"):
            T_ = _tri(F[f"helper-{side}-eye"]); c = self.rest[np.unique(T_)].mean(0)
            rad = np.abs(self.rest[np.unique(T_), 0] - c[0]).max()
            cen = self.rest[T_].mean(1)
            iris.append(T_[cen[:, 0] > c[0] + 0.86 * rad])
        iris = np.vstack(iris); eyes = np.array([t for t in eyes.tolist() if t not in iris.tolist()])
        E = self.rest[np.unique(_tri(F["helper-l-eye"]))].mean(0)
        cb = self.rest[body].mean(1)
        ay = np.abs(Y); ey = abs(E[1])
        zc = E[2] + 0.017 + 0.004 * np.clip(1 - ((ay - ey) / 0.03) ** 2, 0, 1)
        fb = np.minimum.reduce([0.0026 - np.abs(Z - zc) - 0.0012 * _smooth01(ay, ey + 0.01, ey + 0.028), (ay - 0.012) * 0.3,
                                (ey + 0.03 - ay) * 0.3, (X - (E[0] - 0.012)) * 0.3])
        brow, browM = _clip(body, fb); self.clipM["brows"] = browM
        sk_ = tuple(skin) + (1,)
        under = anyin(body, LOWER + ("spine05", "spine04"))
        self.parts = [("skin", body[~under], 0.0, sk_), ("under", body[under], 0.0, tuple(trousers) + (1,)), ("shirt", shirtT, 0.010, tuple(shirt) + (1,)),
                      ("trousers", tights, 0.026, tuple(trousers) + (1,)), ("shoes", shoeT, 0.006, (0.09, 0.08, 0.08, 1)),
                      ("hair", hairT, 0.010, tuple(hair) + (1,)), ("eyes", eyes, 0.0, (0.93, 0.92, 0.90, 1)),
                      ("iris", iris, 0.0005, (0.20, 0.12, 0.07, 1)), ("brows", brow, 0.0015, tuple(hair) + (1,))]
        self.n_body = len(self.rest)
        self._add_tunic()
        self.parts.insert(3, ("tunic", self.tunicT, 0.0, tuple(shirt) + (1,)))
        self.hair_scale = None
        self._body = body
        self.state = dict(hand=None, look=None, jaw=0.0, elbow_hint=np.array([0, -0.5, -1.0]), t=0.0, gesture=0.0, nod=0.0, lean=0.0)
        self.phase = self.rng.uniform(0, 2 * np.pi, 6)
        self.V = None

    def _add_tunic(self):
        """A loose tunic as its own mesh: smooth rings round the torso that fall straight down from the chest
        (no waist, no body contour), skinned with the weights of the nearest torso vertex."""
        from scipy.ndimage import gaussian_filter
        V = self.rest; dm = self.dom
        tor = np.array([any(d.startswith(k) for k in ("spine", "breast", "pelvis", "root", "clavicle")) for d in dm])
        z_top = min(self.bones["clavicle.L"]["head"][2], self.bones["clavicle.R"]["head"][2]) - 0.012
        z_bot = -0.10
        P = V[tor & (V[:, 2] > z_bot - 0.02) & (V[:, 2] < z_top + 0.02)]
        nz, nt = 36, 64
        zs = np.linspace(z_bot, z_top, nz)
        cx = np.array([np.median(P[np.abs(P[:, 2] - z) < 0.02, 0]) for z in zs])
        cx = gaussian_filter(cx, 2, mode="nearest")
        th = np.linspace(-np.pi, np.pi, nt, endpoint=False)
        # smooth egg-shaped rings (pure ellipse halves): no bumps of any kind can show
        xf, xb, bl = np.zeros(nz), np.zeros(nz), np.zeros(nz)
        for j, z in enumerate(zs):
            Q = P[np.abs(P[:, 2] - z) < 0.015]
            xf[j] = Q[:, 0].max(); xb[j] = Q[:, 0].min(); bl[j] = np.abs(Q[:, 1]).max()
        xf = np.maximum.accumulate(xf[::-1])[::-1]                   # the front falls straight from the chest
        bl = np.maximum.accumulate(bl[::-1])[::-1]                   # and the sides from the widest point
        xf = gaussian_filter(xf, 2.5, mode="nearest") + 0.02
        xb = gaussian_filter(xb, 2.5, mode="nearest") - 0.02
        bl = gaussian_filter(bl, 2.5, mode="nearest") + 0.02
        cx = (xf + xb) / 2; af = ab = (xf - xb) / 2
        A_ = np.where(np.cos(th)[:, None] > 0, af[None, :], ab[None, :])
        X = cx[None, :] + A_ * np.cos(th)[:, None]; Y_ = bl[None, :] * np.sin(th)[:, None]; Z = np.broadcast_to(zs, X.shape)
        R = None
        G = np.stack([X, Y_, np.asarray(Z)], -1).reshape(-1, 3)                 # index i * nz + j
        faces = []
        for i in range(nt):
            i2 = (i + 1) % nt
            for j in range(nz - 1):
                a, b, c, d = i * nz + j, i2 * nz + j, i2 * nz + j + 1, i * nz + j + 1
                faces += [(a, b, c), (a, c, d)]
        faces = np.array(faces)
        # skin: weights of the nearest torso vertex
        from scipy.spatial import cKDTree
        ti = np.where(tor)[0]; kd = cKDTree(V[ti])
        dist, nn = kd.query(G, k=16)                                   # smooth skinning: weights averaged over 16 neighbours
        wk = 1.0 / (dist + 0.01); wk /= wk.sum(1, keepdims=True)
        base = len(V)
        nbn = len(self.order)
        Wd = np.zeros((len(V), nbn)); np.add.at(Wd, (self.Wv, self.Wb), self.Ww)
        WG = np.einsum("gk,gkb->gb", wk, Wd[ti[nn]])
        gi, bi = np.nonzero(WG > 1e-4)
        self.Wv = np.concatenate([self.Wv, base + gi]); self.Wb = np.concatenate([self.Wb, bi])
        wv = WG[gi, bi]; wsum = np.bincount(gi, wv, len(G)); self.Ww = np.concatenate([self.Ww, wv / wsum[gi]])
        nn = nn[:, 0]
        self.rest = np.vstack([V, G])
        self.dom = np.concatenate([dm, dm[ti[nn]]])
        self.tunicT = faces + base

    # ------------------------------------------------------------------ posing
    def _pose_mats(self):
        B = self.bones; Rt, Hp = {}, {}
        aim = {}
        # seated: thighs forward, shins down, slight forward lean
        for s in ("L", "R"):
            aim[f"upperleg01.{s}"] = np.array([1, 0.05 if s == "L" else -0.05, 0.02])
            aim[f"upperleg02.{s}"] = np.array([1, 0.03 if s == "L" else -0.03, 0.02])
            aim[f"lowerleg01.{s}"] = np.array([0.12, 0, -1])
            aim[f"foot.{s}"] = np.array([1, 0, -0.35])
        st = self.state; t = st.get("t", 0.0); ph = self.phase
        breath = np.sin(2 * np.pi * t / 4.2 + ph[0])
        sway = 0.025 * np.sin(2 * np.pi * t / 9.0 + ph[1]) + 0.012 * np.sin(2 * np.pi * t / 5.3 + ph[2])
        la = -0.04 + 0.6 * st.get("lean", 0.0) + 0.012 * breath
        for b in ("spine05", "spine04", "spine03", "spine02", "spine01"):
            aim[b] = np.array([np.sin(la), sway, np.cos(la)])
        aim["neck01"] = np.array([0.15, 0, 1])
        # left arm resting: upper arm down, forearm forward onto the thigh
        g = st.get("gesture", 0.0)            # 0 resting, 1 talking with the left hand
        wob = np.array([0.0, 0.25 * np.sin(2 * np.pi * t / 1.7 + ph[3]), 0.25 * np.sin(2 * np.pi * t / 1.3)])
        aim["upperarm01.L"] = np.array([0.30 + 0.25 * g - 0.55 * st.get("lean", 0.0), 0.10, -1]); aim["lowerarm01.L"] = np.array([1, -0.18 - 0.2 * g, -0.62 + 0.75 * g - 0.9 * st.get("lean", 0.0)]) + g * wob
        aim["wrist.L"] = np.array([1, -0.1, -0.45 + 0.5 * g])
        hand = self.state["hand"]
        if hand is None:
            aim["upperarm01.R"] = np.array([0.30, -0.10, -1]); aim["lowerarm01.R"] = np.array([1, 0.18, -0.62])
            aim["wrist.R"] = np.array([1, 0.1, -0.45])
        local = {}
        if self.state["look"] is not None:
            local["neck02"] = ("look", 0.4); local["head"] = ("look", 0.6)
        jaw = self.state["jaw"]
        for b in self.order:
            p = B[b]["parent"]
            Rp = Rt[p] if p else np.eye(3)
            hp = (Hp[p] + Rp @ (B[b]["head"] - B[p]["head"])) if p else B[b]["head"].copy()
            R = Rp
            if b in ("upperarm01.R", "lowerarm01.R", "wrist.R") and hand is not None:
                pass
            elif b in aim:
                d0 = R @ (B[b]["tail"] - B[b]["head"])
                R = _rot_between(d0, aim[b]) @ R
            if b in local:
                tgt = self.R0.T @ (self.state["look"] - self.p0)
                fwd = R @ np.array([1.0, 0, 0]); want = tgt - hp; want[2] *= 0.6
                yaw = np.arctan2(want[1], want[0]) - np.arctan2(fwd[1], fwd[0])
                pitch = np.arctan2(want[2], np.hypot(want[0], want[1])) * -1.0
                R = Rot.from_euler("zy", [yaw * local[b][1], pitch * local[b][1]]).as_matrix() @ R
            if b == "head":
                nod = st.get("nod", 0.0) * np.sin(2 * np.pi * t / 0.9) ** 2
                micro = 0.02 * np.sin(2 * np.pi * t / 3.1 + ph[4])
                R = Rot.from_euler("zy", [micro, 0.25 * nod + 0.015 * np.sin(2 * np.pi * t / 2.3)]).as_matrix() @ R
            if b.startswith("orbicularis03") and self._blink(t):
                R = Rot.from_rotvec(np.array([0, 0.9, 0])).as_matrix() @ R
            if b == "jaw" and jaw:
                R = Rot.from_rotvec(np.array([0, 1.0, 0]) * jaw).as_matrix() @ R
            Rt[b], Hp[b] = R, hp
        if hand is not None:
            # two-link IK for the right arm in the person's frame
            tgt = self.R0.T @ (hand - self.p0)
            sh = Hp["upperarm01.R"]
            L1 = np.linalg.norm(B["lowerarm01.R"]["head"] - B["upperarm01.R"]["head"])
            L2 = np.linalg.norm(B["wrist.R"]["head"] - B["lowerarm01.R"]["head"])
            hl = 0.08; v = tgt - sh; dist = np.linalg.norm(v); u = v / dist
            wrist = sh + u * max(min(dist - hl, L1 + L2 - 1e-3), 0.1)
            dd = np.linalg.norm(wrist - sh)
            a = (L1 ** 2 - L2 ** 2 + dd ** 2) / (2 * dd); h = np.sqrt(max(L1 ** 2 - a ** 2, 0))
            hint = self.state["elbow_hint"]; perp = hint - u * (hint @ u); perp /= np.linalg.norm(perp)
            elbow = sh + u * a + perp * h
            for b, pt in (("upperarm01.R", elbow), ("lowerarm01.R", wrist), ("wrist.R", wrist + (wrist - elbow) / np.linalg.norm(wrist - elbow))):
                p = B[b]["parent"]; Rp = Rt[p]
                R = Rp
                d0 = R @ (B[b]["tail"] - B[b]["head"])
                want = pt - Hp[b]
                R = _rot_between(d0, want) @ R
                Rt[b] = R
                self._repropagate(b, Rt, Hp)
                # palm up for the hand-over
                if b == "wrist.R":
                    ax = want / np.linalg.norm(want)
                    Rt[b] = Rot.from_rotvec(ax * self.state.get("palm", 1.4)).as_matrix() @ Rt[b]
                    self._repropagate(b, Rt, Hp, skip_self=True)
        return Rt, Hp

    def _blink(self, t):
        if not hasattr(self, "_blinks"):
            bt, x = [], 0.0
            while x < 600: x += self.rng.uniform(2.0, 5.5); bt.append(x)
            self._blinks = np.array(bt)
        k = np.searchsorted(self._blinks, t)
        return any(0 <= t - self._blinks[j] < 0.13 for j in (k - 1, k) if 0 <= j < len(self._blinks))

    def _is_desc(self, c, b):
        while c:
            c = self.bones[c]["parent"]
            if c == b: return True
        return False

    def _repropagate(self, b, Rt, Hp, skip_self=False):
        """after Rt[b] changed: move every descendant rigidly with it (keeps their pose relative to b)."""
        B = self.bones
        for c in self.order:
            if c != b and self._is_desc(c, b):
                p = B[c]["parent"]
                Hp[c] = Hp[p] + Rt[p] @ (B[c]["head"] - B[p]["head"])
                Rt[c] = Rt[p]

    def reach_info(self):
        B = self.bones
        L1 = np.linalg.norm(B["lowerarm01.R"]["head"] - B["upperarm01.R"]["head"])
        L2 = np.linalg.norm(B["wrist.R"]["head"] - B["lowerarm01.R"]["head"])
        return L1 + L2 + 0.08

    def posed(self):
        st = self.state
        want = st.get("lean_user", 0.0)
        if st["hand"] is not None:
            tgt = self.R0.T @ (st["hand"] - self.p0); reach = self.reach_info() - 0.015
            for ln in np.arange(max(want, getattr(self, "_lean_prev", 0.0) - 0.1), st.get("lean_max", 1.5) + 0.01, 0.1):
                st["lean"] = ln
                _, Hp = self._pose_mats()
                if np.linalg.norm(tgt - Hp["upperarm01.R"]) <= reach: break
            want = st["lean"]; self._lean_prev = want
        cur = getattr(self, "_lean_cur", 0.0)
        self._lean_cur = cur + 0.12 * (want - cur)
        st["lean"] = self._lean_cur
        Rt, Hp = self._pose_mats()
        n = len(self.order)
        Ra = np.stack([Rt[b] for b in self.order]); Ha = np.stack([Hp[b] for b in self.order])
        H0 = np.stack([self.bones[b]["head"] for b in self.order])
        Vr = self.rest[self.Wv]
        out = np.einsum("nij,nj->ni", Ra[self.Wb], Vr - H0[self.Wb]) + Ha[self.Wb]
        V = np.zeros_like(self.rest)
        np.add.at(V, self.Wv, out * self.Ww[:, None])
        return V @ self.R0.T + self.p0

    # ------------------------------------------------------------------ MuJoCo
    def _lap(self, T, idx):
        import scipy.sparse as sp
        remap = -np.ones(len(self.rest), int); remap[idx] = np.arange(len(idx)); TT = remap[T]
        r = np.concatenate([TT[:, 0], TT[:, 1], TT[:, 2], TT[:, 1], TT[:, 2], TT[:, 0]])
        c = np.concatenate([TT[:, 1], TT[:, 2], TT[:, 0], TT[:, 0], TT[:, 1], TT[:, 2]])
        A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(idx), len(idx))); A.data[:] = 1
        deg = np.asarray(A.sum(1)).ravel()
        return sp.diags(1 / np.maximum(deg, 1)) @ A

    def _ramp(self, T, idx, rings=3):
        """0 on the part's open boundary rising to 1 after `rings` vertex rings."""
        from collections import Counter
        e = Counter()
        for a, b, c in T:
            for u, v in ((a, b), (b, c), (c, a)): e[(min(u, v), max(u, v))] += 1
        bd = set(); [bd.update(k) for k, n in e.items() if n == 1]
        dist = {v: 0 for v in bd}
        nbr = {}
        for (u, v) in e: nbr.setdefault(u, []).append(v); nbr.setdefault(v, []).append(u)
        front = list(bd)
        for r in range(1, rings + 1):
            nxt = []
            for u in front:
                for v in nbr.get(u, []):
                    if v not in dist: dist[v] = r; nxt.append(v)
            front = nxt
        return np.array([min(dist.get(v, rings), rings) / rings for v in idx])

    def part_verts(self, V):
        out = []
        if not hasattr(self, "_R"):
            self._R = {name: (self._ramp(T, np.arange(self.clipM[name].shape[0]), 4) if name in self.clipM else self._ramp(T, np.unique(T)))
                       for name, T, off, _ in self.parts if name in ("hair", "shirt", "trousers")}
        if not hasattr(self, "_L"):
            self._L = {name: self._lap(T, np.unique(T)) for name, T, off, _ in self.parts if name in ("shirt", "trousers")}
        Nb = None
        for name, T, off, _ in self.parts:
            if name in self.clipM:
                M = self.clipM[name]; idx = np.arange(M.shape[0]); P = M @ V[:M.shape[1]]
                if Nb is None: Nb = _normals(V, self._body)[:M.shape[1]]
                N = M @ Nb; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
                sc = (0.0012 + (off - 0.0012) * self._R[name])[:, None] if name in self._R else off
                P = P + sc * N
                out.append((name, idx, P)); continue
            idx = np.unique(T)
            P = V[idx]
            if off:
                sc = (-0.002 + (off + 0.002) * self._R[name])[:, None] if name in self._R else off
                P = P + sc * _normals(V, T)[idx]
            if name in self._L:
                for k in range(30):           # Taubin smoothing: removes body detail without shrinking
                    lam = 0.5 if k % 2 == 0 else -0.53
                    P = P + lam * (self._L[name] @ P - P)
            out.append((name, idx, P))
        return out

    def xml(self):
        self.V = self.posed()
        assets, geoms = "", ""
        for (name, T, off, rgba), (_, idx, P) in zip(self.parts, self.part_verts(self.V)):
            if name in self.clipM: TT = T
            else:
                remap = -np.ones(len(self.V), int); remap[idx] = np.arange(len(idx)); TT = remap[T]
            assets += (f'<mesh name="person_{name}" vertex="{" ".join(f"{x:.5f}" for x in P.ravel())}" '
                       f'face="{" ".join(map(str, TT.ravel()))}" inertia="shell" smoothnormal="true"/>')
            spec = "0.35" if name in ("hair", "eyes") else "0.15"
            assets += f'<material name="pm_{name}" rgba="{" ".join(map(str, rgba))}" specular="{spec}" shininess="0.3"/>'
            geoms += f'<geom name="person_{name}" type="mesh" mesh="person_{name}" material="pm_{name}" {G}/>'
        return assets, f'<body name="person" pos="0 0 0">{geoms}</body>'

    def bind(self, m):
        """remember the compiled mesh frames, so new vertices can be written in place."""
        import mujoco
        self.mid = [m.mesh(f"person_{n}").id for n, *_ in self.parts]
        self.mframe = []
        for k, mid in enumerate(self.mid):
            pos = m.mesh_pos[mid].copy(); q = m.mesh_quat[mid]
            R = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            self.mframe.append((pos, R))
            gid = m.geom(f"person_{self.parts[k][0]}").id
            self.gid = getattr(self, "gid", []) + [gid]

    def update(self, m, d, ctx=None):
        """re-skin and upload the new vertices (ctx: the renderer's MjrContext)."""
        import mujoco
        V = self.posed()
        for (name, idx, P), mid, (pos, R), gid in zip(self.part_verts(V), self.mid, self.mframe, self.gid):
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            m.mesh_vert[a:a + n] = (P - pos) @ R
            fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            Tm = m.mesh_face[fa:fa + fn]; Vm = m.mesh_vert[a:a + n]
            Nm = _normals(Vm, Tm)
            na = m.mesh_normaladr[mid]; nn = m.mesh_normalnum[mid]
            FN = m.mesh_facenormal[fa:fa + fn]
            Nn = np.zeros((nn, 3)); Nn[FN.ravel()] = Nm[Tm.ravel()]
            m.mesh_normal[na:na + nn] = Nn
            if ctx is not None:
                mujoco.mjr_uploadMesh(m, ctx, mid)
