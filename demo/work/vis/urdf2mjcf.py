"""Convert a URDF (visual meshes only) to an MJCF <body> tree for rendering.
DAE/STL meshes are converted to OBJ per material with trimesh; colours kept."""
import os, sys, re, xml.etree.ElementTree as ET
import numpy as np, trimesh
from scipy.spatial.transform import Rotation as Rot


def _collada_fallback(path):
    """Some published DAE files (e.g. myBuddy joint4) put their geometry under library_nodes
    reached through instance_node, with a material that does not exist; trimesh then loads
    nothing. Walk the node tree ourselves and bake every instanced geometry."""
    import collada
    c = collada.Collada(path, ignore=[collada.common.DaeBrokenRefError, collada.common.DaeUnsupportedError])
    geo = {}
    for g in c.geometries:
        tris = []
        for p in g.primitives:
            t = p.triangleset() if hasattr(p, "triangleset") else p
            tris.append(t.vertex[t.vertex_index].reshape(-1, 3))
        if tris:
            geo[g.id] = np.concatenate(tris)
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    root = ET.parse(path).getroot()
    lib = {n.get("id"): n for n in root.findall(".//c:library_nodes//c:node", ns)}
    meshes = []
    def walk(node, T):
        m = node.find("c:matrix", ns)
        if m is not None:
            T = T @ np.array([float(v) for v in m.text.split()]).reshape(4, 4)
        for ig in node.findall("c:instance_geometry", ns):
            V = geo.get(ig.get("url").lstrip("#"))
            if V is not None:
                W = (T[:3, :3] @ V.T).T + T[:3, 3]
                meshes.append(trimesh.Trimesh(W, np.arange(len(W)).reshape(-1, 3), process=True))
        for inn in node.findall("c:instance_node", ns):
            tgt = lib.get(inn.get("url").lstrip("#"))
            if tgt is not None: walk(tgt, T)
        for ch in node.findall("c:node", ns):
            walk(ch, T)
    for vs in root.findall(".//c:visual_scene", ns):
        for n in vs.findall("c:node", ns):
            walk(n, np.eye(4))
    sc = trimesh.Scene()
    for k, mm in enumerate(meshes):
        sc.add_geometry(mm, geom_name=f"g{k}")
    return sc

def rpy_quat(rpy):
    q = Rot.from_euler("xyz", rpy).as_quat()   # URDF rpy: fixed-axis X,Y,Z
    return [q[3], q[0], q[1], q[2]]

class Conv:
    def __init__(self, urdf, pkg_roots, outdir, prefix, skip_links=(), default_rgba=(0.7, 0.7, 0.7, 1), rgba_map=None, mesh_scale=1.0):
        self.ms = mesh_scale
        self.t = ET.parse(urdf).getroot(); self.roots = pkg_roots; self.out = outdir; self.p = prefix
        self.skip = set(skip_links); self.default = default_rgba; self.rgba_map = rgba_map or {}
        os.makedirs(outdir, exist_ok=True)
        self.links = {l.get("name"): l for l in self.t.findall("link")}
        self.joints = self.t.findall("joint")
        self.children = {}
        for j in self.joints: self.children.setdefault(j.find("parent").get("link"), []).append(j)
        kids = {j.find("child").get("link") for j in self.joints}
        self.root = [n for n in self.links if n not in kids][0]
        self.assets = []; self.n = 0
    def path(self, fn):
        if fn.startswith("package://"):
            rel = fn[len("package://"):]
            for r in self.roots:
                p = os.path.join(r, rel)
                if os.path.exists(p): return p
        return fn
    def mesh_geoms(self, vis, link):
        g = vis.find("geometry/mesh")
        if g is None: return ""
        src = self.path(g.get("filename"))
        scale = [float(s) for s in (g.get("scale") or "1 1 1").split()]
        o = vis.find("origin"); xyz = [float(v) for v in (o.get("xyz") if o is not None and o.get("xyz") else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy") if o is not None and o.get("rpy") else "0 0 0").split()]
        mat = vis.find("material"); mrgba = None
        if mat is not None and mat.find("color") is not None: mrgba = [float(v) for v in mat.find("color").get("rgba").split()]
        sc = trimesh.load(src, force="scene")
        if not sc.geometry and src.lower().endswith(".dae"):
            sc = _collada_fallback(src)
        unit = (0.001 if sc.extents is not None and max(sc.extents) > 5 else 1.0) if self.ms == 'auto' else self.ms
        out = []
        for gname, geom in sc.geometry.items():
            # bake scene-graph transforms
            for node in sc.graph.geometry_nodes.get(gname, [None]):
                T = sc.graph.get(node)[0] if node is not None else np.eye(4)
                gm = geom.copy(); gm.apply_transform(T); gm.apply_scale(np.array(scale) * unit)
                if len(gm.faces) < 4 or gm.area < 1e-7: continue
                rgba = None
                try:
                    vm = gm.visual
                    if hasattr(vm, "material"):
                        m = vm.material
                        c = getattr(m, "diffuse", None)
                        if c is None and hasattr(m, "main_color"): c = m.main_color
                        if c is not None: rgba = [x / 255 for x in c[:4]]
                    elif hasattr(vm, "face_colors") and vm.kind == "face":
                        rgba = [x / 255 for x in vm.face_colors.mean(0)]
                except Exception: pass
                rgba = self.rgba_map.get(link, rgba or mrgba or list(self.default))
                self.n += 1
                mn = f"{self.p}m{self.n}"
                fn = os.path.join(self.out, mn + ".obj")
                trimesh.Trimesh(gm.vertices, gm.faces, process=False).export(fn)
                self.assets.append(f'<mesh name="{mn}" file="{os.path.abspath(fn)}" inertia="shell"/>')
                q = rpy_quat(rpy)
                out.append(f'<geom type="mesh" mesh="{mn}" pos="{xyz[0]} {xyz[1]} {xyz[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {max(rgba[3],1):.3f}" contype="0" conaffinity="0" group="1" mass="0"/>')
        return "".join(out)
    def body(self, link, jel=None):
        if link in self.skip: return ""
        s = []
        if jel is not None:
            o = jel.find("origin"); xyz = (o.get("xyz") if o is not None and o.get("xyz") else "0 0 0")
            rpy = [float(v) for v in (o.get("rpy") if o is not None and o.get("rpy") else "0 0 0").split()]
            q = rpy_quat(rpy)
            s.append(f'<body name="{self.p}{link}" pos="{xyz}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">')
            if jel.get("type") in ("revolute", "continuous"):
                ax = jel.find("axis").get("xyz") if jel.find("axis") is not None else "1 0 0"
                lim = jel.find("limit")
                rng = f' range="{lim.get("lower")} {lim.get("upper")}" limited="true"' if (lim is not None and jel.get("type") == "revolute") else ' limited="false"'
                s.append(f'<joint name="{self.p}{jel.get("name")}" axis="{ax}"{rng}/>')
            elif jel.get("type") == "prismatic":
                ax = jel.find("axis").get("xyz"); lim = jel.find("limit")
                s.append(f'<joint name="{self.p}{jel.get("name")}" type="slide" axis="{ax}" range="{lim.get("lower")} {lim.get("upper")}" limited="true"/>')
        else:
            s.append(f'<body name="{self.p}{link}" pos="POS" quat="QUAT">')
        s.append('<inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>')
        for v in self.links[link].findall("visual"): s.append(self.mesh_geoms(v, link))
        for j in self.children.get(link, []): s.append(self.body(j.find("child").get("link"), j))
        s.append("</body>")
        return "".join(s)
    def run(self):
        b = self.body(self.root)
        return "".join(self.assets), b
