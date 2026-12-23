"""Render-only look of the experiment scene (shared by record.py and render_log.py)."""
import os
import numpy as np
import scene as S
VD = os.path.dirname(os.path.abspath(__file__))
VIS = f"""<asset><texture name="sky" type="skybox" builtin="gradient" rgb1=".96 .96 .95" rgb2=".86 .87 .88" width="256" height="256"/>
<texture name="fl" type="2d" file="{VD}/floor.png"/><material name="fl" texture="fl" texrepeat="6 6" reflectance="0.05"/>
<texture name="wood" type="2d" file="{VD}/wood.png"/><material name="wood" texture="wood" texrepeat="1 1" specular="0.3" shininess="0.3"/>
<material name="wall" rgba=".92 .91 .88 1"/>
<texture name="t_can" type="2d" file="{VD}/tex_can.png"/><material name="m_can" texture="t_can" specular=".8" shininess=".8" reflectance=".05"/>
<texture name="t_book" type="2d" file="{VD}/tex_book.png"/><material name="m_book" texture="t_book" specular=".2"/>
<texture name="t_sponge" type="2d" file="{VD}/tex_sponge.png"/><material name="m_sponge" texture="t_sponge" specular="0"/>
<texture name="t_orange" type="2d" file="{VD}/tex_orange.png"/><material name="m_orange" texture="t_orange" specular=".4" shininess=".6"/>
<material name="m_cup" rgba=".93 .93 .90 1" specular=".7" shininess=".9"/>
<material name="m_bottle" rgba=".35 .62 .85 .85" specular=".9" shininess=".9"/>
<material name="m_apple" rgba=".72 .08 .07 1" specular=".6" shininess=".7"/>
<material name="m_ball" rgba=".80 .88 .20 1" specular=".1"/>
<material name="m_banana" rgba=".95 .82 .22 1" specular=".3" shininess=".4"/>
<material name="m_marker" rgba=".10 .30 .75 1" specular=".5"/>
<material name="m_pen" rgba=".08 .08 .10 1" specular=".8" shininess=".8"/>
<material name="m_phone" rgba=".05 .05 .06 1" specular="1" shininess="1" reflectance=".15"/>
<material name="m_soap" rgba=".93 .80 .86 1" specular=".3"/>
<material name="m_toy_block" rgba=".85 .62 .30 1" specular=".2"/>
<material name="m_remote" rgba=".18 .18 .20 1" specular=".4"/>
<material name="m_watch" rgba=".75 .76 .78 1" specular="1" shininess="1" reflectance=".2"/>
<material name="m_glasses_case" rgba=".12 .16 .30 1" specular=".3"/></asset>"""
EXTRA = ('<light pos="1.5 -1.5 2.8" dir="-1 1 -1.6" diffuse=".45 .45 .45" specular=".2 .2 .2" castshadow="true"/>'
         '<light pos="-1 1.5 2.5" dir="1 -1 -1.4" diffuse=".25 .25 .27" castshadow="false"/>'
         '<geom type="plane" pos="-1.3 0 1.5" zaxis="1 0 0" size="3 1.5 .1" material="wall" contype="0" conaffinity="0"/>'
         '<geom type="plane" pos="0 1.9 1.5" zaxis="0 -1 0" size="3 1.5 .1" material="wall" contype="0" conaffinity="0"/>')
MESHMAP = {"apple": "013_apple", "orange": "017_orange", "ball": "056_tennis_ball"}
def vis_xml(rb, objs, base=None):
    """Render-only copy of the experiment scene: same bodies and joints, nicer looks.
    base: a ready physics scene XML (for example a skill scene with scanned objects and bins)."""
    x = S.scene_xml(rb, objs) if base is None else base.replace('<quality offsamples="0"/>', '')
    x = x.replace("<worldbody>", VIS + "<worldbody>" + EXTRA, 1)
    x = x.replace('<global offwidth="640" offheight="480"/>', '<global offwidth="1280" offheight="720"/><quality shadowsize="4096"/><headlight ambient=".35 .35 .35" diffuse=".35 .35 .35"/>')
    x = x.replace('size="2 2 .1" rgba=".85 .85 .85 1"', 'size="4 4 .1" material="fl"')
    x = x.replace('rgba=".55 .4 .3 1" friction="0.8 0.01 0.001"', 'material="wood" friction="0.8 0.01 0.001"')
    # gripper look (render only): finger links joining the housing to the pads, as on a real
    # parallel-jaw gripper; pads and housing keep the physics size and position
    x = x.replace('rgba=".9 .9 .9 1" mass="0.05"/>\n                    </body>\n                    <body name="fr"',
                  'rgba=".95 .45 .08 1" mass="0.05"/><geom type="box" pos="0.0475 0 -0.0055" size="0.0035 0.010 0.0295" rgba=".78 .80 .83 1" contype="0" conaffinity="0" mass="0"/><geom type="box" pos="0.0475 0 -0.031" size="0.006 0.0125 0.004" rgba=".25 .25 .27 1" contype="0" conaffinity="0" mass="0"/>\n                    </body>\n                    <body name="fr"')
    x = x.replace('rgba=".9 .9 .9 1" mass="0.05"/>\n                    </body>\n                  </body>',
                  'rgba=".95 .45 .08 1" mass="0.05"/><geom type="box" pos="-0.0475 0 -0.0055" size="0.0035 0.010 0.0295" rgba=".78 .80 .83 1" contype="0" conaffinity="0" mass="0"/><geom type="box" pos="-0.0475 0 -0.031" size="0.006 0.0125 0.004" rgba=".25 .25 .27 1" contype="0" conaffinity="0" mass="0"/>\n                    </body>\n                  </body>')
    x = x.replace('<geom contype="2" conaffinity="0" type="box" size="0.05 0.012 0.015" rgba=".2 .2 .2 1" mass="0.3"/>',
                  '<geom contype="2" conaffinity="0" type="box" size="0.05 0.012 0.015" rgba=".16 .17 .19 1" mass="0.3"/><geom type="cylinder" size="0.032 0.004" pos="0 0 -0.019" rgba=".55 .57 .6 1" contype="0" conaffinity="0" mass="0"/>')
    x = x.replace('<site name="tcp" pos="0 0 0.09" size="0.005" rgba="1 0 0 1"/>', '<site name="tcp" pos="0 0 0.09" size="0.005" rgba="1 0 0 0"/>')
    import re as _re
    assets = []
    for o in objs:
        if "shape" not in o:      # scanned-object scene: its own textured meshes are already in base
            continue
        mesh = MESHMAP.get(o["label"])
        if mesh and not os.path.exists(os.path.join(VD, "objmesh", mesh, "extents.npy")):
            mesh = None     # YCB meshes not downloaded (python get_assets.py --ycb): plain material instead
        if mesh:            # scanned object mesh (YCB, CC BY 4.0) stretched to the exact physics shape; physics shape hidden
            dd = os.path.join(VD, "objmesh", mesh); ex = np.load(f"{dd}/extents.npy"); sz = o["size"]
            dims = [2 * sz[0], 2 * sz[0], 2 * sz[1]] if o["shape"] == "cylinder" else [2 * sz[0]] * 3
            sc_ = [dims[i] / ex[i] for i in range(3)]
            assets.append(f'<texture name="tx_{o["name"]}" type="2d" file="{dd}/texture.png"/><material name="mt_{o["name"]}" texture="tx_{o["name"]}" specular=".4" shininess=".5"/>'
                          f'<mesh name="ms_{o["name"]}" file="{dd}/mesh.obj" scale="{sc_[0]:.4f} {sc_[1]:.4f} {sc_[2]:.4f}"/>')
            x = _re.sub(rf'(<geom name="{o["name"]}_g"[^>]*?)rgba="[^"]*"([^>]*/>)',
                        rf'\1rgba="0 0 0 0"\2<geom type="mesh" mesh="ms_{o["name"]}" material="mt_{o["name"]}" contype="0" conaffinity="0" mass="0"/>', x)
        else:               # realistic material on the exact physics shape (size and shape unchanged)
            mat = "m_" + o["label"].replace(" ", "_")
            extra = ""
            if o["label"] == "cup":     # a filled cup: the physics cylinder is solid, so the top is drawn closed
                r_, h_ = o["size"]
                extra = (f'<geom type="cylinder" size="{r_*0.86:.4f} 0.0008" pos="0 0 {h_ + 0.0002:.4f}" rgba=".23 .12 .06 1" contype="0" conaffinity="0" mass="0"/>')
            x = _re.sub(rf'(<geom name="{o["name"]}_g"[^>]*?)rgba="[^"]*"([^>]*/>)', rf'\1material="{mat}"\2{extra}', x)
    x = x.replace("</asset>", "".join(assets) + "</asset>", 1)
    return x

