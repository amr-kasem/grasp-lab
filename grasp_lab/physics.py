"""MuJoCo contact benchmark. No weld, teleport or artificial attachment."""

from .motion import command
import mujoco as mj


def model(s):
    fingers = ""
    for name, sign in [("left", -1), ("right", 1)]:
        fingers += f"""<body name="{name}" pos="{sign*.051} 0 -.060">
        <joint name="{name}" type="slide" axis="{-sign} 0 0" range="0 .045" damping="4"/>
        <geom type="box" size=".006 .016 .03" mass=".055" rgba=".13 .19 .25 1" friction="0.25 .002 .0001"/>
        <geom type="box" size=".009 .018 .009" pos="0 0 .026" mass=".01" rgba=".66 .75 .79 1"/>
        </body>"""
    rgb = " ".join(map(str, s.color))
    return mj.MjModel.from_xml_string(f"""<mujoco>
    <option timestep=".002" integrator="implicitfast" cone="elliptic" impratio="10"/>
    <visual><global offwidth="1400" offheight="1400"/><quality shadowsize="2048"/><headlight ambient=".38 .38 .38" diffuse=".52 .52 .52"/></visual>
    <default><geom solref=".006 1" solimp=".95 .99 .001"/></default>
    <asset><texture name="grid" type="2d" builtin="checker" rgb1=".18 .24 .28" rgb2=".2 .27 .31" width="256" height="256"/>
    <material name="surface" texture="grid" texrepeat="6 6" reflectance=".09"/></asset>
    <worldbody>
    <light pos="-.35 -.3 .8" dir=".32 .24 -1" diffuse=".72 .71 .68"/>
    <geom type="plane" size=".48 .48 .02" material="surface"/>
    <body name="object" pos="{s.x} {s.y} .0201"><freejoint/>
    <geom type="box" size="{s.width/2} {s.length/2} .020" mass="{s.mass}" friction="{s.friction} .002 .0001" rgba="{rgb} 1"/></body>
    <body name="carriage" pos="0 0 .21" gravcomp="1">
    <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/><joint name="z" type="slide" axis="0 0 1"/>
    <geom type="box" size=".072 .028 .018" mass=".36" rgba=".82 .88 .91 1"/>
    <geom type="box" size=".063 .024 .006" pos="0 0 -.023" mass=".05" rgba=".11 .16 .21 1"/>
    <geom type="cylinder" size=".022 .025" pos="0 0 .042" mass=".065" rgba=".13 .54 .59 1"/>
    <geom type="cylinder" size=".016 .15" pos="0 0 .21" mass=".08" rgba=".52 .61 .68 1"/>
    {fingers}</body></worldbody>
    <actuator>
    <position joint="x" kp="4800" kv="110"/><position joint="y" kp="4800" kv="110"/><position joint="z" kp="4800" kv="110"/>
    <position joint="left" kp="580" kv="7" forcerange="-9 9"/><position joint="right" kp="580" kv="7" forcerange="-9 9"/>
    </actuator></mujoco>""")


def run(s, goal, trace=None):
    m = model(s)
    d = mj.MjData(m)
    low = 1.0
    for i in range(1601):
        d.ctrl[:] = command(i * 0.002, goal)
        mj.mj_step(m, d)
        if trace is not None and i % 25 == 0:
            trace.append(d.qpos.copy())
        if i >= 1350:
            low = min(low, d.qpos[2] - 0.02)
    return dict(success=bool(low >= 0.075), min_lift_mm=round(float(low * 1000), 2))
