"""Generate a self-contained Gazebo Jetty scene from one benchmark seed."""

AXES = ("x", "y", "z", "left", "right")


def box(name, xyz, dims, mass, color, mu=1.0, gravity=False, collision=True):
    a, b, c = dims
    ix, iy, iz = [mass * v / 12 for v in (b * b + c * c, a * a + c * c, a * a + b * b)]
    geom = f"<geometry><box><size>{a} {b} {c}</size></box></geometry>"
    contact = (
        f'<collision name="collision">{geom}<surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface></collision>'
        if collision
        else ""
    )
    return f"""<link name="{name}"><pose>{xyz} 0 0 0</pose><gravity>{str(gravity).lower()}</gravity>
    <inertial><mass>{mass}</mass><inertia><ixx>{ix}</ixx><iyy>{iy}</iyy><izz>{iz}</izz></inertia></inertial>
    {contact}<visual name="v">{geom}<material><diffuse>{color} 1</diffuse><ambient>{color} 1</ambient></material></visual></link>"""


def actuator(name, parent, child, axis, low, high, finger=False):
    kp, kd, limit = (580, 7, 9) if finger else (4800, 110, 150)
    return f"""<joint name="{name}" type="prismatic"><parent>{parent}</parent><child>{child}</child>
    <axis><xyz>{axis}</xyz><limit><lower>{low}</lower><upper>{high}</upper><effort>{limit}</effort><velocity>1</velocity></limit></axis></joint>
    <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">
    <joint_name>{name}</joint_name><topic>/grasp/cmd/{name}</topic><p_gain>{kp}</p_gain><i_gain>0</i_gain><d_gain>{kd}</d_gain>
    <cmd_min>{-limit}</cmd_min><cmd_max>{limit}</cmd_max></plugin>"""


def sdf(s):
    gantry = box(
        "rail", "0 0 .34", (0.04, 0.34, 0.025), 0.24, ".14 .33 .39", collision=False
    )
    gantry += box(
        "slide", "0 0 .31", (0.045, 0.045, 0.04), 0.18, ".12 .60 .55", collision=False
    )
    gantry += box("palm", "0 0 .21", (0.144, 0.055, 0.04), 0.55, ".78 .86 .92")
    gantry += actuator("x", "world", "rail", "1 0 0", -0.17, 0.17)
    gantry += actuator("y", "rail", "slide", "0 1 0", -0.17, 0.17)
    gantry += actuator("z", "slide", "palm", "0 0 1", -0.12, 0.02)
    for name, k in [("left", -1), ("right", 1)]:
        tip = name + "_pad"
        gantry += box(
            tip, f"{.051*k} 0 .15", (0.012, 0.032, 0.06), 0.065, ".10 .15 .20", 1.2
        )
        gantry += actuator(name, "palm", tip, f"{-k} 0 0", 0, 0.045, True)
    table = box(
        "desk", "0 0 -.025", (0.65, 0.65, 0.05), 2, " ".join(map(str, s.background))
    )
    obj = box(
        "block",
        "0 0 0",
        (s.width, s.length, 0.04),
        s.mass,
        " ".join(map(str, s.color)),
        s.friction,
        True,
    )
    return f"""<sdf version="1.10"><world name="lab">
    <physics name="fast" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <scene><ambient>.55 .55 .55 1</ambient><background>.12 .16 .20 1</background></scene>
    <light name="key" type="directional"><diffuse>.7 .7 .7 1</diffuse><direction>.3 .2 -1</direction></light>
    <model name="table"><static>true</static>{table}</model>
    <model name="payload"><pose>{s.x} {s.y} .0201 0 0 0</pose>{obj}</model>
    <model name="gantry">{gantry}
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">
    <topic>/grasp/joints</topic><update_rate>100</update_rate></plugin></model>
    </world></sdf>"""
