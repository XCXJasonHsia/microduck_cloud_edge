"""Build CPU MuJoCo scenes from reusable local MJCF primitives and TOML layouts."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import tomllib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "scenes"
ROBOT = ROOT / "src/mjlab_microduck/robot/microduck"
OUTPUT = SCENES / "generated"


def vector(values):
    return " ".join(f"{v:.10g}" for v in values)


def layouts(name, stack=()):
    if name in stack or name not in available():
        raise ValueError(f"Unknown or recursive layout: {name}")
    with (SCENES / "layouts" / f"{name}.toml").open("rb") as f:
        config = tomllib.load(f)
    for child in config.pop("include", []):
        yield from layouts(child, (*stack, name))
    unknown = config.keys() - {"objects", "ramps", "stairs", "bumps", "rough"}
    if unknown:
        raise ValueError(f"Unknown sections in {name}: {unknown}")
    yield config


def available():
    return sorted(p.stem for p in (SCENES / "layouts").glob("*.toml"))


def add_object(world, templates, obj, keys):
    asset = obj["asset"]
    body, movable = templates[asset]
    body = deepcopy(body)
    name = obj.get("name", asset)
    pos = obj["position"]
    yaw = math.radians(obj.get("yaw_deg", 0))
    quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    body.attrib.update(name=name, pos=vector(pos), quat=vector(quat))
    if movable:
        ET.SubElement(body, "freejoint", name=name + "_free")
        geoms = body.findall("geom")
        mass = sum(float(g.get("mass")) for g in geoms)
        for geom in geoms:
            geom.set("mass", str(float(geom.get("mass")) * obj.get("mass", mass) / mass))
        # The scene includes full robot keyframes. Append each toy in worldbody order.
        for key in keys:
            key.set("qpos", key.get("qpos").rstrip() + " " + vector([*pos, *quat]))
    world.append(body)


def add_terrain(world, assets, config):
    def box(parent, pos, half, material, **attrs):
        ET.SubElement(parent, "geom", type="box", pos=vector(pos), size=vector(half),
                      material=material, **attrs)

    for r in config.get("ramps", []):
        x, y = r["xy"]
        a = math.radians(r["angle_deg"])
        length, width = r["length"], r["width"]
        rise, run = length * math.sin(a), length * math.cos(a)
        # Local top edge starts exactly at z=0. Bury the lower face below the floor.
        half = rise / (2 * math.cos(a)) + .005
        box(world, (x + run/2 + half*math.sin(a), y, rise/2 - half*math.cos(a)),
            (length/2, width/2, half), "slate", euler=vector([0, -a, 0]))
        box(world, (x + run + .17, y, rise/2), (.17, width/2, rise/2), "aqua")

    for s in config.get("stairs", []):
        x, y = s["xy"]
        d = s["depth"]
        for i in range(s["count"]):
            h = (i + 1) * s["height"]
            box(world, (x + d*(i + .5), y, h/2), (d/2, s["width"]/2, h/2),
                ("oak", "walnut")[i % 2])

    for b in config.get("bumps", []):
        x, y = b["xy"]
        w = b["width"] / 2
        ET.SubElement(world, "geom", type="capsule", material="ochre",
                      fromto=vector([x, y-w, 0, x, y+w, 0]), size=str(b["radius"]))

    for r in config.get("rough", []):
        z = np.random.default_rng(r["seed"]).random((33, 41))
        z[[0, -1], :] = z[:, [0, -1]] = 0
        name = f"rough_{len(assets.findall('hfield'))}"
        ET.SubElement(assets, "hfield", name=name, nrow=str(z.shape[0]), ncol=str(z.shape[1]),
                      size=vector([r["length"]/2, r["width"]/2, r["height"], .01]),
                      elevation=vector(z.ravel()))
        ET.SubElement(world, "geom", type="hfield", hfield=name, material="teal",
                      pos=vector([*r["xy"], 0]))


def assemble(name):
    configs = list(layouts(name))
    scene = ET.parse(ROBOT / "scene.xml").getroot()
    # Inline the exported robot so its meshdir is resolved from the generated XML.
    include = scene.find("include")
    robot = ET.parse(ROBOT / include.get("file")).getroot()
    robot.find("compiler").set("meshdir", (ROBOT / "assets").relative_to(OUTPUT, walk_up=True).as_posix())
    scene.remove(include)
    scene[:0] = list(robot)
    scene.set("model", name)
    world = scene.find("worldbody/geom[@name='floor']/..")
    assets = scene.find("asset/material[@name='groundplane']/..")
    room = ET.parse(SCENES / "assets/room.xml").getroot()
    assets.extend(room.find("asset"))
    world.extend(room.find("worldbody"))
    floor = assets.find("texture[@name='groundplane']")
    floor.attrib.update(rgb1=".74 .65 .53", rgb2=".70 .60 .49", markrgb=".62 .51 .40")
    assets.find("material[@name='groundplane']").attrib.update(texrepeat="1 1", reflectance="0")
    close = name == "pickup_test"
    world.find("light").set("diffuse", ".54 .54 .54")
    scene.find("visual/headlight").set("diffuse", ".45 .45 .45")
    ET.SubElement(scene, "statistic", center=".1 0 .11", extent=".52" if close else "1.7")
    scene.find("visual/global").attrib.update(azimuth="110", elevation="-28")
    ET.SubElement(scene.find("visual"), "map", znear=".005", zfar="40", fogstart="15", fogend="35")
    keys = scene.findall("keyframe/key")
    templates = {}
    for library in ("furniture", "toys"):
        for body in ET.parse(SCENES / "assets" / f"{library}.xml").getroot():
            templates[body.get("name")] = (body, library == "toys")
    for config in configs:
        for obj in config.get("objects", []):
            add_object(world, templates, obj, keys)
        add_terrain(world, assets, config)
    ET.indent(scene)
    return ET.ElementTree(scene)


def build(name):
    tree = assemble(name)
    OUTPUT.mkdir(exist_ok=True)
    dest = OUTPUT / f"{name}.xml"
    with tempfile.NamedTemporaryFile(dir=OUTPUT, suffix=".xml", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        tree.write(path, encoding="utf-8")
        model = mujoco.MjSpec.from_file(str(path)).compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("STAND").id)
        mujoco.mj_forward(model, data)
        # Exclude internal robot contacts. Ignore small sole contact with the floor.
        trunk = model.body("trunk_base").id
        floor = model.geom("floor").id
        for c in data.contact:
            if c.dist >= -.0005:
                continue
            robot = model.body_rootid[model.geom_bodyid[c.geom]] == trunk
            if robot.all() or (robot.any() and floor in c.geom):
                continue
            names = [model.body(model.geom_bodyid[g]).name for g in c.geom]
            raise ValueError(f"Initial penetration {c.dist:.5f} m between {names}")
        path.replace(dest)
    finally:
        path.unlink(missing_ok=True)
    print(f"{dest.relative_to(ROOT)}  ({model.nu} actuators, {model.ngeom} geoms)")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", nargs="?", default="complete", choices=available())
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print(*available(), sep="\n")
    else:
        for layout in available() if args.all else [args.layout]:
            build(layout)
