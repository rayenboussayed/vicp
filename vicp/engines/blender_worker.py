"""Build and render a vicp scene headless. Runs inside Blender (``blender -b -P blender_worker.py -- job.json``)
or with the bpy module (``python blender_worker.py job.json``). Imports nothing but bpy and the standard library.

Rules from real runs: factory settings, meshes built with bmesh (not bpy.ops in loops), the render device enabled
and printed, frames written to disk one by one so a crash loses one frame, low process priority.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import bpy  # first: with the bpy wheel, bmesh and mathutils become importable only once bpy is loaded

# isort: split
import bmesh
from mathutils import Euler, Vector

GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")


def rgba(color: str) -> tuple[float, float, float, float]:
    h = color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    a = int(h[6:8], 16) / 255 if len(h) == 8 else 1.0
    return (r**2.2, g**2.2, b**2.2, a)  # sRGB hex to Blender's linear colour


def enable_gpu(prefs: Any) -> str | None:
    """Switch Cycles to the first GPU backend that has a device; None when there is no GPU."""
    for backend in GPU_BACKENDS:
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type != "CPU" for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type != "CPU"
            return backend
    return None


def mesh(kind: str, size: float) -> Any:
    bm = bmesh.new()
    r = size / 2
    match kind:
        case "cube":
            bmesh.ops.create_cube(bm, size=size)
        case "sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=r)
        case "cylinder" | "cone":
            bmesh.ops.create_cone(
                bm, cap_ends=True, segments=48, radius1=r, radius2=r if kind == "cylinder" else 0, depth=size
            )
        case "plane":
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=r)
        case _:  # torus: spin a small circle around the Z axis
            ring = bmesh.ops.create_circle(
                bm, segments=24, radius=r * 0.25, matrix=Euler((math.pi / 2, 0, 0)).to_matrix().to_4x4()
            )
            bmesh.ops.translate(bm, verts=ring["verts"], vec=(r * 0.75, 0, 0))
            bmesh.ops.spin(
                bm,
                geom=bm.verts[:] + bm.edges[:],
                cent=(0, 0, 0),
                axis=(0, 0, 1),
                angle=2 * math.pi,
                steps=48,
                use_duplicate=False,
            )
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    data = bpy.data.meshes.new(kind)
    bm.to_mesh(data)
    bm.free()
    return data


def material(spec: dict[str, Any]) -> Any:
    mat = bpy.data.materials.new("mat")  # Blender 5 creates the node tree; use_nodes is deprecated
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba(spec["color"])
    bsdf.inputs["Metallic"].default_value = spec["metallic"]
    bsdf.inputs["Roughness"].default_value = spec["roughness"]
    bsdf.inputs["Transmission Weight"].default_value = spec["transmission"]
    if spec["emission"]:
        bsdf.inputs["Emission Color"].default_value = rgba(spec["emission"])
        bsdf.inputs["Emission Strength"].default_value = spec["emission_strength"]
    return mat


def add_object(spec: dict[str, Any], assets: dict[str, str], scene: Any) -> Any:
    kind = spec["type"]
    if kind == "model":
        path = assets[spec["model"]]
        ext = Path(path).suffix.lower()
        before = set(bpy.data.objects)
        {
            ".glb": bpy.ops.import_scene.gltf,
            ".gltf": bpy.ops.import_scene.gltf,
            ".obj": bpy.ops.wm.obj_import,
            ".stl": bpy.ops.wm.stl_import,
        }[ext](filepath=path)
        imported = [o for o in bpy.data.objects if o not in before and o.parent is None]
        obj = bpy.data.objects.new(spec["name"], None)  # an empty parent carries the transform and keyframes
        scene.collection.objects.link(obj)
        for child in imported:
            child.parent = obj
    elif kind == "text":
        curve = bpy.data.curves.new(spec["name"], "FONT")
        curve.body, curve.extrude, curve.size = spec["text"] or "", spec["extrude"], spec["size"]
        curve.align_x = curve.align_y = "CENTER"
        obj = bpy.data.objects.new(spec["name"], curve)
        scene.collection.objects.link(obj)
        obj.data.materials.append(material(spec["material"]))
    else:
        obj = bpy.data.objects.new(spec["name"], mesh(kind, spec["size"]))
        scene.collection.objects.link(obj)
        obj.data.materials.append(material(spec["material"]))
        for poly in obj.data.polygons:
            poly.use_smooth = spec["smooth"] and kind != "cube"
        if spec["bevel"]:
            mod = obj.modifiers.new("bevel", "BEVEL")
            mod.width, mod.segments = spec["bevel"], 3
    obj.location, obj.scale = spec["location"], spec["scale"]
    obj.rotation_euler = [math.radians(a) for a in spec["rotation"]]
    for key in spec["keyframes"]:
        for prop in ("location", "rotation", "scale"):
            if key[prop] is not None:
                value = [math.radians(a) for a in key[prop]] if prop == "rotation" else key[prop]
                path = "rotation_euler" if prop == "rotation" else prop
                setattr(obj, path, value)
                obj.keyframe_insert(data_path=path, frame=key["frame"])
    return obj


def aim(cam: Any, location: Any, target: Any) -> None:
    cam.location = location
    cam.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()


def build(job: dict[str, Any]) -> Any:
    s, assets = job["scene"], job["assets"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    for spec in s["objects"]:
        add_object(spec, assets, scene)
    for spec in s["lights"]:
        data = bpy.data.lights.new(spec["type"], spec["type"].upper())
        data.energy, data.color = spec["energy"], rgba(spec["color"])[:3]
        if spec["type"] == "area":
            data.size = spec["size"]
        light = bpy.data.objects.new(spec["type"], data)
        scene.collection.objects.link(light)
        light.location, light.rotation_euler = spec["location"], [math.radians(a) for a in spec["rotation"]]
    c = s["camera"]
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    cam.data.lens = c["lens"]
    scene.collection.objects.link(cam)
    scene.camera = cam
    aim(cam, c["location"], c["look_at"])
    state = {"location": c["location"], "look_at": c["look_at"]}
    for key in c["keyframes"]:
        state = {k: key[k] if key[k] is not None else state[k] for k in state}
        aim(cam, state["location"], state["look_at"])
        cam.keyframe_insert("location", frame=key["frame"])
        cam.keyframe_insert("rotation_euler", frame=key["frame"])
    world = bpy.data.worlds.new("world")
    scene.world = world
    background = world.node_tree.nodes["Background"]
    background.inputs["Strength"].default_value = s["world"]["strength"]
    if s["world"]["hdri"]:
        env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(assets[s["world"]["hdri"]])
        world.node_tree.links.new(env.outputs["Color"], background.inputs["Color"])
    else:
        background.inputs["Color"].default_value = rgba(s["world"]["color"])
    return scene


def configure(scene: Any, s: dict[str, Any], out_dir: str) -> str:
    wants_gpu = s["device"] != "cpu" and s["engine"] in ("auto", "cycles")
    gpu = enable_gpu(bpy.context.preferences.addons["cycles"].preferences) if wants_gpu else None
    engine = {"eevee": "BLENDER_EEVEE", "workbench": "BLENDER_WORKBENCH"}.get(s["engine"], "CYCLES")
    scene.render.engine = engine
    if engine == "CYCLES":
        scene.cycles.device = "GPU" if gpu else "CPU"
        scene.cycles.samples, scene.cycles.seed, scene.cycles.use_denoising = s["samples"], s["seed"], True
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = s["width"], s["height"], 100
    render.fps, render.film_transparent = s["fps"], s["transparent"]
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA" if s["transparent"] else "RGB"
    scene.frame_start, scene.frame_end = 1, s["frames"]
    render.filepath = str(Path(out_dir) / "frame_")
    device = f"{engine} on {'GPU ' + gpu if gpu else 'CPU'}"
    print(f"render device: {device}", flush=True)
    return device


def main(argv: list[str]) -> None:
    with contextlib.suppress(AttributeError, OSError):  # os.nice does not exist on Windows
        os.nice(5)
    job = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
    scene = build(job)
    device = configure(scene, job["scene"], job["out_dir"])
    started = time.monotonic()
    bpy.ops.render.render(animation=True)
    print(
        "VICP_RESULT "
        + json.dumps(
            {"device": device, "frames": job["scene"]["frames"], "seconds": round(time.monotonic() - started, 2)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv)
