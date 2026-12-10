"""3D scenes rendered by Blender from a validated JSON description.

The scene is plain data (primitives, 3D text, imported glTF/OBJ/STL models, PBR materials, lights, a keyframed
look-at camera, a world colour or HDRI). ``blender_worker.py`` builds and renders it headless, either inside a
Blender binary (``VICP_BLENDER``) or with the ``bpy`` module of this interpreter. The worker file imports only
bpy and the standard library, so it runs in Blender's bundled Python too.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from ..schemas import AssetRef, Color, Strict

Vec3 = tuple[float, float, float]
WORKER = Path(__file__).with_name("blender_worker.py")


class Material(Strict):
    color: Color = "#cccccc"
    metallic: float = Field(0.0, ge=0, le=1)
    roughness: float = Field(0.5, ge=0, le=1)
    transmission: float = Field(0.0, ge=0, le=1, description="Glass when 1")
    emission: Color | None = None
    emission_strength: float = Field(0.0, ge=0, le=1000)


class ObjectKey(Strict):
    frame: int = Field(ge=1)
    location: Vec3 | None = None
    rotation: Vec3 | None = Field(None, description="Degrees")
    scale: Vec3 | None = None


class Object3D(Strict):
    name: str = Field(min_length=1, max_length=63)
    type: Literal["cube", "sphere", "cylinder", "cone", "torus", "plane", "text", "model"]
    text: str | None = Field(None, description="For type 'text'")
    model: AssetRef | None = Field(None, description="For type 'model': a .glb/.gltf/.obj/.stl asset")
    size: float = Field(1.0, gt=0)
    location: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)
    material: Material = Field(default_factory=Material)
    smooth: bool = True
    bevel: float = Field(0.0, ge=0, le=1)
    extrude: float = Field(0.1, ge=0, le=5, description="Depth of 3D text")
    keyframes: list[ObjectKey] = Field(default_factory=list)


class Light(Strict):
    type: Literal["sun", "point", "area", "spot"] = "sun"
    location: Vec3 = (4.0, -4.0, 6.0)
    rotation: Vec3 = (40.0, 0.0, 45.0)
    energy: float = Field(3.0, ge=0, description="W for point/area/spot, strength for sun")
    color: Color = "#ffffff"
    size: float = Field(1.0, ge=0)


class CameraKey(Strict):
    frame: int = Field(ge=1)
    location: Vec3 | None = None
    look_at: Vec3 | None = None


class Camera(Strict):
    location: Vec3 = (7.0, -7.0, 5.0)
    look_at: Vec3 = (0.0, 0.0, 0.0)
    lens: float = Field(50.0, gt=1, le=300, description="Focal length in mm")
    keyframes: list[CameraKey] = Field(default_factory=list)


class World(Strict):
    color: Color = "#1a1d29"
    strength: float = Field(1.0, ge=0, le=100)
    hdri: AssetRef | None = Field(None, description="An .hdr/.exr asset used as environment light")


class BlenderScene(Strict):
    objects: list[Object3D] = Field(default_factory=list)
    lights: list[Light] = Field(default_factory=lambda: [Light(), Light(type="area", location=(-5, -3, 3), energy=200)])
    camera: Camera = Field(default_factory=Camera)
    world: World = Field(default_factory=World)
    engine: Literal["auto", "cycles", "eevee", "workbench"] = Field(
        "auto", description="auto = Cycles on GPU when present, else Cycles on CPU (EEVEE is very slow without a GPU)"
    )
    device: Literal["auto", "cpu", "gpu"] = "auto"
    samples: int = Field(32, ge=1, le=4096)
    width: int = Field(1280, ge=16, le=7680)
    height: int = Field(720, ge=16, le=7680)
    fps: int = Field(30, ge=1, le=120)
    frames: int = Field(60, ge=1, le=10_000, description="1 renders a still PNG")
    transparent: bool = Field(False, description="Alpha background; stills only (frames=1)")
    seed: int = 0

    @model_validator(mode="after")
    def _alpha_stills_only(self) -> BlenderScene:
        if self.transparent and self.frames > 1:
            raise ValueError("transparent backgrounds are supported for stills only (frames=1)")
        return self

    def refs(self) -> list[str]:
        refs = [o.model for o in self.objects if o.model]
        return refs + ([self.world.hdri] if self.world.hdri else [])


def run(
    scene: BlenderScene, assets: dict[str, str], out_dir: Path, blender: str | None, timeout: float = 3600
) -> dict[str, Any]:
    """Render to ``out_dir/frame_0001.png`` …; returns the worker's summary (device, seconds, frame count)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    job = out_dir / "scene.json"
    job.write_text(
        json.dumps({"scene": scene.model_dump(), "assets": assets, "out_dir": str(out_dir)}), encoding="utf-8"
    )
    cmd = (
        [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(WORKER), "--", str(job)]
        if blender
        else [sys.executable, "-m", "vicp.core.engines.blender_worker", str(job)]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("VICP_RESULT ")]
    if proc.returncode or not lines:
        raise RuntimeError(f"blender failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-1500:]}")
    result: dict[str, Any] = json.loads(lines[-1].removeprefix("VICP_RESULT "))
    return result
