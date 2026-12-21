"""Task specifications: which station, robot and objects, and where they start.

A task is data, not code: ``raiden_sim/tasks/<name>.yaml``. Physical
parameters live with the asset (``object.json``) unless a task overrides them
for a reason it states. Everything a task contributes is hashed into each
recording's provenance.

Schema ``raiden_sim.task/1``::

    name: hang_mugs
    description: ...
    station_tasks: [HangMugs]        # Raiden DB task names this scene serves
    station: yam_default             # stations/<id> in the asset bundle
    robot: yam_pro_finray            # robots/<id>
    objects:                         # instance name -> object
      mug_red: {asset: mug_red, kind: rigid}
      cube: {primitive: {type: box, size: [0.05, 0.05, 0.05], rgba: [...],
             mass: 0.05}, kind: rigid}
      bread: {asset: bread_slice, kind: deformable, material: bread_slice/v10}
      beans: {kind: granular, material: pinto_beans/v2}
      spill: {kind: field, material: coffee_spill/v4, support: mat, cloth: towel}
    layout: {...}                    # see raiden_sim.world.layout
    gripper: {...}                   # optional finger contact tuning
    physics: {...}                   # optional overrides of DEFAULT_PHYSICS

``kind`` is ``rigid`` (free body), ``fixed`` (collides, never moves),
``kinematic`` (collides, pose set on reset only), ``static`` (visual only),
``deformable`` (a flex over the asset: material model ``flex_volume`` or
``flex_pad``), ``granular`` (many small free bodies, material ``granular``) or
``field`` (a liquid on the surface of object ``support``, wiped by the
deformable object ``cloth``; material ``spill_field``). ``material`` pins a versioned
parameter file (:mod:`raiden_sim.world.materials`); rigid objects may use one too.
``robot_contact: fingers`` lets only the grippers touch an object: a mat's
rubber rim gives way under a wrist camera that a rigid rim would jam.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

import yaml

SCHEMA = "raiden_sim.task/1"
KINDS = ("rigid", "fixed", "kinematic", "static", "deformable", "granular", "field")
# The material models each kind may use (None: no material needed).
_KIND_MODELS = {
    "rigid": (None, "rigid", "bristle_pad"),
    "fixed": (None, "rigid"),
    "kinematic": (None, "rigid"),
    "static": (None,),
    "deformable": ("flex_volume", "flex_pad"),
    "granular": ("granular",),
    "field": ("spill_field",),
}

#: Physics settings used unless a task overrides them.
DEFAULT_PHYSICS: Mapping[str, Any] = {
    "timestep": 0.002,
    "control_dt": 0.01,
    "integrator": "implicitfast",
    "cone": "elliptic",
    "impratio": 100.0,
    "multiccd": True,
    "gravity": [0.0, 0.0, -9.81],
    "solver": "newton",
    "jacobian": "auto",
    "iterations": 100,
    "tolerance": 1e-8,
    # Seconds simulated, arms held, after objects are placed and before the
    # station sees the scene: flexes drape and grains come to rest.
    "settle_s": 0.0,
    # Seconds between a command and the follower acting on it (communication
    # and motor latency; whole control ticks).
    "command_delay_s": 0.0,
    # The dust pan's handle on a stiff hinge (world._dustpan_hinge), e.g.
    # {"stiffness": 1.5, "damping": 0.05}; {} keeps the pan rigid.
    "dustpan_hinge": {},
    # The sprinkler cap's screw thread as a constraint (raiden_sim.world.thread):
    # true, or a dict overriding thread.DEFAULTS; {} leaves the collision threads alone.
    "thread_nut": {},
    # A rigid object's contacts with its own friction and priority
    # (world._object_contact), e.g. {"object": "teapot", "friction": 0.3}.
    "object_contact": {},
}
_GRIPPER_KEYS = {
    # Finger pad contacts: sliding friction, solref time constant, solimp (a
    # number for dmin = dmax, or MuJoCo's [dmin, dmax, width, ...] ramp).
    "friction",
    "solref_timeconst",
    "solimp",
    # The gripper servo: stiffness (N/m) and damping (N s/m). drive:
    # force_limited makes it the station's gripper: its target moves at most
    # max_speed (travels/s) and its squeeze is capped at squeeze_n newtons
    # (i2rt's limit_gripper_force).
    "stiffness",
    "damping",
    "drive",
    "squeeze_n",
    "max_speed",
    # The friction sheet on each Fin Ray finger's inner face (world._finray_sheets)
    # and the bare TPU elsewhere on the finger.
    "finray_sheet_friction",
    "finray_tpu_friction",
    # Torsional and rolling friction of the finger pads and sheets (m; MuJoCo's
    # friction[1] and friction[2], condim 4 and 6): a Fin Ray pad wraps what it
    # squeezes, so its contact patch resists twisting and pivoting.
    "torsional_friction",
    "rolling_friction",
    # The Fin Ray fingers drawn closing round what they hold (world.finray,
    # Blender only): on/off, the reading's stiffness (N/m), how far a dent
    # spreads along the face (mm), and whether the fingers keep their width.
    "finray_visual",
    "finray_visual_k",
    "finray_visual_spread_mm",
    "finray_visual_rigid_width",
}


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    kind: str
    asset: str | None = None
    primitive: Mapping[str, Any] | None = None
    friction: tuple[float, float, float] | None = None
    material: str | None = None  # "name/v<k>"
    support: str | None = None  # field: the object whose surface holds it
    cloth: str | None = None  # field: the deformable object that wipes it
    robot_contact: str = "all"  # or "fingers": only the grippers touch it


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    station: str
    robot: str
    objects: tuple[ObjectSpec, ...]
    layout: Mapping[str, Any]
    station_tasks: tuple[str, ...] = ()
    gripper: Mapping[str, Any] = field(default_factory=dict)
    physics: Mapping[str, Any] = field(default_factory=dict)
    sha256: str = ""
    source: str = ""

    def effective_physics(self) -> dict[str, Any]:
        return {**DEFAULT_PHYSICS, **self.physics}

    def object(self, name: str) -> ObjectSpec:
        for obj in self.objects:
            if obj.name == name:
                return obj
        raise KeyError(name)

    def asset_ids(self) -> list[str]:
        """Every bundle object the task uses, granular materials' variants included."""
        ids = [o.asset for o in self.objects if o.asset]
        for material in self.materials().values():
            if material.model == "granular":
                ids += list(material.params["variants"])
        return list(dict.fromkeys(ids))

    def materials(self) -> dict[str, Any]:
        """The pinned material of every object that has one (name -> Material)."""
        from raiden_sim.world.materials import load_material

        return {o.name: load_material(o.material) for o in self.objects if o.material}


def _task_files() -> dict[str, Path]:
    root = resources.files("raiden_sim") / "tasks"
    return {
        Path(str(p)).stem: Path(str(p))
        for p in root.iterdir()
        if str(p).endswith(".yaml")
    }


def list_tasks() -> list[str]:
    return sorted(_task_files())


def load_task(name_or_path: str | Path) -> TaskSpec:
    """Load a packaged task by name, or a task file by path."""
    path = Path(name_or_path)
    if not path.suffix:
        files = _task_files()
        if str(name_or_path) not in files:
            raise KeyError(
                f"Unknown sim task {name_or_path!r}; available: {', '.join(list_tasks())}"
            )
        path = files[str(name_or_path)]
    raw = path.read_bytes()
    data = yaml.safe_load(raw)
    return parse_task(data, sha256=hashlib.sha256(raw).hexdigest(), source=str(path))


def parse_task(
    data: Mapping[str, Any], *, sha256: str = "", source: str = ""
) -> TaskSpec:
    if data.get("schema") != SCHEMA:
        raise ValueError(
            f"Task {source or data.get('name')} must declare schema {SCHEMA}"
        )
    unknown = set(data) - {
        "schema",
        "name",
        "description",
        "station_tasks",
        "station",
        "robot",
        "objects",
        "layout",
        "gripper",
        "physics",
    }
    if unknown:
        raise ValueError(f"Unknown task fields: {sorted(unknown)}")
    objects = []
    for name, entry in (data.get("objects") or {}).items():
        entry = dict(entry)
        kind = entry.pop("kind", "rigid")
        if kind not in KINDS:
            raise ValueError(f"{name}: kind must be one of {KINDS}")
        asset, primitive = entry.pop("asset", None), entry.pop("primitive", None)
        material = entry.pop("material", None)
        if kind in ("granular", "field"):
            if asset is not None or primitive is not None:
                raise ValueError(
                    f"{name}: a {kind} object takes its parts from its material"
                )
        elif (asset is None) == (primitive is None):
            raise ValueError(f"{name}: give exactly one of asset or primitive")
        if kind == "deformable" and asset is None:
            raise ValueError(f"{name}: a deformable object needs an asset")
        if material is None and None not in _KIND_MODELS[kind]:
            raise ValueError(f"{name}: a {kind} object needs a material")
        friction = entry.pop("friction", None)
        support, cloth = entry.pop("support", None), entry.pop("cloth", None)
        robot_contact = entry.pop("robot_contact", "all")
        if robot_contact not in ("all", "fingers"):
            raise ValueError(f"{name}: robot_contact must be 'all' or 'fingers'")
        if kind == "field" and (support is None or cloth is None):
            raise ValueError(
                f"{name}: a field needs a 'support' (its surface) and 'cloth'"
            )
        if kind != "field" and (support is not None or cloth is not None):
            raise ValueError(f"{name}: only fields have 'support' and 'cloth'")
        if entry:
            raise ValueError(f"{name}: unknown fields {sorted(entry)}")
        objects.append(
            ObjectSpec(
                name,
                kind,
                asset,
                primitive,
                tuple(float(f) for f in friction) if friction else None,
                material,
                support,
                cloth,
                robot_contact,
            )
        )
    gripper = dict(data.get("gripper") or {})
    if set(gripper) - _GRIPPER_KEYS:
        raise ValueError(
            f"Unknown gripper fields: {sorted(set(gripper) - _GRIPPER_KEYS)}"
        )
    physics = dict(data.get("physics") or {})
    if set(physics) - set(DEFAULT_PHYSICS):
        raise ValueError(
            f"Unknown physics fields: {sorted(set(physics) - set(DEFAULT_PHYSICS))}"
        )
    names = {o.name for o in objects}
    for obj in objects:
        for other in (obj.support, obj.cloth):
            if other is not None and other not in names:
                raise ValueError(f"{obj.name}: no object {other!r} in the task")
        if obj.material is not None:
            from raiden_sim.world.materials import load_material

            model = load_material(obj.material).model
            if model not in _KIND_MODELS[obj.kind]:
                raise ValueError(
                    f"{obj.name}: a {obj.kind} object cannot use a {model} material"
                )
    layout = dict(data.get("layout") or {})
    placed = (
        set(layout.get("placements", {}))
        | set(layout.get("poses", {}))
        | set(layout.get("objects", {}))
    )
    missing = {o.name for o in objects} - placed
    if missing:
        raise ValueError(f"Layout does not place: {sorted(missing)}")
    return TaskSpec(
        name=data["name"],
        description=data.get("description", ""),
        station=data["station"],
        robot=data["robot"],
        objects=tuple(objects),
        layout=layout,
        station_tasks=tuple(data.get("station_tasks") or ()),
        gripper=gripper,
        physics=physics,
        sha256=sha256
        or hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
        source=source,
    )
