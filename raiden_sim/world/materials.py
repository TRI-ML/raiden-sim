"""Physical parameters of task objects: versioned, immutable YAML files.

Geometry comes from the asset bundle; how an object deforms, slides and
absorbs comes from a material, ``raiden_sim/materials/<name>/v<k>.yaml``.
A task pins one version per object (``material: bread_slice/v10``). Refitting a
material to real demonstrations adds a new version; released versions never
change their physics, so a recording replays with exactly the parameters it was
made with. ``materials/LOCK.json`` holds the SHA-256 of every released version's
physics (:func:`physics_sha256`: its model, asset and parameters, not its notes)
and the tests refuse a locked version whose physics changed
(``tools/lock_materials.py`` adds new ones).

Schema ``raiden_sim.material/1``::

    schema: raiden_sim.material/1
    name: bread_slice
    version: 1
    model: flex_volume            # what the world builder makes (MODELS below)
    status: prior                 # prior (literature or hand values) | fitted
    asset: bread_slice            # optional: the bundle object it is for
    params: {...}                 # the model's parameters, SI units
    basis: {param: why, ...}      # where each prior value comes from
    fit: null                     # or {method, data, residual}

Every parameter a model accepts is listed in ``MODELS`` with its default;
unknown parameters are errors, so a typo cannot silently fall back.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

import yaml

SCHEMA = "raiden_sim.material/1"
STATUSES = ("prior", "fitted")
#: The fields that make a material's physics; its notes (summary, basis, fit)
#: and status are not part of its hash.
PHYSICS_FIELDS = ("schema", "name", "version", "model", "asset", "params")
_REF = re.compile(r"^([a-z0-9_]+)/v([0-9]+)$")

_CONTACT = {
    "friction": [1.0, 0.005, 0.0001],
    "solref": [0.004, 1.0],
    "solimp": [0.95, 0.99, 0.001],
    "condim": 4,
    # Contacts with an object of lower priority use this object's friction
    # (MuJoCo otherwise takes the larger of the two).
    "priority": 2,
}

#: Parameters (and defaults) of each model the world builder knows.
MODELS: Mapping[str, Mapping[str, Any]] = {
    # The bundle object's own bodies with contact and mass overrides.
    "rigid": {"mass": None, "cup_wall": None, **_CONTACT},
    # A volumetric flex over the object's closed flex surface (object.json
    # "flex"), interpolated by a trilinear grid of cellcount cells.
    "flex_volume": {
        "mass": None,  # None: the bundle object's measured mass
        "young": 2.0e4,  # Pa
        "poisson": 0.2,
        "damping": 0.02,  # s (Rayleigh)
        "yield": 0.0,  # stretch yield strain; 0 keeps it elastic
        "dof": "trilinear",  # or "quadratic": a cell bends as a curve (3 nodes per axis)
        # true: the drawn mesh follows the lattice nodes through a Catmull-Rom spline (smooth bends; render only)
        "skin_smooth": False,
        "cellcount": [1, 1, 1],
        "radius": 0.001,  # m, contact skin
        # m: the collision surface sits this far inside the drawn shape (along its vertex normals, at most 40% of
        # the local thickness), so a contact skin of about this radius touches where the drawn surface does
        "inset": 0.0,
        # midpoint subdivisions of the collision surface (each x4 triangles): flex contacts are spheres of the
        # contact skin's radius at its vertices, so a sparse surface touches a finger pad at one or two points
        "subdivide": 0,
        # node masses weighted by 1 + bias * u along the object's +x (u = -1 .. 1 over the lattice), the total kept:
        # a tea bag's leaves sit in its thick +x end, so it hangs that end down from a pinch
        "mass_axis_bias": 0.0,
        **_CONTACT,
    },
    # A soft volumetric pad of size x, y, z (a folded towel's stack, a
    # sponge): a grid of count collision points interpolated by cellcount
    # trilinear cells, so fingers sink in, squeeze it and it drapes cell by cell.
    "flex_pad": {
        "mass": None,
        "size": [0.19, 0.22, 0.022],
        "count": [12, 13, 3],
        "cellcount": [4, 4, 1],
        "young": 3.0e3,
        "poisson": 0.1,
        "damping": 0.02,
        "yield": 0.0,
        "radius": 0.001,
        # lattice interpolation: "trilinear" (cells bend only at their seams) or "quadratic" (27 nodes a cell, so a
        # cell curves within itself and the pad drapes smoothly; about 5x the nodes of the same cellcount)
        "dof": "trilinear",
        **_CONTACT,
    },
    # A compliant trilinear pad (bristles) pinned to the bundle object's head
    # at the box object.json "bristles" gives; its free face bends and
    # compresses. The object keeps its other collision parts.
    "bristle_pad": {
        "mass": 0.01,
        "young": 3.0e4,
        "poisson": 0.0,
        "damping": 0.02,
        "cellcount": [2, 1, 1],
        "radius": 0.001,
        "head_mass": None,
        # m between the head and the pad's pinned top face: the pad never
        # touches its own head (contact with it would throw the brush).
        "top_gap": 0.004,
        **_CONTACT,
    },
    # Many free rigid copies of the bundle objects ``variants`` scattered in
    # the task's area, each colliding as the ellipsoid MuJoCo fits to it.
    "granular": {
        "variants": [],
        "count": [20, 40],
        "mass": None,  # kg each; None: each variant's measured mass
        "spacing": 0.004,  # m, minimum gap between grains when scattered
        "friction": [0.8, 0.005, 0.0005],
        "solref": [0.004, 1.0],
        "solimp": [0.95, 0.99, 0.001],
        "condim": 6,
        "priority": 2,
        # m: None scatters the grains in the layout's area radius (the IC's); [[weight, lo, hi], ...] draws the disc
        # radius each episode from this mixture of uniforms instead (a tight heap or a wide scatter)
        "radius_mix": None,
        "centre_jitter": 0.0,  # m, sd of a normal shift of the area centre along x and y each episode
    },
    # A liquid spill as a depth field on the support surface, absorbed and
    # smeared by the cloth's contacts (see raiden_sim.world.spill).
    "spill_field": {
        "cell": 0.004,  # m, field resolution
        "extent": [0.79, 0.59],  # m, the support surface the field covers
        "volume_ml": [15.0, 35.0],
        "max_depth_mm": 2.0,
        "absorb_per_s": 6.0,  # 1/s, fraction of the touched depth taken per second
        "capacity_ml": 60.0,  # what the cloth's contact layer holds
        "smear": 0.15,  # share of touched liquid dragged along per cell moved
        "contact_gap": 0.004,  # m, cloth vertices this close to the surface touch it
        "clean_ml": 0.5,  # success: less than this left on the surface
        "rgba": [0.16, 0.08, 0.03, 0.92],
        "grounds_share": 0.0,  # part of the volume that is grounds
        "grounds_absorb_per_s": 2.0,
        # m/s: > 0, the cloth takes the film up only as it is wiped across it (absorb_per_s at this speed and above,
        # rest_absorb_per_s lying still); 0 keeps every touching vertex absorbing at absorb_per_s
        "wipe_speed": 0.0,
        "rest_absorb_per_s": 0.0,  # 1/s, with wipe_speed > 0: a still towel's slow wicking
        # mm: cells with a thinner film are drawn dry (spill.texture_of / overlay). 0 = any film shows at >= 35 %
        # coffee, so a wiped spill never looks clean (absorption is exponential and smear spreads film)
        "visible_mm": 0.0,
        # CleanUpSpill success also needs the towel released (no robot contact on it)
        "release_required": False,
        # [median, sigma_log, lo, hi] (m): the puddle's equivalent radius sqrt(area / pi) drawn each episode from a
        # lognormal clipped to [lo, hi]; None keeps the layout's area radius (the IC's) as the outline's base radius
        "radius_lognormal": None,
        # [[k, cap], ...]: outline harmonics k with amplitude uniform in [0, cap] (random phase); None: k = 2, 3, 5 with
        # caps 0.35 / k
        "harmonics": None,
        "centre_jitter": 0.0,  # m, sd of a normal shift of the puddle's centre along x and y each episode
        # [lo, hi] (mm): the volume is the puddle's area times a film this thick (volume_ml is then unused); None: volume_ml
        "film_mm": None,
    },
}


@dataclass(frozen=True)
class Material:
    name: str
    version: int
    model: str
    status: str
    params: Mapping[str, Any]
    asset: str | None = None
    basis: Mapping[str, str] = field(default_factory=dict)
    fit: Mapping[str, Any] | None = None
    sha256: str = ""
    source: str = ""

    @property
    def ref(self) -> str:
        return f"{self.name}/v{self.version}"

    def provenance(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "model": self.model,
            "status": self.status,
            "sha256": self.sha256,
        }


def physics_sha256(data: Mapping[str, Any]) -> str:
    """SHA-256 of a material's physics: its ``PHYSICS_FIELDS`` as canonical JSON."""
    content = {k: data[k] for k in PHYSICS_FIELDS if k in data}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _root() -> Path:
    return Path(str(resources.files("raiden_sim") / "materials"))


def material_files() -> dict[str, Path]:
    """Every material file in the package, by reference ``name/v<k>``."""
    files = {}
    for path in sorted(_root().glob("*/v*.yaml")):
        files[f"{path.parent.name}/{path.stem}"] = path
    return files


def lock() -> dict[str, str]:
    path = _root() / "LOCK.json"
    return json.loads(path.read_text())["materials"] if path.is_file() else {}


def parse_material(
    data: Mapping[str, Any], *, sha256: str = "", source: str = ""
) -> Material:
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Material {source or data.get('name')} must declare {SCHEMA}")
    unknown = set(data) - {
        "schema",
        "name",
        "version",
        "model",
        "status",
        "asset",
        "summary",
        "params",
        "basis",
        "fit",
    }
    if unknown:
        raise ValueError(f"{source}: unknown material fields {sorted(unknown)}")
    model = data.get("model")
    if model not in MODELS:
        raise ValueError(f"{source}: model must be one of {sorted(MODELS)}")
    if data.get("status") not in STATUSES:
        raise ValueError(f"{source}: status must be one of {STATUSES}")
    given = dict(data.get("params") or {})
    extra = set(given) - set(MODELS[model])
    if extra:
        raise ValueError(f"{source}: {model} has no parameters {sorted(extra)}")
    basis = dict(data.get("basis") or {})
    if set(basis) - set(given):
        raise ValueError(
            f"{source}: basis explains parameters it does not set: "
            f"{sorted(set(basis) - set(given))}"
        )
    if data.get("status") == "fitted" and not data.get("fit"):
        raise ValueError(f"{source}: a fitted material must say how (fit: ...)")
    return Material(
        name=data["name"],
        version=int(data["version"]),
        model=model,
        status=data["status"],
        params={**MODELS[model], **given},
        asset=data.get("asset"),
        basis=basis,
        fit=data.get("fit"),
        sha256=sha256 or physics_sha256(data),
        source=source,
    )


def load_material(ref: str) -> Material:
    """Load a packaged material by reference, e.g. ``bread_slice/v10``."""
    match = _REF.match(ref)
    if not match:
        raise ValueError(f"Material references look like name/v1, not {ref!r}")
    files = material_files()
    if ref not in files:
        raise KeyError(f"Unknown material {ref!r}; available: {', '.join(files)}")
    path = files[ref]
    material = parse_material(yaml.safe_load(path.read_text()), source=str(path))
    if (material.name, material.version) != (match[1], int(match[2])):
        raise ValueError(f"{path} declares {material.ref}, not {ref}")
    return material
