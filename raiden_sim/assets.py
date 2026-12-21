"""Versioned simulation assets: robots, stations, objects and the tasks' IC banks.

The bundle is the Hugging Face dataset ``TRI-ML/raiden-sim-assets``. This
package pins one tagged revision and the SHA-256 of that revision's manifest;
every file is checked against the manifest before it is read. Only the
components a task uses are downloaded, and single files (an IC bank) when
first asked for.

Set ``RAIDEN_SIM_ASSETS`` (or ``--sim-assets``) to a local bundle directory to
work without the Hub, for example while building a new bundle version. Local
bundles are still verified against their own manifest, and recordings note
that the assets came from a local directory.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ID = "TRI-ML/raiden-sim-assets"
REPO_TYPE = "dataset"
#: Tag of the pinned bundle and the SHA-256 of its manifest.json.
REVISION = "v0.8.2"
MANIFEST_SHA256 = "d1d55b770a348d216632a49993b92cd0fa12610ea19b68488cd16257a109495b"
KINDS = ("robots", "stations", "objects")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Component:
    """One robot, station or object directory of the bundle."""

    kind: str
    id: str
    root: Path
    meta: dict[str, Any]

    @property
    def mjcf(self) -> Path:
        return self.root / self.meta["mjcf"]


@dataclass
class AssetBundle:
    root: Path
    manifest: dict[str, Any]
    manifest_sha256: str
    source: str
    _verified: set[str] = field(default_factory=set)

    @property
    def version(self) -> str:
        return self.manifest["version"]

    def component(self, kind: str, id: str) -> Component:
        """Return a verified component; raise if any of its files changed."""
        if kind not in KINDS:
            raise ValueError(f"Unknown asset kind {kind!r}")
        prefix = f"{kind}/{id}/"
        files = {
            k: v for k, v in self.manifest["files"].items() if k.startswith(prefix)
        }
        if not files:
            raise KeyError(f"Asset bundle {self.version} has no {kind[:-1]} {id!r}")
        if prefix not in self._verified:
            for relative, entry in files.items():
                path = self.root / relative
                if not path.is_file():
                    raise FileNotFoundError(f"Asset file missing: {path}")
                if _sha256(path) != entry["sha256"]:
                    raise ValueError(
                        f"Asset file differs from the manifest: {relative}"
                    )
            self._verified.add(prefix)
        root = self.root / kind / id
        meta = json.loads((root / f"{kind[:-1]}.json").read_text())
        return Component(kind, id, root, meta)

    def file(self, relative: str) -> Path:
        """A verified bundle file outside the components (IC banks, calibrations).

        Hub bundles download only the components a task uses; other files are
        fetched here, one at a time, from the same revision.
        """
        entry = self.manifest["files"].get(relative)
        if entry is None:
            raise KeyError(f"Asset bundle {self.version} has no file {relative!r}")
        path = self.root / relative
        if not path.is_file() and self.source.startswith("hf:"):
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    REPO_ID, relative, repo_type=REPO_TYPE, revision=REVISION
                )
            )
        if not path.is_file():
            raise FileNotFoundError(f"Asset file missing: {path}")
        if relative not in self._verified:
            if _sha256(path) != entry["sha256"]:
                raise ValueError(f"Asset file differs from the manifest: {relative}")
            self._verified.add(relative)
        return path

    def component_sha256(self, kind: str, id: str) -> str:
        """One hash over a component's manifest entries (names and contents)."""
        prefix = f"{kind}/{id}/"
        digest = hashlib.sha256()
        for relative in sorted(self.manifest["files"]):
            if relative.startswith(prefix):
                digest.update(relative.encode() + b"\0")
                digest.update(self.manifest["files"][relative]["sha256"].encode())
        return digest.hexdigest()

    def provenance(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "version": self.version,
            "manifest_sha256": self.manifest_sha256,
        }


def open_bundle(
    location: str | os.PathLike | None = None,
    components: list[tuple[str, str]] | None = None,
) -> AssetBundle:
    """Open the pinned bundle from the Hub, or a local bundle directory.

    Args:
        location: Local bundle directory; defaults to ``RAIDEN_SIM_ASSETS``.
            When neither is set, the pinned revision is downloaded (cached).
        components: ``(kind, id)`` pairs to download from the Hub; ``None``
            downloads the whole bundle. Ignored for local bundles.
    """
    location = location or os.environ.get("RAIDEN_SIM_ASSETS")
    if location:
        root = Path(location).expanduser().resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No asset manifest in {root}")
        digest = _sha256(manifest_path)
        source = f"local:{root}"
    else:
        from huggingface_hub import snapshot_download

        patterns = ["manifest.json", "README.md"]
        if components is None:
            patterns = None
        else:
            patterns += [f"{kind}/{id}/**" for kind, id in components]
        try:
            root = Path(
                snapshot_download(
                    REPO_ID,
                    repo_type=REPO_TYPE,
                    revision=REVISION,
                    allow_patterns=patterns,
                )
            )
        except Exception as error:  # network or missing tag
            raise RuntimeError(
                f"Could not download {REPO_ID}@{REVISION} ({error}). Check the network, "
                "or set RAIDEN_SIM_ASSETS to a local bundle."
            ) from error
        manifest_path = root / "manifest.json"
        digest = _sha256(manifest_path)
        if digest != MANIFEST_SHA256:
            raise ValueError(
                f"{REPO_ID}@{REVISION} manifest has SHA-256 {digest}; this raiden-sim "
                f"expects {MANIFEST_SHA256}. The tag was moved; refusing to use it."
            )
        source = f"hf:{REPO_ID}@{REVISION}"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "raiden_sim.assets/1":
        raise ValueError(f"Unsupported asset manifest schema in {root}")
    return AssetBundle(root, manifest, digest, source)
