"""Publish an asset bundle version to the Hugging Face Hub.

    hf auth login                          # an account that can write the dataset
    python tools/upload_assets.py path/to/raiden-sim-assets

Checks every file against manifest.json, creates the dataset if needed (private
until it is published), uploads the bundle as one commit, tags it
``v<version>`` from the manifest, and prints the manifest SHA-256 to pin in
``raiden_sim/assets.py``. An existing tag is never moved.
"""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "TRI-ML/raiden-sim-assets"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--repo", default=REPO_ID)
    parser.add_argument(
        "--prune",
        action="store_true",
        help="delete the repository's files that the bundle does not have, so the tag holds exactly the bundle",
    )
    args = parser.parse_args()
    root = args.bundle.expanduser().resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    tag = f"v{manifest['version']}"
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    for relative, entry in manifest["files"].items():
        if (
            hashlib.sha256((root / relative).read_bytes()).hexdigest()
            != entry["sha256"]
        ):
            raise SystemExit(
                f"{relative} differs from the manifest; rebuild the bundle"
            )
    api = HfApi()
    print(f"Uploading {root} as {args.repo}@{tag} (as {api.whoami()['name']})")
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    if tag in {t.name for t in api.list_repo_refs(args.repo, repo_type="dataset").tags}:
        raise SystemExit(
            f"{tag} already exists; bump the bundle version instead of moving it"
        )
    commit = api.upload_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=str(root),
        commit_message=f"raiden-sim assets {tag}",
        ignore_patterns=[".git/*", ".DS_Store"],
        delete_patterns="*" if args.prune else None,  # the Hub keeps .gitattributes
    )
    api.create_tag(args.repo, repo_type="dataset", tag=tag, revision=commit.oid)
    print(
        f"Tagged {tag} at {commit.oid}\nPin in raiden_sim/assets.py:\n"
        f'  REVISION = "{tag}"\n  MANIFEST_SHA256 = "{digest}"'
    )


if __name__ == "__main__":
    main()
