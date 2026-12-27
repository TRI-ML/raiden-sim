"""Reproduce the report figures from the included episode CSV, offline."""

import argparse
import csv
import json
from pathlib import Path

from combined_figure import CONDITIONS, THEME, draw, summarize

ROOT = Path(__file__).resolve().parent


def load_data(episodes_path, config):
    records = []
    with episodes_path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            row = dict(raw)
            for field in [
                "seed",
                "ic_id",
                "assigned_radius_mm",
                "full_rubric",
                "native_success",
            ]:
                row[field] = int(row[field])
            row["progress"] = float(row["progress"])
            assert 0 <= row["progress"] <= 1
            assert row["full_rubric"] == int(row["progress"] == 1.0)
            records.append(row)
    assert len(records) == config["complete"] == config["planned"]
    assert len(
        {(r["method"], r["task"], r["condition"], r["seed"]) for r in records}
    ) == len(records)
    protocol = config["protocol"]
    for row in records:
        assert row["method"] in protocol["methods"] and row["task"] in protocol["tasks"]
        assert row["condition"] in CONDITIONS
        assert row["assigned_radius_mm"] in protocol["radii_mm"]
    cells = []
    for radius in [0, *protocol["radii_mm"]]:
        for task in protocol["tasks"]:
            for method in protocol["methods"]:
                for condition in CONDITIONS:
                    rows = [
                        r
                        for r in records
                        if (r["task"], r["method"], r["condition"])
                        == (task, method, condition)
                        and (not radius or r["assigned_radius_mm"] == radius)
                    ]
                    values = [r["progress"] for r in rows]
                    n = len(rows)
                    cells.append(
                        dict(
                            task=task,
                            method=method,
                            condition=condition,
                            radius_filter=radius,
                            n=n,
                            planned=n,
                            full_successes=sum(r["full_rubric"] for r in rows),
                            mean_progress=sum(values) / n if n else None,
                            values=values,
                        )
                    )
    return dict(
        records=records,
        cells=cells,
        protocol=protocol,
        updated=config["report_updated"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=ROOT / "episodes.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument(
        "--radius-mm",
        type=int,
        choices=[0, 100, 200, 300],
        default=0,
        help="0 combines all assigned radii (default).",
    )
    parser.add_argument(
        "--all-radii",
        action="store_true",
        help="Also render the separate 100/200/300 mm subsets.",
    )
    args = parser.parse_args()
    config = json.loads((ROOT / "plot_config.json").read_text())
    data = load_data(args.episodes, config)
    args.output.mkdir(parents=True, exist_ok=True)
    radii = [0, *data["protocol"]["radii_mm"]] if args.all_radii else [args.radius_mm]
    manifest = {}
    for radius in radii:
        stats = summarize(data, radius)
        stats["theme"] = THEME
        stamp = config["figure_timestamps"][str(radius)]
        stats["source_updated"] = stamp
        tag = "all" if radius == 0 else f"{radius // 10}cm"
        stem = f"camera_extrinsics_{tag}"
        draw(stats, args.output, stem, stamp)
        for kind in ["success", "progress", "difference"]:
            draw(
                stats,
                args.output,
                f"supplementary_{kind}_{tag}",
                stamp,
                supplementary=kind,
            )
        (args.output / f"{stem}.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False) + "\n"
        )
        manifest[str(radius)] = dict(
            png=stem + ".png",
            svg=stem + ".svg",
            pdf=stem + ".pdf",
            statistics=stem + ".json",
            completed=stats["completed"],
        )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                complete=len(data["records"]),
                output=str(args.output.resolve()),
                figures=manifest,
            )
        )
    )


if __name__ == "__main__":
    main()
