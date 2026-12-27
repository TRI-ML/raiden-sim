"""Three overall panels, with four-task rows exported as supplementary figures."""

from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
import shutil

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / "matplotlib_cache")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
THEME = json.loads((ROOT / "raiden_theme.json").read_text())
# Capture the loaded version, even if a watcher replaces this file mid-build.
SOURCE_VERSION = hashlib.sha256(
    Path(__file__).read_bytes() + (ROOT / "raiden_theme.json").read_bytes()
).hexdigest()
for font in (ROOT / "raiden_fonts").glob("*.ttf"):
    if "variable" not in font.name and not any(
        f.fname == str(font) for f in font_manager.fontManager.ttflist
    ):
        font_manager.fontManager.addfont(str(font))
DISPLAY = [THEME["fonts"]["display"], "DejaVu Sans"]
MONO = [THEME["fonts"]["mono"], "DejaVu Sans"]
UI = [THEME["fonts"]["ui"], "DejaVu Sans"]

LABELS = {
    "pi05": "π0.5",
    "foundry": "Foundry",
    "flexpi": "Flex-π RGB+D",
    "cosmos3": "Cosmos3 RGB",
    "aspire62_high": "Aspire 6.2 high effort",
    "flexpi_rgb": "Flex-π RGB · 095340",
    "aspire62_low": "Aspire 6.2 low effort",
}
SHORT = {
    "pi05": "π0.5",
    "foundry": "Foundry",
    "flexpi": "Flex-π\nRGBD",
    "cosmos3": "Cosmos3",
    "aspire62_high": "ASPIRE\nhigh",
    "flexpi_rgb": "Flex-π\nRGB",
    "aspire62_low": "ASPIRE\nlow",
}
TITLES = {
    "PlaceTeaBagInTeapot": "TeaBag",
    "SortUtensils": "Sort Utensils",
    "HangMugs": "Hang Mugs",
    "CleanUpSpill": "Cleanup Spill",
}
CONDITIONS = ["iid", "ood_camera"]
COLORS = [THEME["colors"]["nominal"], THEME["colors"]["perturbed"]]
FILLS = [THEME["colors"]["nominal_fill"], THEME["colors"]["perturbed_fill"]]
MEAN_COLORS = [THEME["colors"]["nominal_mean"], THEME["colors"]["perturbed_mean"]]
INK = THEME["colors"]["ink"]
YS = np.linspace(0.0001, 0.9999, 241)
BANDWIDTH = 0.1


def retained(nominal, perturbed, variance_nominal, variance_perturbed, covariance):
    """Ratio of paired means, with a covariance-aware delta-method standard error."""
    if nominal is None or perturbed is None or nominal <= 0:
        return None, None
    ratio = perturbed / nominal
    if any(v is None for v in [variance_nominal, variance_perturbed, covariance]):
        return 100 * ratio, None
    variance = variance_perturbed + ratio**2 * variance_nominal - 2 * ratio * covariance
    return 100 * ratio, 100 * math.sqrt(max(0.0, variance)) / nominal


def summarize(data, radius):
    tasks, methods = data["protocol"]["tasks"], data["protocol"]["methods"]
    aspire = ["aspire62_low", "aspire62_high"]
    methods = [m for m in methods if m not in aspire] + [
        m for m in aspire if m in methods
    ]
    cells = {
        (c["task"], c["method"], c["condition"]): c
        for c in data["cells"]
        if c["radius_filter"] == radius
    }
    rows = []
    for task in tasks:
        for method in methods:
            for condition in CONDITIONS:
                c = cells[task, method, condition]
                n, success = c["n"], c["full_successes"]
                assert 0 <= success <= n <= c["planned"]
                assert len(c["values"]) == n
                progress = c["mean_progress"]
                assert (
                    progress is None
                    if n == 0
                    else math.isclose(progress, sum(c["values"]) / n, abs_tol=1e-12)
                )
                rows.append(
                    dict(
                        task=task,
                        method=method,
                        condition=condition,
                        n=n,
                        planned=c["planned"],
                        successes=success,
                        success_rate=success / n if n else None,
                        progress=progress,
                        progress_values=list(c["values"]),
                    )
                )
    macro = []
    for method in methods:
        for condition in CONDITIONS:
            group = [
                r for r in rows if r["method"] == method and r["condition"] == condition
            ]
            available = sum(r["n"] > 0 for r in group)
            item = dict(
                task="all_tasks_mean",
                method=method,
                condition=condition,
                n=sum(r["n"] for r in group),
                planned=sum(r["planned"] for r in group),
                tasks_with_data=available,
                task_count=len(tasks),
                counts_by_task={r["task"]: r["n"] for r in group},
            )
            for key in ["success_rate", "progress"]:
                # Never silently turn a four-task mean into a mean of fewer tasks.
                item[key] = (
                    sum(r[key] for r in group) / len(tasks)
                    if available == len(tasks)
                    else None
                )
            macro.append(item)
    differences = []
    for method in methods:
        task_differences = []
        moments = {metric: [] for metric in ["success", "progress"]}
        for task in tasks:
            sides = [
                {
                    r["seed"]: r
                    for r in data["records"]
                    if r["method"] == method
                    and r["task"] == task
                    and r["condition"] == condition
                    and (not radius or r["assigned_radius_mm"] == radius)
                }
                for condition in CONDITIONS
            ]
            seeds = sorted(sides[0].keys() & sides[1].keys())
            item = dict(task=task, method=method, n=len(seeds), seeds=seeds)
            for metric, field in [("success", "full_rubric"), ("progress", "progress")]:
                x = np.array([float(sides[0][s][field]) for s in seeds])
                y = np.array([float(sides[1][s][field]) for s in seeds])
                values = 100 * (y - x)
                item[metric + "_delta_pp"] = (
                    float(values.mean()) if len(values) else None
                )
                item[metric + "_se_pp"] = (
                    float(values.std(ddof=1) / np.sqrt(len(values)))
                    if len(values) > 1
                    else None
                )
                mx, my = (
                    (float(x.mean()), float(y.mean())) if len(seeds) else (None, None)
                )
                vx, vy, cov = (
                    (
                        float(x.var(ddof=1) / len(x)),
                        float(y.var(ddof=1) / len(y)),
                        float(np.cov(x, y, ddof=1)[0, 1] / len(x)),
                    )
                    if len(seeds) > 1
                    else (None, None, None)
                )
                moments[metric].append((mx, my, vx, vy, cov))
                item[metric + "_paired_nominal"] = mx
                item[metric + "_paired_perturbed"] = my
                item[metric + "_retained_pct"], item[metric + "_retained_se_pct"] = (
                    retained(mx, my, vx, vy, cov)
                )
                if metric == "success":
                    item["nominal_full_completions"] = int(x.sum())
                    item["perturbed_full_completions"] = int(y.sum())
                    if not x.sum() or not y.sum():
                        item["success_retained_se_pct"] = None
            task_differences.append(item)
        differences.extend(task_differences)
        overall = dict(
            task="all_tasks_mean",
            method=method,
            n=sum(r["n"] for r in task_differences),
            counts_by_task={r["task"]: r["n"] for r in task_differences},
            nominal_full_completions=sum(
                r["nominal_full_completions"] for r in task_differences
            ),
            perturbed_full_completions=sum(
                r["perturbed_full_completions"] for r in task_differences
            ),
        )
        for metric in ["success", "progress"]:
            values = [r[metric + "_delta_pp"] for r in task_differences]
            errors = [r[metric + "_se_pp"] for r in task_differences]
            overall[metric + "_delta_pp"] = (
                float(np.mean(values)) if all(v is not None for v in values) else None
            )
            overall[metric + "_se_pp"] = (
                float(np.sqrt(np.sum(np.square(errors))) / len(tasks))
                if all(v is not None for v in errors)
                else None
            )
            columns = list(zip(*moments[metric]))
            mx, my = [
                float(np.mean(c)) if all(v is not None for v in c) else None
                for c in columns[:2]
            ]
            vx, vy, cov = [
                float(sum(c) / len(tasks) ** 2)
                if all(v is not None for v in c)
                else None
                for c in columns[2:]
            ]
            overall[metric + "_paired_nominal"] = mx
            overall[metric + "_paired_perturbed"] = my
            overall[metric + "_retained_pct"], overall[metric + "_retained_se_pct"] = (
                retained(mx, my, vx, vy, cov)
            )
            if metric == "success" and (
                not overall["nominal_full_completions"]
                or not overall["perturbed_full_completions"]
            ):
                overall["success_retained_se_pct"] = None
        differences.append(overall)
    return dict(
        radius_mm=radius,
        tasks=tasks,
        methods=methods,
        method_labels={m: LABELS.get(m, m) for m in methods},
        completed=sum(r["n"] for r in rows),
        planned=sum(r["planned"] for r in rows),
        aggregation="equal-weight arithmetic mean of task-level observed rates/progress; all tasks required",
        success_endpoint="100% rubric completion",
        pending="excluded, not failures",
        chart_type="two_split_violins_and_stacked_paired_retention_bars",
        difference_definition="Perturbed minus nominal, percentage points; signed absolute-scale change, not a relative percentage. Equal task weights, shared completed ICs within each task, error bars ±1 paired SE.",
        retention_definition="100 × task-balanced perturbed mean / task-balanced nominal mean, on the same completed ICs. 100% means unchanged, lower means more sensitive. Ratios are not averaged across tasks or episodes.",
        retention_uncertainty="±1 covariance-aware paired delta-method SE, with independent task strata. Zero nominal means are undefined; success SE is omitted when either arm has zero full completions. Sparse success denominators make ratio estimates and SE approximations unreliable; fewer than 10 nominal completions are flagged in the table, not excluded.",
        distributions=dict(
            success="Posterior of the equal-weight mean of independent task Beta(1+successes, 1+failures) rates; numerical convolution",
            progress="Gaussian KDE with bandwidth 0.1; displayed on [0,1], without boundary correction, as on Raiden",
            overall_progress="Equal-weight mixture of four task KDEs; episode score distribution, not uncertainty of the mean",
            width="Each half independently normalized to its maximum density",
            marks="Observed mean rates/progress; overall ticks weight tasks equally",
            pairing="Marginal distributions; paired differences and intervals remain in the report table",
        ),
        task_rows=rows,
        macro_rows=macro,
        differences=differences,
    )


def progress_density(values, ys=YS):
    """Match Raiden's fixed-bandwidth KDE, including its clipped display range."""
    return np.exp(
        -0.5 * ((ys[:, None] - np.asarray(values)[None, :]) / BANDWIDTH) ** 2
    ).mean(axis=1)


def mean_rate_posterior(rows, resolution=2048):
    """PMF on a fine grid for the equally weighted mean of task Beta posteriors."""
    assert rows and all(r["n"] > 0 for r in rows)
    grid = (np.arange(resolution) + 0.5) / resolution
    masses = np.array([1.0])
    for row in rows:
        density = beta.pdf(grid, 1 + row["successes"], 1 + row["n"] - row["successes"])
        masses = fftconvolve(masses, density / density.sum())
    masses = np.maximum(masses, 0)
    masses /= masses.sum()
    values = (np.arange(len(masses)) + len(rows) * 0.5) / (len(rows) * resolution)
    return values, masses


def _style(ax):
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(THEME["colors"]["dim"])
    ax.spines[["left", "bottom"]].set_linewidth(1.1)
    ax.tick_params(
        colors=THEME["colors"]["dim"], labelsize=19, length=4, width=1, pad=4
    )
    ax.tick_params(axis="x", length=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=""))
    ax.yaxis.grid(True, color=THEME["colors"]["grid"], linewidth=1)


def _policy_labels(ax, methods, fontsize=16.5):
    """Policy labels only; sample sizes remain in the report tables."""
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([SHORT[m] for m in methods], fontsize=fontsize, linespacing=0.95)
    for label, method in zip(ax.get_xticklabels(), methods):
        label.set_fontfamily(UI)
        label.set_color(THEME["policies"][method])


def _violin_panel(ax, stats, key, task=None, label_size=16.5):
    _style(ax)
    methods = stats["methods"]
    x = np.arange(len(methods))
    rows = (
        [r for r in stats["task_rows"] if r["task"] == task]
        if task
        else stats["macro_rows"]
    )
    lookup = {(r["method"], r["condition"]): r for r in rows}
    panel = task or "all-" + key
    for i in x:
        ax.plot([i, i], [0, 1], color=THEME["colors"]["midline"], linewidth=1, zorder=1)
    for side, condition in enumerate(CONDITIONS):
        for i, method in enumerate(methods):
            row = lookup[method, condition]
            value = row[key]
            sign = -1 if side == 0 else 1
            if value is None:
                ax.text(
                    i + sign * 0.2,
                    0.04,
                    "—",
                    ha="center",
                    color=COLORS[side],
                    fontsize=10,
                )
                continue
            group = [
                r
                for r in stats["task_rows"]
                if r["method"] == method
                and r["condition"] == condition
                and (not task or r["task"] == task)
            ]
            if key == "success_rate":
                values, masses = mean_rate_posterior(group)
                density = np.interp(YS, values, masses, left=0, right=0)
            elif task:
                density = progress_density(row["progress_values"])
            else:
                # Average raw task densities before width normalization: equal task weights.
                density = np.mean(
                    [progress_density(r["progress_values"]) for r in group], axis=0
                )
            width = 0.42 * density / density.max()
            # Restore the sim/real palette: nominal blue, perturbed red.
            # Break negligible tails so they do not overpaint the gray center line.
            violin = ax.fill_betweenx(
                YS,
                i,
                i + sign * width,
                where=width > 0.0001,
                facecolor=FILLS[side],
                edgecolor=COLORS[side],
                linewidth=0.9,
                zorder=3,
            )
            violin.set_gid(f"violin-{panel}-{method}-{condition}")
            (tick,) = ax.plot(
                [i, i + sign * 0.42],
                [value, value],
                color=MEAN_COLORS[side],
                linewidth=2,
                zorder=4,
            )
            tick.set_gid(f"mean-{panel}-{method}-{condition}")
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_ylabel(
        "Success (%)" if key == "success_rate" else "Progress (%)",
        fontsize=20,
        color=INK,
    )
    _policy_labels(ax, methods, fontsize=label_size)


def _difference_panel(ax, stats, task=None, metric_only=None, label_size=16.5):
    _style(ax)
    rows = {
        r["method"]: r
        for r in stats["differences"]
        if r["task"] == (task or "all_tasks_mean")
    }
    limits = [-5, 5]
    for offset, metric, color, marker in [
        (-0.13, "success", COLORS[0], "s"),
        (0.13, "progress", COLORS[1], "o"),
    ]:
        if metric_only and metric != metric_only:
            continue
        if metric_only:
            offset = 0
        for i, method in enumerate(stats["methods"]):
            row = rows[method]
            value, error = row[metric + "_delta_pp"], row[metric + "_se_pp"]
            if value is None:
                continue
            error = error or 0.0
            ax.errorbar(
                i + offset,
                value,
                yerr=error,
                fmt=marker,
                color=color,
                markersize=6,
                capsize=3,
                linewidth=1.4,
                zorder=4,
            )
            limits.extend([value - error, value + error])
    lower = math.floor((min(limits) - 4) / 10) * 10
    upper = math.ceil((max(limits) + 4) / 10) * 10
    ax.set_ylim(lower, upper)
    step = 20 if upper - lower > 60 else 10
    ax.set_yticks(np.arange(lower, upper + 1, step))
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
    ax.axhline(0, color="#555555", linewidth=1)
    ax.set_xlim(-0.6, len(stats["methods"]) - 0.4)
    ylabel = (
        "Δ progress (pp)"
        if metric_only == "progress"
        else "Δ success (pp)"
        if metric_only == "success"
        else "Perturbed − nominal (pp)"
    )
    ax.set_ylabel(ylabel, fontsize=19, color=INK)
    _policy_labels(ax, stats["methods"], fontsize=label_size)


def _save(fig, output, stem):
    for ext in ["svg", "png", "pdf"]:
        target = Path(output) / f"{stem}.{ext}"
        temporary = target.with_suffix(target.suffix + ".tmp")
        fig.savefig(temporary, format=ext, dpi=180, facecolor=fig.get_facecolor())
        temporary.replace(target)
    plt.close(fig)


def _retention_panel(ax, stats, metric):
    _style(ax)
    rows = {
        r["method"]: r for r in stats["differences"] if r["task"] == "all_tasks_mean"
    }
    limits = [0, 120]
    for i, method in enumerate(stats["methods"]):
        color = THEME["policies"][method]
        row = rows[method]
        value, error = row[metric + "_retained_pct"], row[metric + "_retained_se_pct"]
        if value is None:
            ax.text(i, 8, "n/a", ha="center", fontsize=9, color=color)
            continue
        bar = ax.bar(
            i,
            value,
            width=0.58,
            facecolor=color,
            edgecolor=color,
            linewidth=1.2,
            zorder=3,
        )[0]
        bar.set_gid(f"retention-bar-{metric}-{method}")
        if error is not None:
            ax.errorbar(
                i,
                value,
                yerr=error,
                fmt="none",
                ecolor=INK,
                capsize=3.5,
                capthick=1.2,
                elinewidth=1.2,
                zorder=4,
            )
        limits.extend([value - (error or 0), value + (error or 0)])
    lower = min(0, math.floor(min(limits) / 25) * 25)
    upper = math.ceil(max(limits) / 25) * 25
    ax.set_ylim(lower, upper)
    ax.set_yticks(np.arange(lower, upper + 1, 50))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0, symbol=""))
    ax.axhline(100, color="#555555", linewidth=1, linestyle="--", zorder=5)
    ax.set_xlim(-0.6, len(stats["methods"]) - 0.4)
    ax.set_ylabel(
        ("Progress" if metric == "progress" else "Success") + "\nretained (%)",
        fontsize=18,
        color=INK,
        linespacing=1,
    )
    if metric == "success":
        _policy_labels(ax, stats["methods"])
    else:
        ax.set_xticks([])


def draw(stats, output, stem, source_updated, supplementary=None):
    with plt.rc_context(
        {
            "font.family": [THEME["fonts"]["ui"], "DejaVu Sans"],
            "svg.fonttype": "path",
            "pdf.fonttype": 42,
            "font.size": 18,
            "font.weight": "medium",
            "text.color": INK,
        }
    ):
        fig = plt.figure(figsize=(24 if supplementary else 22, 8.8), facecolor="white")
        grid = fig.add_gridspec(
            1,
            4 if supplementary else 3,
            left=0.055,
            right=0.985,
            bottom=0.30,
            top=0.74,
            wspace=0.22 if supplementary else 0.25,
        )
        if supplementary:
            key = {
                "success": "success_rate",
                "progress": "progress",
                "difference": "difference",
            }[supplementary]
            panels = [(t, key, TITLES[t]) for t in stats["tasks"]]
        else:
            panels = [
                (None, "success_rate", "SUCCESS RATE"),
                (None, "progress", "RUBRIC PROGRESS"),
                (None, "difference", "PERFORMANCE RETAINED"),
            ]
        for i, (task, key, title) in enumerate(panels):
            if key == "difference" and not supplementary:
                inner = grid[0, i].subgridspec(2, 1, hspace=0.35)
                top = fig.add_subplot(inner[0, 0])
                bottom = fig.add_subplot(inner[1, 0])
                _retention_panel(top, stats, "progress")
                _retention_panel(bottom, stats, "success")
                top.set_xticks([])
                top.set_title(
                    title, fontsize=22, fontweight="bold", fontfamily=DISPLAY, pad=27
                )
                top.text(
                    -0.15,
                    1.27,
                    chr(97 + i),
                    transform=top.transAxes,
                    fontsize=23,
                    fontweight="bold",
                )
                top.text(
                    0.5,
                    1.06,
                    "Perturbed / nominal × 100 · ±1 paired SE",
                    ha="center",
                    transform=top.transAxes,
                    fontsize=13,
                    color=THEME["colors"]["dim"],
                )
                continue
            ax = fig.add_subplot(grid[0, i])
            if key == "difference":
                _difference_panel(ax, stats, task, label_size=13.5)
                subtitle = "Shared ICs · points ±1 paired standard error"
            else:
                _violin_panel(
                    ax, stats, key, task, label_size=13.5 if supplementary else 16.5
                )
                subtitle = (
                    "100% rubric completion · mark = observed rate"
                    if key == "success_rate"
                    else "Score distribution · mark = observed mean"
                )
            if supplementary and i:
                ax.set_ylabel("")
            ax.set_title(
                title.upper(),
                fontsize=22,
                fontweight="bold",
                fontfamily=DISPLAY,
                pad=27,
            )
            ax.text(
                -0.15,
                1.11,
                chr(97 + i),
                transform=ax.transAxes,
                fontsize=23,
                fontweight="bold",
            )
            ax.text(
                0.5,
                1.025,
                subtitle,
                ha="center",
                transform=ax.transAxes,
                fontsize=13,
                color=THEME["colors"]["dim"],
            )
        radius = stats["radius_mm"]
        radius_label = (
            f"{radius // 10} cm assigned subset"
            if radius
            else "All assigned radii · 10 / 20 / 30 cm"
        )
        title = (
            "Camera extrinsics · four-task mean"
            if not supplementary
            else "Supplementary · per-task "
            + {
                "success": "100% rubric completion",
                "progress": "rubric progress",
                "difference": "camera effect",
            }[supplementary]
        )
        fig.text(
            0.025, 0.951, title, fontsize=25, fontweight="bold", fontfamily=DISPLAY
        )
        fig.text(
            0.025,
            0.903,
            f"{radius_label}  |  {stats['completed']:,}/{stats['planned']:,} episodes scored  |  each task has 25% overall weight",
            fontsize=16,
            color=INK,
        )
        if supplementary == "difference":
            handles = [
                Line2D(
                    [],
                    [],
                    color=COLORS[0],
                    marker="s",
                    linestyle="",
                    label="Δ 100% rubric completion",
                ),
                Line2D(
                    [],
                    [],
                    color=COLORS[1],
                    marker="o",
                    linestyle="",
                    label="Δ progress",
                ),
            ]
        else:
            handles = [
                Patch(
                    facecolor=FILLS[0], edgecolor=COLORS[0], label="Nominal (left half)"
                ),
                Patch(
                    facecolor=FILLS[1],
                    edgecolor=COLORS[1],
                    label="Perturbed camera (right half)",
                ),
            ]
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.021, 0.867),
            frameon=False,
            prop={"size": 18, "weight": "medium"},
            ncol=2,
            handlelength=1,
            handletextpad=0.5,
        )
        stamp = datetime.fromtimestamp(source_updated, timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        notes = [
            "Success is final rubric progress = 100% for both camera arms. Success violins show Beta(1,1)-prior rate posteriors; progress violins show episode distributions (KDE bandwidth 0.1).",
            (
                "Δ is the signed percentage-point change, perturbed minus nominal, using shared completed ICs per task. Error bars are ±1 paired SE. Pending episodes are excluded."
                if supplementary
                else "Retention = 100 × perturbed mean / nominal mean on paired ICs; 100% means unchanged. Error bars: ±1 paired delta-method SE. Absolute changes are in the supplementary figure."
            ),
            (
                "All policies have 35 ICs per task in both arms; six share reference IDs. ASPIRE high retains its historical ICs."
                if supplementary
                else "Sample sizes and nominal completion counts are in the report tables. Zero nominal: n/a; success SE omitted at zero-event boundaries."
            ),
            "Historical and image source pairs are combined; per-episode sources are exported. ASPIRE high retains its historical ICs and runtime. "
            + stamp,
        ]
        for y, text in zip([0.14, 0.104, 0.068, 0.032], notes):
            fig.text(0.025, y, text, fontsize=13, color=THEME["colors"]["dim"])
        _save(fig, output, stem)


def build_combined_figures(data, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "raiden_fonts", output / "fonts", dirs_exist_ok=True)
    assert len(data["protocol"]["tasks"]) == 4, "Combined layout expects four tasks"
    artifacts = {}
    for radius in [0, *data["protocol"]["radii_mm"]]:
        stats = summarize(data, radius)
        stats["theme"] = THEME
        digest = hashlib.sha256(
            (
                SOURCE_VERSION + json.dumps(stats, sort_keys=True, allow_nan=False)
            ).encode()
        ).hexdigest()[:12]
        tag = f"{radius // 10}cm" if radius else "all"
        stem = f"combined_{tag}_{digest}"
        json_path = output / f"{stem}.json"
        paths = {ext: f"{stem}.{ext}" for ext in ["svg", "png", "pdf", "csv", "json"]}
        supplementary = {
            kind: {
                ext: f"supplementary_{kind}_{tag}_{digest}.{ext}"
                for ext in ["svg", "png", "pdf"]
            }
            for kind in ["success", "progress", "difference"]
        }
        required = list(paths.values()) + [
            name for item in supplementary.values() for name in item.values()
        ]
        if not all((output / name).exists() for name in required):
            stats["source_updated"] = data["updated"]
            draw(stats, output, stem, data["updated"])
            for kind, item in supplementary.items():
                draw(
                    stats,
                    output,
                    Path(item["svg"]).stem,
                    data["updated"],
                    supplementary=kind,
                )
            temporary = output / f"{stem}.csv.tmp"
            with temporary.open("w") as stream:
                fields = [
                    "task",
                    "method",
                    "condition",
                    "n",
                    "planned",
                    "success_rate",
                    "progress",
                    "progress_paired_nominal",
                    "progress_paired_perturbed",
                    "progress_retained_pct",
                    "progress_retained_se_pct",
                    "success_paired_nominal",
                    "success_paired_perturbed",
                    "success_retained_pct",
                    "success_retained_se_pct",
                    "progress_delta_pp",
                    "progress_se_pp",
                    "success_delta_pp",
                    "success_se_pp",
                    "nominal_full_completions",
                    "perturbed_full_completions",
                ]
                writer = csv.DictWriter(
                    stream, fieldnames=fields, extrasaction="ignore"
                )
                writer.writeheader()
                writer.writerows(stats["macro_rows"] + stats["task_rows"])
                writer.writerows(
                    dict(r, condition="paired_comparison") for r in stats["differences"]
                )
            temporary.replace(output / f"{stem}.csv")
            temporary = output / f"{stem}.json.tmp"
            temporary.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
            temporary.replace(json_path)
        else:
            stats = json.loads(json_path.read_text())
        artifacts[str(radius)] = dict(
            **paths,
            supplementary=supplementary,
            retention=[
                r for r in stats["differences"] if r["task"] == "all_tasks_mean"
            ],
            source_updated=stats["source_updated"],
            completed=stats["completed"],
            planned=stats["planned"],
        )
    return dict(
        status="ready",
        chart_type="two_split_violins_and_stacked_paired_retention_bars",
        main_layout="one row, three columns; right column has progress retention bars above success retention bars",
        supplementary_layout="one row, four tasks per metric; absolute changes retained",
        success_endpoint="100% rubric completion",
        artifacts=artifacts,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build_combined_figures(json.loads(args.data.read_text()), args.output)
    (args.output / "combined_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)
