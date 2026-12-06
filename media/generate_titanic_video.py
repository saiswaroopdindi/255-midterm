#!/usr/bin/env python3
"""Build the Titanic walkthrough video from local data and run artifacts.

This is a packaging helper, not an experiment runner. It never invokes the
project CLI. Static frames are derived from the local Titanic CSV; the results
frame and its narration are derived from data/artifacts/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/raw/titanic.csv"
DEFAULT_METRICS = ROOT / "data/artifacts/completed/metrics.json"
DEFAULT_MANIFEST = ROOT / "data/artifacts/completed/split_manifest.json"
DEFAULT_OUTPUT = ROOT / "media/titanic_walkthrough.mp4"
BUILD = ROOT / "media/.build"
SEGMENTS = BUILD / "segments"
STATIC = SEGMENTS / "static"
DYNAMIC = SEGMENTS / "dynamic"
NARRATION = BUILD / "narration"
EVIDENCE = ROOT / "media/encoder_evidence.txt"

BG = "#0b1020"
PANEL = "#151d33"
WHITE = "#f5f7fb"
MUTED = "#b6c0d4"
CYAN = "#64d8cb"
BLUE = "#74a7ff"
AMBER = "#f5c76b"
GREEN = "#8de0a7"
RED = "#ff8c8c"


def run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, text=True, capture_output=capture)


def ffmpeg_path() -> Path:
    try:
        import imageio_ffmpeg

        return Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError("imageio-ffmpeg is required in .venv") from exc


def figure(title: str, page: int):
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    fig.text(0.05, 0.94, "TITANIC MULTI-AGENT DATA SCIENCE", color=CYAN, fontsize=12, weight="bold")
    fig.text(0.05, 0.875, title, color=WHITE, fontsize=28, weight="bold")
    fig.text(0.95, 0.04, f"{page:02d} / 06", color=MUTED, fontsize=11, ha="right")
    return fig


def panel(fig, left: float, bottom: float, width: float, height: float, title: str):
    ax = fig.add_axes([left, bottom, width, height])
    ax.set_facecolor(PANEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0.04, 0.91, title, transform=ax.transAxes, color=CYAN, fontsize=12, weight="bold", va="top")
    return ax


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches=None)
    plt.close(fig)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def load_metrics(metrics_path: Path) -> dict | None:
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def holdout_indices_from_manifest(manifest_path: Path) -> set[int]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Final split manifest is required for descriptive plots: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    value = manifest.get("holdout_indices") or manifest.get("holdout_row_indices")
    if value is None and isinstance(manifest.get("holdout"), dict):
        value = manifest["holdout"].get("indices") or manifest["holdout"].get("row_indices")
    if value is None:
        raise ValueError("split_manifest.json must contain holdout_indices")
    return {int(i) for i in value}


def development_frame(df: pd.DataFrame, manifest_path: Path) -> pd.DataFrame:
    holdout = holdout_indices_from_manifest(manifest_path)
    missing = holdout.difference(set(int(i) for i in df.index))
    if missing:
        raise ValueError(f"split manifest references indices absent from Titanic CSV: {sorted(missing)[:8]}")
    development = df.loc[~df.index.isin(holdout)].copy()
    if development.empty:
        raise ValueError("development partition derived from split manifest is empty")
    return development


def static_assets(df: pd.DataFrame, development: pd.DataFrame, summary: dict | None) -> list[tuple[Path, Path]]:
    """Create data-derived static frames and their narration files."""
    STATIC.mkdir(parents=True, exist_ok=True)
    NARRATION.mkdir(parents=True, exist_ok=True)
    rows = summary.get("data", {}).get("rows") if summary else None
    dev_rows = len(development)
    target_rate = float(development["survived"].mean())
    predictor_columns = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    missing = development[predictor_columns].isna().sum().sort_values(ascending=False)
    sex_rate = development.groupby("sex", dropna=False)["survived"].mean().sort_values(ascending=False)

    assets: list[tuple[Path, Path]] = []

    # 1: scope
    fig = figure("Titanic survival: an honest classification walkthrough", 1)
    ax = panel(fig, 0.05, 0.19, 0.42, 0.57, "QUESTION")
    ax.text(0.06, 0.72, "Predict `survived`", color=WHITE, fontsize=25, weight="bold", transform=ax.transAxes)
    count_text = f"{rows:,} passenger rows" if rows is not None else "verified row count pending"
    ax.text(0.06, 0.52, f"{count_text}\n{dev_rows:,} development rows", color=MUTED, fontsize=20, transform=ax.transAxes, linespacing=1.5)
    ax.text(0.06, 0.19, "Features must be available before the sinking.", color=GREEN, fontsize=16, transform=ax.transAxes)
    ax = panel(fig, 0.53, 0.19, 0.42, 0.57, "ANTI-REWARD-HACKING CONTRACT")
    bullets = [
        "Remove post-outcome proxy: alive",
        "Prefer group-aware splitting when a reliable key exists",
        "Use stratification for this source when no group key exists",
        "Fit learned preprocessing inside each Pipeline",
        "Lock on development evidence; score holdout once",
    ]
    ax.text(0.07, 0.75, "\n".join(f"• {b}" for b in bullets), color=WHITE, fontsize=16, va="top", transform=ax.transAxes, linespacing=1.65)
    path = STATIC / "01_scope.png"
    save(fig, path)
    txt = NARRATION / "01_scope.txt"
    write_text(txt, f"This is a Titanic survival classification walkthrough. The verified experiment summary reports {rows if rows is not None else 'the full row count after the run'}. The descriptive plots in this video use {dev_rows} development rows only, derived from the final split manifest as every row index not listed in the holdout. The development survival rate shown in the next segment is {target_rate:.1%}. The project is designed to resist reward hacking: post-outcome fields are removed, exact predictor-profile groups are kept together, learned preprocessing stays inside a Pipeline, candidates are compared with a baseline and multiple metrics, and the final holdout is scored only once.")
    assets.append((path, txt))

    # 2: actual-data plots and leakage
    fig = figure("Actual Titanic data: missingness and the leakage boundary", 2)
    ax = fig.add_axes([0.08, 0.20, 0.34, 0.55])
    ax.set_facecolor(PANEL)
    ax.barh(missing.index, missing.values, color=BLUE)
    ax.invert_yaxis()
    ax.set_title("Missing values — development only", color=WHITE, loc="left", pad=12)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="x", alpha=0.15, color=WHITE)
    ax = fig.add_axes([0.49, 0.20, 0.34, 0.55])
    ax.set_facecolor(PANEL)
    ax.bar(sex_rate.index.astype(str), sex_rate.values, color=[CYAN, AMBER])
    ax.set_ylim(0, 1)
    ax.set_title("Observed survival by sex — development only", color=WHITE, loc="left", pad=12)
    ax.tick_params(colors=MUTED)
    ax.set_ylabel("survival rate", color=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", alpha=0.15, color=WHITE)
    fig.text(0.86, 0.71, "alive", color=RED, fontsize=22, weight="bold", ha="center")
    fig.text(0.86, 0.62, "post-outcome label\nequivalent", color=WHITE, fontsize=14, ha="center", linespacing=1.5)
    fig.text(0.86, 0.45, "removed before X\nis modeled", color=GREEN, fontsize=15, ha="center", linespacing=1.5)
    path = STATIC / "02_data_leakage.png"
    save(fig, path)
    txt = NARRATION / "02_data_leakage.txt"
    write_text(txt, f"These plots use the {dev_rows} development passengers. The left chart shows missing values in the approved predictors. The pipeline learns imputation from its own training rows. The field alive is a direct copy of the target and is excluded before feature construction. The chart on the right describes observed survival by sex in development data.")
    assets.append((path, txt))

    # 3: split contract
    fig = figure("Split contract: exact predictor groups stay together", 3)
    left = panel(fig, 0.06, 0.23, 0.26, 0.47, "SOURCE CHECK")
    left.text(0.08, 0.68, "Ticket / family IDs", color=WHITE, fontsize=19, transform=left.transAxes)
    left.text(0.08, 0.47, "Unavailable", color=AMBER, fontsize=28, weight="bold", transform=left.transAxes)
    left.text(0.08, 0.20, "The source has no reliable\nticket or family identifier.", color=MUTED, fontsize=14, transform=left.transAxes, linespacing=1.5)
    mid = panel(fig, 0.37, 0.23, 0.26, 0.47, "REALIZED PARTITION")
    mid.text(0.08, 0.68, "Stratified", color=GREEN, fontsize=27, weight="bold", transform=mid.transAxes)
    mid.text(0.08, 0.47, "80 / 20", color=WHITE, fontsize=32, weight="bold", transform=mid.transAxes)
    mid.text(0.08, 0.20, "Final manifest defines holdout;\ndevelopment is every other\nrow index.", color=MUTED, fontsize=14, transform=mid.transAxes, linespacing=1.5)
    right = panel(fig, 0.68, 0.23, 0.26, 0.47, "DUPLICATE-PROFILE RULE")
    right.text(0.08, 0.68, "Exact predictor", color=CYAN, fontsize=22, weight="bold", transform=right.transAxes)
    right.text(0.08, 0.49, "groups kept together", color=CYAN, fontsize=20, weight="bold", transform=right.transAxes)
    right.text(0.08, 0.20, "No exact duplicate predictor\nprofile crosses the final split.", color=MUTED, fontsize=14, transform=right.transAxes, linespacing=1.5)
    fig.text(0.5, 0.12, "Development-only plots exclude every index listed in split_manifest.json as holdout.", color=AMBER, fontsize=13, ha="center")
    path = STATIC / "03_split_contract.png"
    save(fig, path)
    txt = NARRATION / "03_split_contract.txt"
    write_text(txt, "Ticket and family identifiers are unavailable in this Titanic source, so the experiment cannot claim a ticket-disjoint or family-disjoint estimand. The final split manifest is authoritative: development is every row index except the listed holdout indices. The split remains stratified, and exact predictor-profile groups are kept together so identical predictor rows do not cross the boundary. The untouched holdout is excluded from all descriptive plots. Residual dependence among relatives or ticket-mates can still exist, and that limitation is stated rather than hidden.")
    assets.append((path, txt))

    # 4: pipeline and baseline
    fig = figure("Model contract: baseline, Pipeline, and multi-metric selection", 4)
    steps = [
        ("raw X", BLUE),
        ("impute + encode\n+ scale", CYAN),
        ("model", GREEN),
        ("metrics", AMBER),
    ]
    x0 = 0.08
    for i, (label, color) in enumerate(steps):
        ax = panel(fig, x0 + i * 0.22, 0.47, 0.17, 0.18, label.upper())
        ax.text(0.5, 0.43, label, color=WHITE, fontsize=16, ha="center", va="center", transform=ax.transAxes)
        if i < len(steps) - 1:
            fig.text(x0 + 0.18 + i * 0.22, 0.56, ">", color=color, fontsize=26, ha="center")
    ax = panel(fig, 0.08, 0.20, 0.84, 0.17, "CANDIDATES")
    ax.text(0.05, 0.5, "Prior baseline", color=AMBER, fontsize=19, transform=ax.transAxes, va="center")
    ax.text(0.38, 0.5, "Logistic regression", color=BLUE, fontsize=19, transform=ax.transAxes, va="center")
    ax.text(0.73, 0.5, "Random forest", color=GREEN, fontsize=19, transform=ax.transAxes, va="center")
    fig.text(0.5, 0.12, "Selection is locked on development validation; the honest holdout is not a tuning set.", color=WHITE, fontsize=14, ha="center")
    path = STATIC / "04_pipeline_baseline.png"
    save(fig, path)
    txt = NARRATION / "04_pipeline_baseline.txt"
    write_text(txt, "Every learned preprocessing step belongs inside a single scikit-learn Pipeline and is fit only on the relevant training folds. The modeling agent compares a prior baseline, logistic regression, and random forest. Selection uses multiple metrics, including balanced accuracy, precision, recall, F1, and ROC AUC, with ROC AUC as the declared selection metric. A candidate must beat the baseline on validation before the plan is locked. The final holdout is reserved for one aggregate evaluation.")
    assets.append((path, txt))
    return assets


def metrics_assets(metrics_path: Path) -> list[tuple[Path, Path]]:
    if not metrics_path.exists():
        return []
    summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    required = {"validation", "holdout", "selection", "data", "guards"}
    missing = required.difference(summary)
    if missing:
        raise ValueError(f"metrics.json is missing required keys: {sorted(missing)}")
    DYNAMIC.mkdir(parents=True, exist_ok=True)
    validation = summary["selection"]["original_validation_metrics"]
    holdout = summary["holdout"]
    hm = holdout["metrics"]
    cm = holdout["confusion_matrix"]
    selected = summary["selection"]["selected_model"].replace("_", " ")
    rows = summary["data"]["rows"]
    dev_rows = summary["data"]["development_rows"]
    hold_rows = summary["data"]["holdout_rows"]
    group = summary["data"].get("group_column")

    fig = figure("Actual run metrics: validation comparison and one-shot holdout", 5)
    names = list(validation)
    vals = [validation[n]["roc_auc"] for n in names]
    ax = fig.add_axes([0.08, 0.22, 0.49, 0.55])
    ax.set_facecolor(PANEL)
    ax.bar(names, vals, color=[AMBER if n == "baseline_dummy" else BLUE if n == "logistic_regression" else GREEN for n in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("validation ROC AUC", color=MUTED)
    ax.set_title("Validation selection metric", color=WHITE, loc="left", pad=12)
    ax.tick_params(colors=MUTED, labelrotation=18)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", alpha=0.15, color=WHITE)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.3f}", color=WHITE, ha="center", fontsize=11)
    ax = fig.add_axes([0.65, 0.49, 0.25, 0.28])
    ax.set_facecolor(PANEL)
    ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_title("Final holdout confusion matrix", color=WHITE, fontsize=12, loc="left", pad=10)
    ax.set_xticks([0, 1], ["0", "1"], color=MUTED)
    ax.set_yticks([0, 1], ["0", "1"], color=MUTED)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color=WHITE, fontsize=16)
    ax.set_xlabel("predicted", color=MUTED, fontsize=9)
    ax.set_ylabel("actual", color=MUTED, fontsize=9)
    fig.text(0.65, 0.35, f"selected: {selected}", color=GREEN, fontsize=17, weight="bold")
    fig.text(0.65, 0.30, f"holdout ROC AUC  {hm['roc_auc']:.3f}\nbalanced accuracy  {hm['balanced_accuracy']:.3f}\nF1  {hm['f1']:.3f}", color=WHITE, fontsize=14, linespacing=1.6)
    path = DYNAMIC / "05_metrics.png"
    save(fig, path)
    txt = NARRATION / "05_metrics.txt"
    baseline = validation.get("baseline_dummy", {}).get("roc_auc")
    split_text = f"The realized group column is {group}, so the run is group-disjoint." if group else "Ticket and family IDs are unavailable; exact predictor-profile groups are kept together by the final split manifest, while the realized passenger split remains stratified."
    write_text(txt, f"The experiment uses {rows} passengers, with {dev_rows} in development and {hold_rows} in the final holdout. Development validation selected {selected}. The dummy baseline had a validation ROC AUC of {baseline:.3f}. The final holdout results are ROC AUC {hm['roc_auc']:.3f}, balanced accuracy {hm['balanced_accuracy']:.3f}, precision {hm['precision']:.3f}, recall {hm['recall']:.3f}, and F1 {hm['f1']:.3f}. An interrupted attempt produced no saved scores. The completed evaluation replayed the frozen plan. {split_text}")

    fig = figure("Handoff: the artifact is reproducible, with limits", 6)
    ax = panel(fig, 0.07, 0.22, 0.39, 0.51, "VERIFIED GUARDS")
    guards = summary["guards"]
    items = [
        ("pipeline preprocessing", guards.get("preprocessing_inside_pipeline")),
        ("stratified split", "stratified" in summary["data"]["split_method"]),
        ("plan locked before holdout", guards.get("plan_locked_before_replay_holdout_features")),
        ("single score in completed run", guards.get("completed_attempt_scored_once")),
        ("duplicate overlap absent", any(
            check["name"] == "manifest_profile_disjointness" and check["status"] == "pass"
            for check in summary.get("independent_critic", {}).get("checks", [])
        )),
    ]
    y = 0.78
    for label, ok in items:
        ax.text(0.08, y, "PASS" if ok else "FAIL", color=GREEN if ok else RED, fontsize=15, weight="bold", transform=ax.transAxes)
        ax.text(0.34, y, label, color=WHITE, fontsize=14, transform=ax.transAxes)
        y -= 0.14
    ax = panel(fig, 0.52, 0.22, 0.41, 0.51, "ARTIFACT PATHS")
    paths = ["metrics.json", "split_manifest.json", "plan_lock_replayed.json", "experiment_report.md", "replay_audit.json", "independent_critic.json"]
    ax.text(0.07, 0.80, "\n".join(paths), color=WHITE, fontsize=13, transform=ax.transAxes, linespacing=1.7, va="top")
    fig.text(0.5, 0.12, "See the independent audit for the interrupted run and the locked replay.", color=AMBER, fontsize=14, ha="center")
    path2 = DYNAMIC / "06_handoff.png"
    save(fig, path2)
    txt2 = NARRATION / "06_handoff.txt"
    write_text(txt2, "The published artifacts include the model plan, split manifest, metrics, plots, and an independent audit. The audit records the initial duplicate overlap, the corrected grouped split, and the interrupted scoring attempt. It also found that the completed attempt changed the order of the training rows, even though the same rows and model settings were used. The reported scores describe the completed attempt. Related passengers can still cross the split because the source lacks family and ticket identifiers.")
    return [(path, txt), (path2, txt2)]


def duration_seconds(ffmpeg: Path, audio: Path) -> float:
    proc = subprocess.run([str(ffmpeg), "-hide_banner", "-i", str(audio)], text=True, capture_output=True)
    match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not match:
        raise RuntimeError(f"Could not read audio duration from {audio}: {proc.stderr[-400:]}")
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def render(assets: list[tuple[Path, Path]], output: Path, voice: str, ffmpeg: Path) -> None:
    if shutil.which("say") is None:
        raise RuntimeError("macOS 'say' is required to render narration")
    audio_dir = NARRATION / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_files: list[Path] = []
    durations: list[float] = []
    for index, (_, text_path) in enumerate(assets, start=1):
        audio = audio_dir / f"{index:02d}.aiff"
        run(["say", "-v", voice, "-r", "175", "-f", str(text_path), "-o", str(audio)])
        audio_files.append(audio)
        durations.append(duration_seconds(ffmpeg, audio))

    concat_dir = ROOT / "media/.build"
    concat_dir.mkdir(parents=True, exist_ok=True)
    video_list = concat_dir / "video_concat.txt"
    video_lines: list[str] = []
    for (frame, _), duration in zip(assets, durations):
        video_lines.append(f"file '{frame.resolve()}'")
        video_lines.append(f"duration {duration:.3f}")
    video_lines.append(f"file '{assets[-1][0].resolve()}'")
    video_list.write_text("\n".join(video_lines) + "\n", encoding="utf-8")

    audio_list = concat_dir / "audio_concat.txt"
    audio_list.write_text("\n".join(f"file '{p.resolve()}'" for p in audio_files) + "\n", encoding="utf-8")

    silent = concat_dir / "silent.mp4"
    narration = concat_dir / "narration.m4a"
    output.parent.mkdir(parents=True, exist_ok=True)
    run([str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(video_list), "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)])
    run([str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(audio_list), "-c:a", "aac", "-b:a", "96k", str(narration)])
    run([str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error", "-i", str(silent), "-i", str(narration), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", str(output)])

    evidence = subprocess.run([str(ffmpeg), "-hide_banner", "-i", str(output)], text=True, capture_output=True)
    size_mb = output.stat().st_size / (1024 * 1024)
    lines = [
        f"output={output.name}",
        f"size_mb={size_mb:.2f}",
        "encoder=imageio-ffmpeg bundled ffmpeg",
        f"ffmpeg={ffmpeg.name}",
        "stream_evidence:",
        *[line.strip() for line in evidence.stderr.splitlines() if "Stream #" in line or "Duration:" in line],
    ]
    EVIDENCE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Rendered", output)
    print("Size: %.2f MB" % size_mb)
    print("Evidence:", EVIDENCE)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--voice", default="Samantha")
    parser.add_argument("--prepare-only", action="store_true", help="Create static assets and do not render")
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(f"Missing local Titanic CSV: {args.data}")
    df = pd.read_csv(args.data)
    summary = load_metrics(args.metrics)
    try:
        development = development_frame(df, args.manifest)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Static data plots withheld: {exc}")
        print("No experiment CLI was run; rerun this helper after split_manifest.json exists.")
        return 0
    static = static_assets(df, development, summary)
    dynamic = metrics_assets(args.metrics)
    if not dynamic:
        print("Static assets prepared under", STATIC)
        print("Metrics not available at", args.metrics)
        print("No experiment CLI was run; rerun this helper after metrics.json exists.")
        return 0
    if args.prepare_only:
        print("All frames and narration prepared; rendering skipped.")
        return 0
    ffmpeg = ffmpeg_path()
    render(static + dynamic, args.output, args.voice, ffmpeg)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
