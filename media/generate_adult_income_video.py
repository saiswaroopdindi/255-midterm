#!/usr/bin/env python3
"""Render the Adult Income walkthrough from four completed result artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts/adult-income"
OUTPUT = ROOT / "media/adult_income_walkthrough.mp4"

BG = "#101b2a"
PANEL = "#1a2a3b"
WHITE = "#f2f6fa"
MUTED = "#b8c9d7"
TEAL = "#72e3c0"
BLUE = "#a9c6ff"
GOLD = "#ffce85"
RULE = "#3b5064"
FPS = 25
SAMPLE_RATE = 24000

MODEL_NAMES = {
    "prior_dummy": "Prior dummy",
    "logistic_regression": "Logistic regression",
    "hist_gradient_boosting": "Histogram gradient boosting",
}
METRIC_NAMES = {
    "roc_auc": "ROC AUC",
    "average_precision": "Average precision",
    "balanced_accuracy": "Balanced accuracy",
    "accuracy": "Accuracy",
    "f1": "F1",
    "precision": "Precision",
    "recall": "Recall",
}


@dataclass
class Slide:
    title: str
    narration: str
    figure: object


def read_evidence():
    names = ("plan", "development", "test", "attempt")
    payload = {name: (RESULTS / f"{name}.json").read_bytes() for name in names}
    plan, dev, test, attempt = (json.loads(payload[name]) for name in names)

    for owner, key, source in (
        (plan, "development_artifact_sha256", "development"),
        (test, "plan_sha256", "plan"),
        (attempt, "plan_sha256", "plan"),
        (attempt, "test_artifact_sha256", "test"),
    ):
        if owner[key] != hashlib.sha256(payload[source]).hexdigest():
            raise ValueError(f"{source}.json does not match its recorded digest")
    if attempt["state"] != "completed" or attempt["completed_utc"] != test["completed_utc"]:
        raise ValueError("The claimed test attempt must have completed")
    timestamps = [plan["locked_utc"], attempt["claimed_utc"], attempt["completed_utc"]]
    times = [datetime.fromisoformat(value) for value in timestamps]
    if times != sorted(times):
        raise ValueError("Expected plan lock, test claim, then test completion")
    if (plan["selected_model"], plan["threshold"]) != (test["selected_model"], test["threshold"]):
        raise ValueError("Test model or threshold disagrees with the locked plan")
    official = test["official_test_rows"]
    excluded = test["excluded_profile_overlap_rows"]
    evaluated = test["evaluated_rows"]
    if official != plan["expected_test_rows"] or official != excluded + evaluated:
        raise ValueError("Test row totals disagree with the plan or eligibility counts")
    if sum(map(sum, test["confusion_matrix"])) != evaluated:
        raise ValueError("Confusion matrix total disagrees with the evaluated count")
    if test["remaining_development_profile_overlap"] or any(
        fold["overlapping_profiles"] for fold in dev["folds"]
    ):
        raise ValueError("The artifacts report a development profile overlap")
    return plan, dev, test, attempt


def box(fig, x, y, width, height, color=PANEL):
    from matplotlib.patches import Rectangle

    fig.add_artist(Rectangle((x, y), width, height, transform=fig.transFigure,
                             facecolor=color, edgecolor="none", zorder=0))


def label(fig, x, y, value, size=20, color=WHITE, *, bold=False, align="left"):
    fig.text(x, y, value, fontsize=size, color=color, weight="bold" if bold else "normal",
             ha=align, va="top", linespacing=1.4, zorder=1)


def create_slides(plt, plan, dev, test, attempt):
    slides = []

    def slide(title, narration):
        fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
        box(fig, .055, .925, .026, .007, TEAL)
        label(fig, .094, .944, "UCI ADULT INCOME", 14, TEAL, bold=True)
        label(fig, .055, .866, title, 38, bold=True)
        box(fig, .055, .099, .89, .002, RULE)
        label(fig, .055, .074, "ADULT INCOME EXPERIMENT WALKTHROUGH", 11, MUTED)
        label(fig, .945, .074, f"{len(slides) + 1} / 7", 11, MUTED, align="right")
        slides.append(Slide(title, narration, fig))
        return fig

    def card(fig, x, y, width, height, heading, main, detail, *, color=TEAL):
        box(fig, x, y, width, height)
        label(fig, x + .024, y + height - .038, heading, 14, color, bold=True)
        label(fig, x + .024, y + height - .108, main, 27, bold=True)
        label(fig, x + .024, y + height - .205, detail, 17, MUTED)

    selected = MODEL_NAMES[plan["selected_model"]]
    threshold = plan["threshold"]
    rows = dev["rows"]
    predictors = len(plan["predictors"])
    official = test["official_test_rows"]
    excluded = test["excluded_profile_overlap_rows"]
    evaluated = test["evaluated_rows"]
    scores = test["metrics"]
    model_scores = dev["models"]
    folds = dev["folds"]

    fig = slide("Where development ends", (
        f"The U C I Adult task is to predict whether reported annual income exceeds fifty thousand dollars. "
        f"The official development partition has {rows:,} rows. "
        f"Modeling uses {predictors} approved predictors. Income is the label; race, sex, the census weight, "
        "and the redundant text education field are excluded from the inputs. "
        "Candidate comparison and the winning model's full development fit happen before the plan is locked. "
        "Only the scoring step fetches the separate official test, after it records an exclusive claim."
    ))
    label(fig, .055, .735, "Predict reported annual income above $50,000", 24, MUTED)
    card(fig, .055, .272, .432, .361, "DEVELOPMENT  /  adult.data", f"{rows:,} rows",
         f"{predictors} approved predictors\nCompare models, refit winner, lock plan")
    card(fig, .513, .272, .432, .361, "OFFICIAL TEST  /  adult.test", "Claim before fetch",
         "Apply the locked eligibility rule\nScore the frozen winner once", color=GOLD)
    label(fig, .055, .201, "Excluded inputs   Income label, race, sex, census weight, text education", 17, MUTED)

    fig = slide("Development folds keep profiles together", (
        f"Stratified Group K Fold creates {len(folds)} development validation folds. "
        "Rows with identical approved predictor values share a group, and the splitter aims for similar income "
        "class proportions across folds. Each model trains on the other folds and predicts the held-out fold. "
        f"Every development row is validated once. Across the folds shown here, "
        f"the over-fifty-thousand-dollar class ranges from "
        f"{min(fold['validation_positive_rate'] for fold in folds):.1%} to "
        f"{max(fold['validation_positive_rate'] for fold in folds):.1%}, "
        "with zero shared profiles between training and validation in every fold."
    ))
    label(fig, .055, .722, "StratifiedGroupKFold", 23, TEAL, bold=True)
    label(fig, .055, .645, f"{dev['unique_predictor_profiles']:,} distinct groups", 21, bold=True)
    label(fig, .055, .563, "One group per exact profile\nof approved predictor values.\n\nStratification aims for similar\nincome-class proportions.", 18, MUTED)
    box(fig, .425, .226, .52, .514)
    columns = ((.452, "Fold"), (.547, "Validation rows"), (.718, "> $50K"), (.845, "Overlap"))
    for x, name in columns:
        label(fig, x, .685, name, 15, TEAL, bold=True)
    for i, fold in enumerate(folds):
        y = .59 - i * .115
        box(fig, .452, y + .023, .466, .0015, RULE)
        for (x, _), value in zip(columns, (fold["fold"], f"{fold['validation_rows']:,}",
                                              f"{fold['validation_positive_rate']:.1%}",
                                              fold["overlapping_profiles"])):
            label(fig, x, y, str(value), 20)
    label(fig, .055, .172, "Each development row appears in validation exactly once.", 18, MUTED)

    fig = slide("Preprocessing learns inside each Pipeline", (
        "Inside each candidate's scikit-learn Pipeline, numeric features use median imputation and standard "
        "scaling. Categorical features use most frequent imputation and one-hot encoding, with unknown categories "
        "ignored. A fresh Pipeline learns these transforms on the training side of each fold. "
        "Validation rows only pass through the fitted transforms. The prior dummy baseline learns the "
        "training fold's positive-class frequency and returns that probability for every row."
    ))
    card(fig, .055, .348, .432, .342, "NUMERIC FEATURES", "Median → standard scale",
         "Fill missing numeric values\nCenter and scale from training data")
    card(fig, .513, .348, .432, .342, "CATEGORICAL FEATURES", "Mode → one-hot encode",
         "Fill with most frequent category\nIgnore unseen categories", color=BLUE)
    label(fig, .055, .264, "Training fold  →  Fit transforms and classifier", 20, bold=True)
    label(fig, .055, .191, "Validation fold  →  Transform and predict with the fitted Pipeline", 18, MUTED)

    selected_auc = model_scores[plan["selected_model"]]["mean"]["roc_auc"]
    fig = slide("Development results choose the model", (
        "All three models use the same grouped development folds. "
        f"The prior dummy mean R O C A U C was {model_scores['prior_dummy']['mean']['roc_auc']:.3f}. "
        f"Logistic regression scored {model_scores['logistic_regression']['mean']['roc_auc']:.3f}, "
        f"and histogram gradient boosting scored {model_scores['hist_gradient_boosting']['mean']['roc_auc']:.3f}. "
        "The plan selects the largest mean R O C A U C. The shown standard deviations describe variation across "
        f"folds. {selected} won at {selected_auc:.3f}. It was refit on all development rows, "
        f"then locked with a classification threshold of {threshold:g}."
    ))
    box(fig, .055, .259, .89, .477)
    dev_columns = ((.079, "Model"), (.469, "ROC AUC ± SD"), (.651, "Avg. precision"), (.814, "Balanced acc."))
    for x, heading in dev_columns:
        label(fig, x, .685, heading, 15, TEAL, bold=True)
    for i, (key, name) in enumerate(MODEL_NAMES.items()):
        y = .59 - i * .109
        box(fig, .079, y + .026, .84, .0015, RULE)
        mean, sd = model_scores[key]["mean"], model_scores[key]["sample_sd"]
        values = (name, f"{mean['roc_auc']:.3f} ± {sd['roc_auc']:.3f}",
                  f"{mean['average_precision']:.3f}", f"{mean['balanced_accuracy']:.3f}")
        color = TEAL if key == plan["selected_model"] else WHITE
        for (x, _), value in zip(dev_columns, values):
            label(fig, x, y, value, 18, color, bold=key == plan["selected_model"])
    label(fig, .055, .205, f"Locked winner   {selected}   /   Threshold {threshold:g}", 20, bold=True)

    tn, fp = test["confusion_matrix"][0]
    fn, tp = test["confusion_matrix"][1]
    fig = slide("Locked test results on eligible rows", (
        f"The completed attempt scored {selected} on {evaluated:,} eligible official test rows. "
        f"R O C A U C was {scores['roc_auc']:.3f}, and average precision was "
        f"{scores['average_precision']:.3f}. At the locked threshold of {threshold:g}, accuracy was "
        f"{scores['accuracy']:.3f}, balanced accuracy was {scores['balanced_accuracy']:.3f}, "
        f"precision was {scores['precision']:.3f}, recall was {scores['recall']:.3f}, "
        f"and F one was {scores['f1']:.3f}. The confusion matrix shows {fp:,} false positives "
        f"and {fn:,} false negatives."
    ))
    label(fig, .055, .745, f"{selected}   /   {evaluated:,} rows   /   Threshold {threshold:g}", 20, MUTED)
    box(fig, .055, .184, .412, .495)
    for i, (key, name) in enumerate(METRIC_NAMES.items()):
        y = .631 - i * .062
        label(fig, .079, y, name, 17, TEAL if i < 2 else WHITE)
        label(fig, .438, y, f"{scores[key]:.3f}", 18, TEAL if i < 2 else WHITE, bold=True, align="right")
    box(fig, .492, .184, .453, .495)
    label(fig, .517, .629, "CONFUSION MATRIX", 15, TEAL, bold=True)
    label(fig, .756, .573, "Predicted income", 16, MUTED, align="center")
    for i, (x, income) in enumerate(((.69, "≤ $50K"), (.825, "> $50K"))):
        label(fig, x + .054, .509, income, 17, align="center")
        for y, count, tag in ((.362, (tn, fp)[i], ("TN", "FP")[i]),
                              (.239, (fn, tp)[i], ("FN", "TP")[i])):
            box(fig, x, y, .108, .102, RULE)
            label(fig, x + .054, y + .081, f"{count:,}", 20, bold=True, align="center")
            label(fig, x + .054, y + .031, tag, 10, MUTED, align="center")
    label(fig, .517, .477, "Actual income", 15, MUTED)
    label(fig, .517, .429, "≤ $50K", 17)
    label(fig, .517, .306, "> $50K", 17)

    fig = slide("Which official test rows were eligible?", (
        f"The official test contained {official:,} rows. The locked rule excludes any official test row "
        f"whose approved predictor profile also occurs in development. It excluded {excluded:,} rows, "
        f"or {excluded / official:.1%}, and kept {evaluated:,}. Eligibility depends on the predictor values, "
        "before imputation, and is independent of the outcome label. The artifact records zero shared profiles "
        "after filtering. All eligible rows remain, including any profile repeated only within the test partition."
    ))
    label(fig, .055, .703, f"{official:,} official test rows", 28, bold=True)
    width = .89 * evaluated / official
    box(fig, .055, .548, width, .071, TEAL)
    box(fig, .055 + width, .548, .89 - width, .071, GOLD)
    card(fig, .055, .218, .432, .278, "RETAINED", f"{evaluated:,} ({evaluated / official:.1%})",
         "Profiles absent from development")
    card(fig, .513, .218, .432, .278, "EXCLUDED", f"{excluded:,} ({excluded / official:.1%})",
         "Profiles seen in development", color=GOLD)
    label(fig, .055, .165, "Zero remaining exact profile overlaps with development.", 17, MUTED)

    fig = slide("What these results can tell us", (
        "The test scores estimate performance on official Adult test rows with predictor profiles absent "
        "from development. Removing overlapping profiles changes the evaluated population. "
        "Different profiles can still describe related or near-identical records, and validation folds "
        "capture only some sources of uncertainty. The aggregate scores do not establish subgroup fairness, "
        "causal effects, or performance on today's population. The published plan, development summary, "
        "attempt record, and test aggregates preserve the scoring sequence and the scope of the result."
    ))
    limits = (
        ("Evaluation scope", "The profile filter changes which official test rows the metrics describe."),
        ("Residual similarity", "Exact-profile matching can leave near-duplicates or related records."),
        ("External validity", "One historical benchmark provides limited evidence about fairness and current performance."),
    )
    for i, (heading, detail) in enumerate(limits):
        y = .711 - i * .139
        box(fig, .055, y - .088, .89, .115)
        label(fig, .079, y, heading, 20, TEAL, bold=True)
        label(fig, .079, y - .044, detail, 17)
    date = datetime.fromisoformat(attempt["completed_utc"]).strftime("%Y-%m-%d")
    label(fig, .055, .244, f"Recorded test attempt completed {date} UTC", 16, MUTED)
    label(fig, .055, .18, "Evidence files  /  plan.json  ·  development.json  ·  attempt.json  ·  test.json", 15, MUTED)
    return slides


def render(slides: list[Slide], build: Path, voice: str, ffmpeg: str) -> tuple[Path, list[int]]:
    starts = []
    video_list = []
    total_frames = 0
    samples_per_frame = SAMPLE_RATE // FPS
    combined = build / "narration.wav"
    with wave.open(str(combined), "wb") as narration:
        narration.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        for index, slide in enumerate(slides, start=1):
            stem = f"slide-{index:02}"
            frame = build / f"{stem}.png"
            speech = build / f"{stem}.wav"
            script = build / f"{stem}.txt"
            slide.figure.savefig(frame)
            script.write_text(slide.narration + "\n", encoding="utf-8")
            subprocess.run([
                "say", "-v", voice, "-r", "165", "--file-format", "WAVE",
                "--data-format", f"LEI16@{SAMPLE_RATE}", "-f", str(script), "-o", str(speech),
            ], check=True)
            with wave.open(str(speech), "rb") as audio:
                samples = audio.getnframes()
                pcm = audio.readframes(samples)
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                    raise ValueError(f"Unexpected narration format for {stem}")
                if len(pcm) != 2 * samples or not any(pcm):
                    raise ValueError(f"Missing narration audio for {stem}")

            # Pad each clip to a whole number of video frames so slide and audio boundaries align.
            tail = SAMPLE_RATE // 2
            frames = (samples + tail + samples_per_frame - 1) // samples_per_frame
            starts.append(total_frames)
            total_frames += frames
            narration.writeframes(pcm + bytes(2 * (frames * samples_per_frame - samples)))
            video_list.extend([f"file '{frame.name}'", f"duration {frames / FPS:.2f}"])

    video_list.append(f"file '{frame.name}'")
    (build / "frames.txt").write_text("\n".join(video_list) + "\n", encoding="utf-8")
    video = build / OUTPUT.name
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "1", "-i", "frames.txt",
        "-i", combined.name, "-map", "0:v:0", "-map", "1:a:0",
        "-r", str(FPS), "-fps_mode", "cfr", "-t", f"{total_frames / FPS:.2f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(video),
    ], cwd=build, check=True)
    return video, starts


def write_transcript(slides: list[Slide], starts: list[int]):
    lines = ["# Adult Income walkthrough transcript", ""]
    for slide, start in zip(slides, starts):
        minutes, seconds = divmod(start // FPS, 60)
        lines.extend([f"## {minutes:02d}:{seconds:02d} · {slide.title}", "", slide.narration, ""])
    OUTPUT.with_name("adult_income_transcript.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", default="Samantha")
    args = parser.parse_args()
    try:
        evidence = read_evidence()
    except FileNotFoundError as exc:
        parser.exit(2, f"Waiting for completed Adult Income artifacts. Missing {exc.filename}\n")
    except (TypeError, ValueError, KeyError) as exc:
        parser.exit(2, f"Invalid or incomplete Adult Income artifacts. {exc}\n")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()

    with tempfile.TemporaryDirectory(prefix="adult-income-video-", dir="/tmp") as tmp:
        build = Path(tmp)
        os.environ.setdefault("MPLCONFIGDIR", str(build / "matplotlib"))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        slides = create_slides(plt, *evidence)
        video, starts = render(slides, build, args.voice, ffmpeg)
        subprocess.run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-i", str(video),
            "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-",
        ], check=True)
        shutil.move(video, OUTPUT)
        write_transcript(slides, starts)
    print(f"Rendered {OUTPUT}")


if __name__ == "__main__":
    main()
