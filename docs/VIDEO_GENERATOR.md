# Titanic video generator

`media/generate_titanic_video.py` is a packaging helper. It never invokes the experiment CLI.

It requires these worker outputs before it can render the final video:

- `data/artifacts/completed/metrics.json`
- `data/artifacts/completed/split_manifest.json`

The generator derives the development frame as every Titanic row index not listed in the manifest's `holdout_indices` or `holdout_row_indices`. Missingness and sex-by-survival plots are computed from that development frame only. The holdout is not used for descriptive plots. The dynamic metrics frame reads the selected model, validation table, holdout metrics, confusion matrix, leakage audit, and guard flags from `metrics.json`.

Prepare or render with the project virtual environment:

```bash
python -m pip install imageio-ffmpeg==0.8.2
MPLCONFIGDIR=/tmp/codex-mpl .venv/bin/python media/generate_titanic_video.py
```

The helper discovers FFmpeg through `imageio-ffmpeg`, uses macOS `say` for narration, encodes H.264 video with AAC audio, and writes stream evidence to `media/encoder_evidence.txt`. Intermediate frames, narration, concat manifests, and temporary audio/video files live under ignored `media/.build/`. The final MP4 is `media/titanic_walkthrough.mp4`.

The split narration does not claim ticket- or family-disjoint evaluation because those identifiers are unavailable in this Titanic source. It states that exact predictor-profile groups are kept together and that the realized partition is stratified, with residual family/ticket dependence still possible.
