"""Phase 4: Objective audio quality evaluation for generated Kannada WAV files."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def analyze_wav(path: Path) -> Dict[str, object]:
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)

    duration_s = len(data) / float(sr)
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    peak_dbfs = 20.0 * np.log10(peak) if peak > 1e-9 else -120.0
    rms = float(np.sqrt(np.mean(data ** 2))) if len(data) else 0.0
    rms_dbfs = 20.0 * np.log10(rms) if rms > 1e-9 else -120.0
    dc_offset = float(np.mean(data)) if len(data) else 0.0

    clipped_samples = int(np.sum(np.abs(data) >= 0.999))
    silence_thresh = 0.01  # ~ -40 dBFS
    silence_ratio = float(np.mean(np.abs(data) < silence_thresh)) if len(data) else 1.0

    # Leading & trailing silence in seconds
    non_silent = np.where(np.abs(data) >= silence_thresh)[0]
    if len(non_silent) > 0:
        leading_sil_s = float(non_silent[0]) / sr
        trailing_sil_s = float(len(data) - 1 - non_silent[-1]) / sr
    else:
        leading_sil_s = duration_s
        trailing_sil_s = 0.0

    # Check abrupt sample-to-sample jumps (> 0.5) as potential click/artifact indicator
    diffs = np.abs(np.diff(data)) if len(data) > 1 else np.array([0.0])
    click_spikes = int(np.sum(diffs > 0.5))

    return {
        "file": path.name,
        "sample_rate": sr,
        "duration_s": round(duration_s, 3),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "dc_offset": round(dc_offset, 6),
        "clipped_samples": clipped_samples,
        "silence_ratio": round(silence_ratio, 3),
        "leading_silence_s": round(leading_sil_s, 3),
        "trailing_silence_s": round(trailing_sil_s, 3),
        "click_spikes": click_spikes,
    }


def main() -> int:
    audio_dir = PROJECT_ROOT / "outputs" / "audio"
    eval_dir = PROJECT_ROOT / "outputs" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    wavs = sorted(audio_dir.glob("*.wav"))
    if not wavs:
        print(f"No .wav files found in {audio_dir}", file=sys.stderr)
        return 1

    metrics: List[Dict[str, object]] = [analyze_wav(w) for w in wavs]
    json_path = eval_dir / "audio_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    lines = [
        "# Kannada Audio Evaluation Report",
        "",
        "## Objective Signal Metrics (Measured)",
        "",
        "| File | SR (Hz) | Duration (s) | Peak (dBFS) | RMS (dBFS) | Clipped | Silence Ratio | Lead/Trail Silence (s) | Click Spikes |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        lines.append(
            f"| {m['file']} | {m['sample_rate']} | {m['duration_s']} | {m['peak_dbfs']} | "
            f"{m['rms_dbfs']} | {m['clipped_samples']} | {m['silence_ratio']} | "
            f"{m['leading_silence_s']} / {m['trailing_silence_s']} | {m['click_spikes']} |"
        )

    lines.extend([
        "",
        "## Subjective Kannada Speech Quality (Requires Human Listening)",
        "",
        "Objective signal metrics cannot verify linguistic naturalness. Listen to each WAV in `outputs/audio/` and score:",
        "- [ ] **Kannada pronunciation:** Vowel lengths, retroflex consonants (`ಟ, ಣ, ಳ`), and *ottaksharas* (`ಕ್ಷ, ಜ್ಞ`).",
        "- [ ] **Word clarity:** No slurred or dropped syllables.",
        "- [ ] **Sentence flow & pauses:** Natural comma/period phrasing.",
        "- [ ] **Naturalness:** Human cadence vs. robotic/AI artifacts.",
        "",
    ])

    md_path = eval_dir / "evaluation_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Evaluated {len(metrics)} WAV files -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
