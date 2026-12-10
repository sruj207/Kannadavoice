"""Phase 10: Reliability and edge-case test suite for Kannada Svara-TTS."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svara_core import (  # noqa: E402
    PROJECT_ROOT,
    chunk_kannada_text,
    generate_speech,
    load_svara_bundle,
)


def main() -> int:
    results = []
    out_dir = PROJECT_ROOT / "outputs" / "audio" / "reliability"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Invalid model path error handling
    try:
        load_svara_bundle(model_path=str(PROJECT_ROOT / "models" / "nonexistent_dir"))
        results.append({"test": "invalid_model_path", "passed": False, "detail": "Did not raise"})
    except Exception as exc:
        results.append({"test": "invalid_model_path", "passed": True, "detail": type(exc).__name__})

    # 2. Chunking sanity
    long_kn = (
        "ಕನ್ನಡ ಭಾಷೆ ಭಾರತದ ಅತ್ಯಂತ ಪ್ರಾಚೀನ ಮತ್ತು ಶ್ರೀಮಂತ ಭಾಷೆಗಳಲ್ಲಿ ಒಂದಾಗಿದೆ. "
        "ಇದಕ್ಕೆ ಎರಡು ಸಾವಿರ ವರ್ಷಗಳಿಗಿಂತಲೂ ಹೆಚ್ಚಿನ ಇತಿಹಾಸವಿದೆ. "
        "ಇಂದು ನಾವು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆಯ ಸಹಾಯದಿಂದ ಕನ್ನಡ ಧ್ವನಿ ಸಂಶ್ಲೇಷಣೆಯನ್ನು ಪರೀಕ್ಷಿಸುತ್ತಿದ್ದೇವೆ."
    )
    chunks = chunk_kannada_text(long_kn, max_chars=90)
    results.append({
        "test": "chunk_long_kannada",
        "passed": len(chunks) >= 2 and all(len(c) <= 90 for c in chunks),
        "detail": f"chunks={len(chunks)}",
    })

    # Load model once for inference edge cases
    bundle = load_svara_bundle(device="cuda", dtype_name="bfloat16")

    # 3. Empty input rejection
    try:
        generate_speech(bundle, text="   ", speaker="Kannada (Female)")
        results.append({"test": "empty_input", "passed": False, "detail": "Did not raise ValueError"})
    except ValueError:
        results.append({"test": "empty_input", "passed": True, "detail": "Raised ValueError"})

    # 4. Edge-case synthesis runs
    cases = [
        ("mixed_kn_en", "ನಾನು ಇಂದು AI ಮತ್ತು Machine Learning ಬಗ್ಗೆ ಕಲಿಯುತ್ತಿದ್ದೇನೆ.", "Kannada (Female)"),
        ("punctuation", "ಏನು?! ನಿಜವಾಗಲೂ... ಇದು ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ!", "Kannada (Female)"),
        ("long_paragraph", long_kn, "Kannada (Male)"),
        ("unsupported_symbols", "ನಮಸ್ಕಾರ ★☆ 12345.", "Kannada (Female)"),
        ("repeat_run_1", "ನಿಮ್ಮೆಲ್ಲರಿಗೂ ಶುಭ ದಿನ.", "Kannada (Female)"),
        ("repeat_run_2", "ನಿಮ್ಮೆಲ್ಲರಿಗೂ ಶುಭ ದಿನ.", "Kannada (Female)"),
    ]

    for name, text, speaker in cases:
        try:
            wav, metrics = generate_speech(bundle, text=text, speaker=speaker, chunk_chars=120)
            wav_path = out_dir / f"{name}.wav"
            sf.write(str(wav_path), wav, bundle.sample_rate, subtype="PCM_16")
            ok = wav_path.exists() and metrics["audio_duration_s"] > 0.2
            results.append({"test": name, "passed": ok, **metrics})
        except Exception as exc:
            results.append({"test": name, "passed": False, "detail": str(exc)})

    report_path = PROJECT_ROOT / "outputs" / "evaluation" / "reliability_results.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    passed = sum(1 for r in results if r["passed"])
    print(f"Reliability suite: {passed}/{len(results)} passed -> {report_path}")
    for r in results:
        print(f"  - {r['test']}: {'PASS' if r['passed'] else 'FAIL'} ({r.get('audio_duration_s', r.get('detail', ''))})")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
