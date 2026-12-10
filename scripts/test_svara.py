"""Phase 3: Standalone Kannada TTS inference test using Svara-TTS v1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svara_core import PROJECT_ROOT, generate_speech, get_gpu_memory_stats, load_svara_bundle

TEST_SENTENCES = [
    ("01_greeting", "ನಮಸ್ಕಾರ, ನಿಮ್ಮನ್ನು ಭೇಟಿಯಾಗಿದ್ದು ತುಂಬಾ ಸಂತೋಷವಾಗಿದೆ."),
    ("02_intro", "ನನ್ನ ಹೆಸರು ಸೃಜನ್. ನಾನು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ತಂತ್ರಜ್ಞಾನದಲ್ಲಿ ಕೆಲಸ ಮಾಡುತ್ತಿದ್ದೇನೆ."),
    ("03_project", "ಇಂದು ನಾವು ಕನ್ನಡ ಪಠ್ಯದಿಂದ ನೈಸರ್ಗಿಕ ಧ್ವನಿಯನ್ನು ರಚಿಸುವ ವ್ಯವಸ್ಥೆಯನ್ನು ನಿರ್ಮಿಸುತ್ತಿದ್ದೇವೆ."),
    ("04_welcome", "ನಿಮ್ಮೆಲ್ಲರಿಗೂ ಹೃತ್ಪೂರ್ವಕ ಸ್ವಾಗತ."),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Svara-TTS v1 Kannada inference")
    parser.add_argument("--speaker", default="Kannada (Female)", choices=["Kannada (Female)", "Kannada (Male)", "kn_female", "kn_male"])
    parser.add_argument("--emotion", default="none", choices=["none", "<clear>", "<happy>", "<sad>", "<anger>", "<fear>"])
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text", default=None, help="Optional single custom Kannada sentence")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "outputs" / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        bundle = load_svara_bundle(device=args.device, dtype_name=args.dtype)
        print(f"Model loaded in {bundle.load_time_s:.2f}s | GPU mem after load: {get_gpu_memory_stats(args.device)}")

        items = [("custom", args.text)] if args.text else TEST_SENTENCES
        results = []

        for name, sentence in items:
            wav, metrics = generate_speech(
                bundle=bundle,
                text=sentence,
                speaker=args.speaker,
                emotion=args.emotion,
            )
            wav_path = out_dir / f"{name}_{args.speaker.replace(' ', '_').replace('(', '').replace(')', '').lower()}.wav"
            sf.write(str(wav_path), wav, bundle.sample_rate, subtype="PCM_16")
            row = {"name": name, "text": sentence, "file": str(wav_path), **metrics}
            results.append(row)
            print(
                f"[{name}] dur={metrics['audio_duration_s']}s | time={metrics['generation_time_s']}s | "
                f"RTF={metrics['rtf']} | peak_vram={metrics['max_allocated_mib']} MiB -> {wav_path.name}"
            )

        summary_path = out_dir / "test_svara_results.json"
        summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved summary to {summary_path}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
