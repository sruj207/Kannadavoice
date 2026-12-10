# Evaluation (`docs/evaluation.md`)

## Objective Signal Metrics (`outputs/evaluation/evaluation_report.md`)

All 5 baseline WAV files generated in Phase 3 (`Kannada (Female)` sentences 1–4 + `Kannada (Male)` greeting) passed objective signal checks:
* **Sample Rate:** `24000 Hz`
* **Clipped Samples:** `0` across all 5 files
* **Click Spikes:** `0` across all 5 files
* **Peak VRAM:** `6,521.5 – 6,610.4 MiB` (~6.4 GiB) in `bfloat16`
* **Generation Speed (warmed up):** `RTF ~1.71` (`8.32s` for `4.86s` audio; `13.05s` for `7.60s` audio)

## Subjective Kannada Quality

Human listening is required to judge pronunciation of *ottaksharas*, retroflexes (`ಟ, ಣ, ಳ`), vowel lengths, and naturalness. If the preset voices are not satisfactory for your target voiceover style, proceed to Phase 9 (voice cloning / LoRA evaluation).
