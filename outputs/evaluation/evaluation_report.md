# Kannada Audio Evaluation Report

## Objective Signal Metrics (Measured)

| File | SR (Hz) | Duration (s) | Peak (dBFS) | RMS (dBFS) | Clipped | Silence Ratio | Lead/Trail Silence (s) | Click Spikes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01_greeting_kannada_female.wav | 24000 | 5.12 | -17.23 | -30.39 | 0 | 0.518 | 0.58 / 0.314 | 0 |
| 02_intro_kannada_female.wav | 24000 | 7.595 | -17.56 | -31.56 | 0 | 0.563 | 1.017 / 0.191 | 0 |
| 03_project_kannada_female.wav | 24000 | 7.68 | -15.89 | -30.92 | 0 | 0.525 | 0.854 / 0.401 | 0 |
| 04_welcome_kannada_female.wav | 24000 | 4.864 | -16.11 | -32.49 | 0 | 0.682 | 0.574 / 0.537 | 0 |
| custom_kannada_male.wav | 24000 | 4.693 | -1.78 | -17.24 | 0 | 0.318 | 0.264 / 0.273 | 0 |

## Subjective Kannada Speech Quality (Requires Human Listening)

Objective signal metrics cannot verify linguistic naturalness. Listen to each WAV in `outputs/audio/` and score:
- [ ] **Kannada pronunciation:** Vowel lengths, retroflex consonants (`ಟ, ಣ, ಳ`), and *ottaksharas* (`ಕ್ಷ, ಜ್ಞ`).
- [ ] **Word clarity:** No slurred or dropped syllables.
- [ ] **Sentence flow & pauses:** Natural comma/period phrasing.
- [ ] **Naturalness:** Human cadence vs. robotic/AI artifacts.
