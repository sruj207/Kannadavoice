# Architecture (`docs/architecture.md`)

## Pipeline Overview

1. **Text & Speaker Prompt Formatting (`scripts/svara_core.py`):**
   * Formats input using Kenpath's verified Svara-TTS v1 special tokens (`BOS_TOKEN=128000`, `START_OF_HUMAN=128259`, `AUDIO_TOKEN=156939`, `END_OF_HUMAN=128260`, `END_OF_TURN=128009`, `START_OF_AI=128261`, `START_OF_SPEECH=128257`).
   * Supports `Kannada (Female)` and `Kannada (Male)` speaker profiles plus inline emotion tags (`<clear>`, `<happy>`, `<sad>`, `<anger>`, `<fear>`).
   * Long paragraphs are split at sentence/clause boundaries (`chunk_kannada_text`) without breaking words.
2. **Autoregressive Token Generation:**
   * `kenpath/svara-tts-v1` (Llama-based 3.3B model, `bfloat16` on CUDA) generates discrete audio tokens starting at `128266` (`AUDIO_TOKENS_START`) until `END_OF_SPEECH` (`128258`).
3. **24 kHz Waveform Decoding:**
   * `hubertsiuzdak/snac_24khz` decodes 7-token-per-frame hierarchical RVQ codes (`[c0]`, `[c1, c4]`, `[c2, c3, c5, c6]`) into 24 kHz float32 waveforms.
4. **ComfyUI Integration (`custom_nodes/ComfyUI-SvaraTTS/`):**
   * `SvaraTTSLoader` → `SvaraTTSGenerate` → `PreviewAudio` / `SaveAudio` / `SvaraAudioExport`.
