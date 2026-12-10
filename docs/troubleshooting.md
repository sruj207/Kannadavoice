# Troubleshooting (`docs/troubleshooting.md`)

## Common Issues

1. **Out of Memory (CUDA OOM):**
   * Check `nvidia-smi` before launching. Production workloads may occupy GPU VRAM.
   * Try `--dtype float16` or close unused sessions.
2. **Custom Nodes Not Showing in ComfyUI:**
   * Verify `ComfyUI\custom_nodes\ComfyUI-SvaraTTS` links/points to `custom_nodes\ComfyUI-SvaraTTS`.
   * Check `ComfyUI` startup console for import errors.
3. **Python 3.14 Used by Mistake:**
   * Always run via `F:\AI\Projects\Srujan\kannadavoice\.venv\Scripts\python.exe` (Python `3.11.6`), not global `python`.
4. **Slow First Generation:**
   * The first utterance incurs CUDA kernel/cache warmup (~24–25s); subsequent utterances run faster (`RTF ~1.71`).
5. **Stopping Only This Project:**
   * Run `scripts\stop_tts.ps1`—it filters processes by `F:\AI\Projects\Srujan\kannadavoice` in the command line.
