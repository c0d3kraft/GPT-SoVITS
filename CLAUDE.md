# CLAUDE.md

Notes for Claude when working in this repo. Concise — these supplement SETUP.md.

## What this repo is

`c0d3kraft/` fork of `RVC-Boss/GPT-SoVITS`, pinned to tag `20250606v2pro`. The `codehall` branch carries minimal patches so the project runs in a Python 3.10 venv (no conda) and uses v2Pro / v4 weights by default.

This service exists to provide a TTS HTTP API on port 9880 for the sibling repo at `/home/avneesh/projects/LiveTalking` (which calls it when started with `--tts gpt-sovits`).

## Environment constraints

- **Python 3.10 only.** Numpy is pinned `<2.0` here. LiveTalking runs on 3.12 with numpy 2.x — a single venv for both is NOT viable. Keep the venvs separate.
- **torch 2.11.0+cu128.** Blackwell GPU (sm_120) — same pin as LiveTalking. Don't downgrade to cu124.
- **No system CUDA toolkit.** The wheels bundle everything needed.
- **No conda anywhere.** `install.sh` was patched in the `codehall` branch to drop the conda guard at the top and turn every `conda install` line into a no-op. Don't re-introduce conda paths if you re-base.
- **`torchcodec` must be pip-installed manually** after `install.sh` runs. `torchaudio` 2.11 removed its built-in audio loader and now requires torchcodec; the `20250606v2pro` install.sh predates this change. Symptom if missing: every `/tts` request fails with `TorchCodec is required for load_with_torchcodec`.

## Default config

`GPT_SoVITS/configs/tts_infer.yaml` was edited on the `codehall` branch so the `custom:` block points at v4 weights instead of v2:

```yaml
t2s_weights_path: GPT_SoVITS/pretrained_models/s1v3.ckpt
vits_weights_path: GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth
```

v4 sounds noticeably more natural for English than the shipped v2 default. v2Pro / v2ProPlus entries were also added for completeness but aren't used by LiveTalking.

## Running

```bash
.venv/bin/python api_v2.py -a 0.0.0.0 -p 9880 \
  -c GPT_SoVITS/configs/tts_infer.yaml
```

- Listens on TCP 9880.
- First synth: ~5–8 s including warm-up.
- Subsequent: 2–5 s for short sentences.
- ~2 GB VRAM resident, +1 GB during synth.

## API contract LiveTalking uses

`LiveTalking/tts/sovits.py` sends:

```
POST /tts
{
  "text":             "what to synthesize",
  "text_lang":        "en",
  "ref_audio_path":   "/abs/path/to/ref.wav",
  "prompt_text":      "exact transcript of ref.wav",
  "prompt_lang":      "en",
  "media_type":       "ogg",
  "streaming_mode":   true
}
```

- `ref_audio_path` is read on THIS process's filesystem. Co-locate with LiveTalking, or share `/home/avneesh/voice-refs/` over NFS.
- Reference clips must be 3–10 s mono. 400 outside that window.
- Transcript / clip mismatch → bad cloning, not an error.

## Common gotchas

1. **`language="zh"` in upstream `LiveTalking/tts/sovits.py`.** That's been changed to `"en"` on the codehall branch. If a future re-base reintroduces `zh`, English text gets routed through Chinese G2P and the output sounds heavily Chinese-accented even with an English reference clip.

2. **HF endpoint blocking.** `install.sh --source HF` downloads ~3 GB from HuggingFace. If access is restricted, `export HF_ENDPOINT=https://hf-mirror.com` before running install.sh.

3. **`pyopenjtalk` builds from source via cmake** when no wheel is available. `cmake` must be installed (`apt install cmake`).

4. **`onnxruntime-gpu` vs `onnxruntime`.** pip warns about a faster-whisper conflict here — harmless, same import name, GPU build is what's used.

5. **GPU contention with LiveTalking on a single card.** Sovits + musetalk together on a 16 GB card is OK (~5 GB combined resident), but TTS synth competes with musetalk's UNet for SMs, causing audible audio choppiness. Mitigations on the LiveTalking side: switch to `--tts edgetts` (cloud, no GPU), or run sovits on a separate GPU/host.

## Branch / fork conventions

- Working branch: `codehall`. Remote: `git@github.com:c0d3kraft/GPT-SoVITS.git`.
- Upstream is also configured: `https://github.com/RVC-Boss/GPT-SoVITS.git`. Use `git fetch upstream` if you ever need to pull tags.
- Local-only git identity: `avneesh@codehall.in` / `Avneesh Jain`.
