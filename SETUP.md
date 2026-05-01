# GPT-SoVITS — local setup notes (and integration with LiveTalking)

Setup done on 2026-04-30, tag `20250606v2pro`, using a Python 3.10 venv (not conda).
This document is a reproducible record of what was actually installed on this host
and the small patches needed to wire it up to LiveTalking for voice cloning.

## Architecture overview

```
Browser (WebRTC client)
        |
        v
LiveTalking app.py (port 9010)        --- inference: wav2lip, frames over WebRTC
        |
        | (HTTP POST /tts, JSON body: text + ref_audio_path + prompt_text)
        v
GPT-SoVITS api_v2.py (port 9880)      --- inference: GPT + VITS (v4), mel + BigVGAN
        |
        v
Returns synthesized waveform (audio over HTTP), LiveTalking feeds it through
the wav2lip pipeline so the avatar's lips match what GPT-SoVITS just said.
```

Two separate Python venvs run on the host:

| Service        | Path                                   | Python | Torch         | Port |
|----------------|----------------------------------------|--------|---------------|------|
| LiveTalking    | `/home/avneesh/projects/LiveTalking`   | 3.12   | 2.11.0+cu128  | 9010 |
| GPT-SoVITS     | `/home/avneesh/projects/GPT-SoVITS`    | 3.10   | 2.11.0+cu128  | 9880 |

Two venvs are required because GPT-SoVITS pins `numpy<2.0` and is only
tested on Python 3.9–3.11, while LiveTalking is happy on 3.12 with numpy 2.x.
A single venv is *not* viable.

## Why this differs from the upstream README

Upstream installs with conda and runs `bash install.sh --device CU128 --source HF`,
which hard-requires a conda binary at the top of the script. We don't use conda
on this host. Two minimal patches make `install.sh` work in a venv:

1. The `command -v conda &>/dev/null` guard at the top of `install.sh` was
   replaced with `: # no-op` — it's only there to gate the conda usage below.
2. Every `conda install …` line in `install.sh` was replaced with an
   `echo "(skipped) …"` no-op. Those lines install `gcc`, `ffmpeg`, `cmake`,
   `make`, `unzip` — all of which we already have via apt on this host
   (or installed manually, see step 1 of "Setup steps" below).

The actual pip install + model download in `install.sh` runs verbatim against
the active venv's pip and works fine.

## Setup steps

### 1. System packages

```bash
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3.10-dev cmake
# ffmpeg, build-essential, unzip, wget were already installed for LiveTalking.
```

`cmake` is the only one not pulled in by anything else on a base install —
`pyopenjtalk` builds from source via cmake when no wheel is available for
your Python version.

### 2. Clone and check out the tested release

```bash
cd /home/avneesh/projects
git clone https://github.com/RVC-Boss/GPT-SoVITS.git
cd GPT-SoVITS
git checkout 20250606v2pro
```

### 3. Create the Python 3.10 venv

```bash
python3.10 -m venv .venv
.venv/bin/pip install --upgrade pip wheel setuptools
```

### 4. Patch install.sh (one-time)

```bash
# Remove the conda guard at the top of install.sh
# Replace `if ! command -v conda &>/dev/null; then ... fi` with `:`
# Replace every `conda install …` line with `echo "(skipped) …"`
# (See the "Why this differs from the upstream README" section above.)
```

The patch was applied directly via `Edit` in this session; if you re-clone,
re-apply the same four edits.

### 5. Run the patched installer

```bash
source .venv/bin/activate
bash install.sh --device CU128 --source HF
```

This step:

- Downloads `pretrained_models.zip` (~2 GB) and `G2PWModel.zip` (~600 MB)
  from HuggingFace.
- Installs `torch 2.11.0+cu128` + cu128 NVIDIA libraries (~3 GB).
- Installs `extra-req.txt` with `--no-deps` (faster-whisper).
- Installs `requirements.txt` (transformers, fastapi, librosa, pyopenjtalk,
  jieba, opencc, funasr, etc.).
- Downloads NLTK data into the venv prefix.
- Downloads the open_jtalk dictionary into pyopenjtalk's install dir.

End state on disk:

```
GPT_SoVITS/pretrained_models/
    chinese-hubert-base/        # HuBERT for content features
    chinese-roberta-wwm-ext-large/   # BERT for prosody
    gsv-v2final-pretrained/     # v2 weights
    gsv-v4-pretrained/s2Gv4.pth # v4 VITS weights (used here)
    s1v3.ckpt                   # v3/v4 GPT weights (used here)
    s2Gv3.pth                   # v3 VITS weights
    v2Pro/                      # v2Pro/v2ProPlus weights
GPT_SoVITS/text/G2PWModel/      # Chinese G2P (also used as a fallback router)
```

### 6. Install torchcodec (post-install fix)

`torchaudio 2.11` removed its built-in audio loader and now requires `torchcodec`
to read wav files. The install.sh from the `20250606v2pro` tag predates this
change, so torchcodec is missing from the requirements. Install manually:

```bash
.venv/bin/pip install torchcodec
```

Without this, every `/tts` request fails with
`"TorchCodec is required for load_with_torchcodec"`.

### 7. Use v4 weights instead of v2 (quality fix)

The shipped `tts_infer.yaml` defaults to **v2** weights, which sound noticeably
less natural for English than v4. Edit the `custom:` block at the top of the
config to point at v4 weights:

```yaml
custom:
  bert_base_path: GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large
  cnhuhbert_base_path: GPT_SoVITS/pretrained_models/chinese-hubert-base
  device: cuda
  is_half: true
  t2s_weights_path: GPT_SoVITS/pretrained_models/s1v3.ckpt
  version: v4
  vits_weights_path: GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth
```

(api_v2 may rewrite the `version` field on startup; the loaded weights are
what matter, and `s1v3.ckpt + s2Gv4.pth + BigVGAN vocoder` is the v4 set.)

### 8. LiveTalking-side patch (one line)

LiveTalking's `tts/sovits.py:24` hard-codes `language="zh"` in the request to
GPT-SoVITS. That tells the TTS server to run Chinese G2P over English text and
the Chinese reference path over an English reference clip — output sounds
heavily Chinese-accented. Change to:

```python
language="en",
```

If you ever need multilingual, make this a CLI flag instead.

## Running

### Start the TTS server

```bash
cd /home/avneesh/projects/GPT-SoVITS
.venv/bin/python api_v2.py -a 0.0.0.0 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml
```

Listens on TCP 9880. First request is slow (~5–8 s, includes warm-up);
subsequent requests are 2–5 s for short sentences. Loaded models occupy
~2 GB VRAM (fp16).

API contract LiveTalking uses (see `tts/sovits.py`):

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

`ref_audio_path` is read by the GPT-SoVITS process, so the path must be
readable on the server's filesystem. With both servers on this host, any
local path works.

### Start LiveTalking against the TTS server

```bash
cd /home/avneesh/projects/LiveTalking
.venv/bin/python app.py \
  --transport webrtc \
  --model wav2lip \
  --avatar_id avneesh_avatar \
  --listenport 9010 \
  --tts gpt-sovits \
  --REF_FILE /home/avneesh/voice-refs/<voice>/ref.wav \
  --REF_TEXT "$(cat /home/avneesh/voice-refs/<voice>/ref.txt)" \
  --TTS_SERVER http://127.0.0.1:9880
```

Open `http://<host-lan-ip>:9010/dashboard.html` in a browser on the same LAN.

## Reference voices

Reference clips and matching transcripts live under `/home/avneesh/voice-refs/`,
one folder per voice:

```
/home/avneesh/voice-refs/<name>/
    ref.wav    # mono, 16-bit PCM, between 3 and 10 seconds
    ref.txt    # exact transcript of ref.wav, one line
```

GPT-SoVITS rejects refs outside the 3–10 s window with HTTP 400.
Mismatch between transcript and audio degrades cloning quality.
Transcripts in this layout were auto-generated with `faster-whisper base.en`
from inside the GPT-SoVITS venv — accurate enough for cloning use.

To switch voices, restart LiveTalking with a different `--REF_FILE` /
`--REF_TEXT`. The TTS server itself does *not* need restarting; the
reference is sent fresh on every request.

## Operational notes

- **VRAM budget**: wav2lip ≈ 2–3 GB, GPT-SoVITS ≈ 2 GB resident + ~1 GB during
  synth, plus ~3 GB held by an unrelated python process on this host.
  Comfortably fits in the 16 GB of the RTX 5060 Ti.
- **First-sentence latency**: noticeably higher (~5–8 s) due to TTS warm-up.
  Subsequent sentences are usable in real time.
- **The TTS server can crash**: if `/tts` calls fail with HTTP 000 / connect
  refused, check `pgrep -af api_v2.py` and `ss -tlnp | grep 9880` and restart
  it. For production, wrap in a systemd unit with `Restart=always`.
- **`speed_factor`**: not currently sent by `tts/sovits.py`. Default is 1.0.
  Bump to ~1.15 in the request body if you want a more conversational pace
  without re-recording the reference.
- **`onnxruntime-gpu` vs `onnxruntime`**: pip warns about a faster-whisper
  conflict here; harmless — same import name, GPU build is in use.

## Common failure modes

| Symptom                                                | Cause                                    |
|--------------------------------------------------------|------------------------------------------|
| HTTP 400, "outside the 3-10 second range"              | Reference clip not in window — re-trim  |
| "TorchCodec is required for load_with_torchcodec"      | Step 6 not run — install torchcodec      |
| Voice sounds Chinese-accented on English text          | Step 8 not applied to LiveTalking        |
| Voice sounds robotic / less natural                    | Step 7 not applied (still on v2 weights) |
| Silent / missing audio in browser                      | TTS server not running on 9880           |
| `Face not detected` from genavatar.py                  | Source video has frames without a face   |
