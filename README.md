# Introduction
This is a simple matrix bot that transcribes your voice to text message using faster-whisper, a reimplementation of OpenAI's Whisper model using CTranslate2.

## Feature

1. Liberate your hands: support automatically speech to text transcribtion
2. Support E2EE Room
3. Self host your service without privacy problem

## STT backend

The bot supports two STT backends:

- `faster-whisper` (default in code): better for multilingual and mixed Chinese/English speech.
- `funasr`: recommended to try for Mandarin-heavy speech, especially with `iic/SenseVoiceSmall`.

To try FunASR, set these in `config.json`:

```json
{
    "stt_backend": "funasr",
    "funasr_model": "iic/SenseVoiceSmall",
    "funasr_language": "auto",
    "funasr_use_itn": true,
    "funasr_ncpu": 0,
    "cpu_threads": 0
}
```

`funasr_ncpu` and `cpu_threads` control CPU parallelism. `0` means the bot automatically uses about 90% of detected logical CPU cores. Set them explicitly to override, for example `funasr_ncpu: 8`.

Or use environment variables:

```sh
STT_BACKEND="funasr"
FUNASR_MODEL="iic/SenseVoiceSmall"
FUNASR_LANGUAGE="auto"
FUNASR_USE_ITN="true"
FUNASR_NCPU="0"
CPU_THREADS="0"
```

For SenseVoice, `funasr_language` accepts `auto`, `zn`, `en`, `yue`, `ja`, `ko` and `nospeech`. Use `auto` for mixed Chinese/English voice messages.

FunASR requires PyTorch and ModelScope model downloads, so the Docker image will be much larger than the Whisper-only setup. All transcription results are converted to Simplified Chinese before being sent back to Matrix.

### Larger FunASR models

`funasr_model` is not limited to `iic/SenseVoiceSmall`. The bot detects SenseVoice by the model name: SenseVoice keeps the `language` / `use_itn` arguments and `rich_transcription_postprocess`; other models use plain `generate(input=...)` and concatenate all returned segments.

Example with Paraformer-large, VAD and punctuation:

```json
{
    "stt_backend": "funasr",
    "funasr_model": "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "funasr_vad_model": "fsmn-vad",
    "funasr_punc_model": "ct-punc",
    "funasr_device": "cpu",
    "funasr_ncpu": 0
}
```

Equivalent environment variables are `FUNASR_MODEL`, `FUNASR_VAD_MODEL` and `FUNASR_PUNC_MODEL`. Extra models are downloaded at the next container startup into `./models`. CPU is only used when a voice message is being transcribed.

## Docker image build

The published image (`ghcr.io/kokona-shiki/matrix-stt-bot:latest`) is built for `linux/amd64` only and uses **CPU-only PyTorch** by default. This keeps the GitHub Actions build time and image size low.

Model files are **not** baked into the image. They are downloaded when the container starts, into `/app/models`, which is mounted from `./models` on the host. Recreating the container reuses that cache; delete `./models/models--iic--SenseVoiceSmall` to force a fresh download.

### GPU build (optional)

`Dockerfile` contains both install blocks. CPU is active by default; the GPU block is commented out:

```dockerfile
# CPU (default)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --user torch torchaudio \
        --index-url https://download.pytorch.org/whl/cpu

# GPU (commented out)
# RUN --mount=type=cache,target=/root/.cache/pip \
#     pip install --user torch torchaudio \
#         --index-url https://download.pytorch.org/whl/cu121
```

A separate final step runs `pip install --user --ignore-installed packaging more_itertools` after both blocks. This is needed because the global `setuptools` / `wheel` install already satisfies `packaging`, so a plain `pip install --user -r requirements.txt` would skip it and the final image would be missing it.

To build with CUDA wheels, comment out the CPU `RUN` and uncomment the GPU one, then build locally (the GHCR workflow stays CPU-only). Also set `device: cuda` and `funasr_device: cuda:0` in `config.json`, and run the container with `--gpus all`. Adjust `cu121` to match your NVIDIA driver if needed.

## Installation and Setup

1. Edit `config.json` or `.env` with proper values
2. Edit `compose.yaml`
3. Launch the container

Here is a guide to make bot works on E2E encrypted room.

For explainations and complete parameter list see: https://github.com/hibobmaster/matrix-stt-bot/wiki

1. Create `config.json`

Tips: set a non-exist `room_id` at the first time to prevent bot handling historical message which may mess your room up.
```json
{
    "homeserver": "https://matrix.org",
    "user_id": "@xxxx:matrix.org",
    "password": "xxxxxxxxxx",
    "device_id": "GMIAZSVFF",
    "room_id": "!xxxxxxxx:xxx.xxx.xxx",
    "model_size": "base",
    "import_keys_path": "element-keys.txt",
    "import_keys_password": "xxxxxxxxxxxx"
}
```
2. Create `compose.yaml`

```yaml
services:
  app:
    image: ghcr.io/kokona-shiki/matrix-stt-bot:latest
    container_name: matrix-stt-bot
    restart: always
    # build:
    #   context: .
    #   dockerfile: ./Dockerfile
    # env_file:
    #   - .env
    volumes:
      # use env file or config.json
      - ./config.json:/app/config.json
      # use touch to create an empty file stt_db, for persist database only
      - ./stt_db:/app/db
      # import_keys path
      - ./element-keys.txt:/app/element-keys.txt
      # store Whisper / FunASR model caches downloaded at startup
      - ./models:/app/models
    networks:
      - matrix_network

networks:
  matrix_network:
```
Get your E2E room keys here:
![e2e-room-keys](https://i.imgur.com/WTKlXob.jpg)
Notice: If you deploy [matrix_chatgpt_bot](https://github.com/hibobmaster/matrix_chatgpt_bot) along with this project, remember do not use the same database name.

3. Launch for the first time
```sh
docker compose up
```
You will get notice: `INFO - start import_keys process`

After `INFO - import_keys success, please remove import_keys configuration!!!`

Wait a second, to see if `stt_db` has finished syncing_progress (The space occupied is about 100kb and above?)

Then `Ctrl+C` stop the container

4. Edit `config.json` again

Remove `import_keys_path` and `import_keys_password` options

Set a correct `room_id` or remove it if you hope the bot to work in the rooms it is in.

Tips: if bot exits because `RuntimeError: Unable to open file 'model.bin' in model`, try `rm -r models` then relaunch the container.

5. Finally

Launch the container
```sh
docker compose up -d
```

## Demo
![demo1](https://i.imgur.com/vntImys.png)
![demo2](https://i.imgur.com/VkOOVZA.png)

## Thanks
1. https://github.com/guillaumekln/faster-whisper
2. https://github.com/poljar/matrix-nio
3. https://github.com/8go/matrix-commander
<a href="https://jb.gg/OpenSourceSupport" target="_blank">
<img src="https://resources.jetbrains.com/storage/products/company/brand/logos/jb_beam.png" alt="JetBrains Logo (Main) logo." width="200" height="200">
</a>
