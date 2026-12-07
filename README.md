# StableAudioKit

One Swift API for **text-to-audio** — sound effects and music — across tiers: **on-device** (Stable Audio 3 via MLX) or **cloud** (ElevenLabs / Stability). Program against one protocol; the model and the tier become a swappable choice, not a rewrite.

For macOS and iOS. Same shape as [LLMKit](https://github.com/arraypress/swift-llm) and the TTS library — a model registry + engines behind one protocol.

**Version 2.1.0.** On-device generation is now Stability AI's own MLX
inference for Stable Audio 3, ported from Python to Swift and running their
published `.npz` weights directly — no conversion, no Python, no Core AI.

## Engines

| Engine | Tier | What it is |
|---|---|---|
| **`MLXEngine`** | on-device | Stable Audio 3 (small-sfx, small-music, medium) through MLX on Apple Silicon: a faithful port of Stability's `sa3_mlx.py` — T5Gemma → DiT under the ping-pong sampler → SAME decoder. Text-to-audio, audio-to-audio, inpainting, guidance with a negative prompt. |
| **`RemoteEngine`** | cloud | any HTTP text-to-audio endpoint — **ElevenLabs Sound Effects/Music**, Stability API, or your own proxy |

## Products

| Product | Contents |
|---|---|
| `StableAudioKit` | Core, no dependencies: model registry (`StableAudioModel`, with each model's `MLXFiles`), `GenerationOptions`, `GeneratedAudio` (WAV + post-processing), `ClipPlan`, `RemoteEngine`, the `AudioGenEngine` protocol |
| `StableAudioKitMLX` | `MLXEngine`, `StableAudio3Pipeline` (stage by stage, with an observer), `T5GemmaEncoder`, `SentencePieceTokenizer`, `NPZArchive`. Depends on mlx-swift 0.33 only |

## Models and weights

All weights come from one public repository, [`stabilityai/stable-audio-3-optimized`](https://huggingface.co/stabilityai/stable-audio-3-optimized), folder `MLX/` (Stability AI Community License + Gemma Terms). `StableAudioModel.mlxFiles` names them: `required` for text-to-audio, `all` adds the encoder for audio input.

| Model | Kind | Max | Files (text-to-audio) | + audio input | Download |
|---|---|---|---|---|---|
| `.sa3Medium` | general | 380 s | `t5gemma_f16.npz`, `dit_medium_f16.npz`, `same_l_decoder_f32.npz` | `same_l_encoder_f32.npz` | 5.2 GB (+1.7) |
| `.sa3SmallSFX` ⭐ | SFX | 120 s | `t5gemma_f16.npz`, `dit_sm-sfx_f16.npz`, `same_s_decoder_f32.npz` | `same_s_encoder_f32.npz` | 1.7 GB (+0.2) |
| `.sa3SmallMusic` | music | 120 s | `t5gemma_f16.npz`, `dit_sm-music_f16.npz`, `same_s_decoder_f32.npz` | `same_s_encoder_f32.npz` | 1.7 GB (+0.2) |
| `.legacyOpenSmall`, `.legacyOpen1_0` | general | 12 s / 47 s | — (cloud/reference only) | | |

`.all` = `[.sa3SmallSFX, .sa3SmallMusic, .sa3Medium]`. The text encoder is shared.

**Precisions** — as Stability's runner: the transformer in fp16 (default) or
fp32 (`precision: .float32`, cast from the fp16 file at load), the codec in
fp32, T5Gemma in fp16.

## Usage

```swift
import StableAudioKit
import StableAudioKitMLX

// A folder holding the model's MLXFiles (e.g. a Hugging Face snapshot's MLX/).
let engine = try MLXEngine(model: .sa3Medium, folder: mlxFolder)   // precision: .float16, keepLoaded: false

let audio = try await engine.generate(
    prompt: "loud rain on a tin roof",
    options: GenerationOptions(seconds: 10, seed: 3))
try audio.wavData().write(to: url)   // 32-bit float WAV; .pcm24 / .pcm16 on request
```

Nothing loads in `init` beyond checking the files are there. Each clip loads
each net for its stage and lets it go before the next, as Stability's runner
does, so only one is resident at a time; `keepLoaded: true` keeps them all for
faster batches at more memory.

**Modes** (`GenerationOptions.mode` reports which):

```swift
// Text-to-audio, with guidance and a negative prompt (the transformer then
// runs on a batch of two each step). cfgScale 1 = no guidance (the default).
GenerationOptions(seconds: 8, cfgScale: 3, apg: 1, negativePrompt: "music, speech")

// Audio-to-audio: start from a clip (44.1 kHz, mono or stereo) mixed with
// noise at initNoiseLevel (σmax, 0.01…1; lower keeps more of the clip).
GenerationOptions(seconds: 10, initAudio: clip, initNoiseLevel: 0.7)

// Inpainting: regenerate 3–6 s of the clip, keep the rest.
GenerationOptions(seconds: 10, initAudio: clip, inpaintRange: 3 ..< 6)
```

Audio input needs the model's encoder file. `steps` defaults to 8; `apg`
(adaptive projected guidance, 0…1) applies only with `cfgScale > 1`.

**Seeds:** the same prompt, options and seed give identical audio — and the
same audio as Stability's Python runner (same MLX RNG: noise from
`key(seed)`, the sampler's from `key(seed + 1)`). With no seed the engine
draws a random one in `GenerationOptions.seedRange` (0–4294967295) and
reports it on the result:

```swift
let audio = try await engine.generate(prompt: "loud metallic clang", options: .init(seconds: 3))
print(audio.seed!)   // pass it back as GenerationOptions(seed:) to repeat it
```

**Length:** the clip is generated at the length the model is told, then cut
to the seconds asked for. Medium is told exactly the seconds asked for. The
small models come back as full-scale noise at some lengths, whatever the
prompt or seed: 0.2–1.3 s, 1.6–1.8, 2.2, 2.8, 3.8, 4.6–4.8 and 7.2 among the
lengths scanned, and Stability's runner does the same. Whole seconds from 8
up all came back clean, so the small models are told a whole number of
seconds, at least 8 (`MLXEngine.toldSeconds`). As a last guard, a take that
comes back mostly full-scale (`MLXEngine.isBroken`) is made once more, told a
second longer; `engine.lastRun` reports what was told and whether it was
retried. (1.x generated at least 23.8 s plus 3 s of margin.)

**Loops:**
```swift
// Texture loop (rain, wind, fire, drones) — equal-power tail→head crossfade
GenerationOptions(seconds: 8, loop: true)

// Musical loop — cropped to a whole number of bars at the given tempo,
// so the loop point lands on a downbeat (de-click crossfade only)
GenerationOptions(seconds: 6, loop: true, loopBPM: 138)
```

**Stage by stage:** `StableAudio3Pipeline.render(_:observer:)` returns planar
stereo and reports every stage (`tokens`, `t5`, `cross_attn`, `global_cond`,
`noise`, `step_N`, `latents`, `patches`, `audio`, `timing:<stage>`).

**Cloud (ElevenLabs):**
```swift
let gen = StableAudio(RemoteEngine(.elevenLabsSoundEffects(apiKey: key)))
let mp3 = try await (gen.engine as! RemoteEngine)
    .generateFile(prompt: "thunder rolling over a city", options: .init(seconds: 8))
try mp3.write(to: url)
```

## Shipping a binary: MLX's Metal library

A plain `swift build` puts `mlx-swift_Cmlx.bundle` (holding
`Contents/Resources/default.metallib`) beside each binary, and MLX loads it
from there. Ship the binary together with that bundle. No Xcode and no Python
`mlx.metallib` needed.

## Parity with Stability's Python runner

Same prompt, seed, steps and length through `sa3_mlx.py` (mlx 0.32.5) and
`sa3-mlx` (mlx-swift 0.33.0 = MLX 0.32.4), every stage dumped and compared
(max |Δ|, and SNR with Python as the signal). The RNG is MLX's in both, so the
initial noise is generated, not injected. M3 Max, 2026-12-07.

| Stage | medium fp16 | medium fp32 | small-sfx |
|---|---|---|---|
| Token ids (+ 21-prompt tokenizer check) | identical | identical | identical |
| T5Gemma output | identical | identical | identical |
| Cross-attention / global conditioning | identical | identical | identical |
| Initial noise | identical | 3.0e-8 · 186 dB | identical |
| Latent after step 1 | 2.4e-7 · 154 dB | 2.4e-7 · 153 dB | 2.4e-7 · 150 dB |
| Latent after step 4 | 1.1e-6 · 135 dB | 8.3e-7 · 136 dB | 2.2e-6 · 129 dB |
| Latent after step 8 (final) | 1.0e-5 · 114 dB | 1.2e-5 · 114 dB | 1.9e-5 · 113 dB |
| Audio | 1.2e-5 · 98.8 dB | 1.3e-5 · 98.9 dB | 8.6e-5 · 83.5 dB |

| Mode (medium fp16 unless noted) | Final latent | Audio |
|---|---|---|
| Audio-to-audio, init noise 0.7 (encoder output: 5.9e-5 · 109 dB) | 8.8e-6 · 114.5 dB | 1.2e-5 · 102.3 dB |
| Inpainting 3–6 s of a 10 s clip | 9.8e-4 · 85.8 dB | 2.8e-4 · 79.4 dB |
| CFG 3, no negative prompt, 7 s | 1.4e-2 · 60.0 dB | 1.1e-2 · 49.5 dB |
| small-sfx, CFG 4 + negative prompt, APG 0.5, 12 steps | 5.6e-2 · 56.0 dB | 2.5 · 12.7 dB |

Every op was compared on its own: all are bit-identical to pip MLX except
`fast.rope`, which differs in the last bit (≤ 4.8e-7 on unit inputs) —
most likely the Metal library's build flags (pip MLX compiles its kernels
with `-fno-fast-math`; SwiftPM compiles mlx-swift's with Metal's defaults).
That last bit is the whole difference. Python run against itself with a
last-bit-different RoPE moves exactly as far: SAME-S decoder 83.2 dB (Swift
83.0 dB on the same latents), inpainting 81.4 dB final latent / 79.5 dB
audio, CFG 3 60.7 dB / 50.2 dB, CFG 4 + negative 56.7 dB / 15.1 dB. Strong
guidance amplifies rounding step by step, and CFG 4 drives small-sfx to
audio peaks of 10 (far out of range), where the decoder is chaotic: there Python differs
from itself as much as from Swift.

## Speed and memory

Whole process, one clip, `/usr/bin/time -l` (wall time and peak memory
footprint), "rain on a tin roof", seed 3, 8 steps, transformer fp16. Python
and Swift alternated, three warm runs each, one job at a time; median (fastest
in brackets). M3 Max 36 GB, 2026-12-07 — other work was using the GPU, so
absolute times are high (a quiet machine does medium 10 s in 2.2–2.5 s
either way); compare the columns.

| | Python wall | Swift wall | Python peak | Swift peak |
|---|---|---|---|---|
| medium, 10 s | 6.53 s (5.75) | 5.85 s (5.64) | 4.39 GB | 4.25 GB |
| medium, 30 s | 11.60 s (8.60) | 9.02 s (8.55) | 4.34 GB | 4.20 GB |
| medium, 60 s | 12.31 s (12.24) | 12.49 s (12.42) | 5.30 GB | 4.94 GB |
| medium, 120 s | 25.30 s (23.62) | 26.70 s (24.27) | 6.61 GB | 6.23 GB |
| small-sfx, 10 s | 1.88 s (1.87) | 1.86 s (1.81) | 1.99 GB | 1.94 GB |
| medium fp32, 10 s | 3.35–3.46 s | 3.33–3.42 s | 6.65 GB | 6.12 GB |

The GPU work is the same graph, so MLX's own peak is identical (3.89 GB for
medium 10 s in both); Swift's process is ~0.1–0.5 GB lighter than Python's.
`keepLoaded: true` takes small-sfx 10 s from ~1.1 s to ~0.8 s per clip after
the first, at 2.4 GB.

## `sa3-mlx` (driver)

```bash
swift build -c release --product sa3-mlx
sa3-mlx generate --model medium|sm-sfx|sm-music --prompt "…" --seconds 10 --seed 3 \
        [--steps 8] [--cfg 1] [--apg 1] [--negative "…"] [--precision fp16|fp32] \
        [--init-audio in.wav] [--init-noise-level 1] [--inpaint 3,6] \
        [--noise noise.npy] [--dump DIR] [--keep-loaded] [--repeat N] [--out out.wav]
sa3-mlx tokenize "prompt" …           # token ids as JSON
```
`--folder` defaults to `$SA3_MLX_FOLDER`, then the Hugging Face cache. `--dump`
writes every stage as `.npy`; `--out` writes 16-bit WAV exactly as Stability's
`save_wav` (no fades).

## Requirements
- macOS 26+ / iOS 26+ on Apple Silicon · Swift 6.2+
- `MLXEngine`: the model's files from `stabilityai/stable-audio-3-optimized/MLX` (Stability AI Community License + Gemma Terms).
- `RemoteEngine`: a provider API key.

## Testing
```bash
swift test
```
Tests needing the weights (in `$SA3_MLX_FOLDER` if set, else the Hugging Face
cache) or MLX's Metal library skip without them.

## License
MIT — see LICENSE. `StableAudioKitMLX` ports Stability AI's MIT-licensed MLX runner; its notice is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights carry their own licenses.

## Author
Created by David Sherlock ([ArrayPress](https://github.com/arraypress)) in 2026.
