# CLAUDE.md — swift-stable-audio

On-device text-to-audio (SFX + music) for macOS/iOS. Module: **StableAudioKit**. One API + a model registry + engines behind a protocol (same shape as swift-llm / swift-tts): **MLX** (`MLXEngine`, Stability's own MLX inference ported to Swift, on their published `.npz` weights — what sfx runs from 2.0.0) and cloud (`RemoteEngine`).

**2.0.0 dropped Core AI** (`StableAudioKitCoreAI`, `sa-coreai`), the old MLX port (`SADiT`/`SADecoder`/`SAT5Gemma`/`SAPipeline` on locally converted safetensors), `StableAudioKitGemma` (swift-transformers), `SATokenizer`, `StableAudioWeights`, the host `PingPongSampler`/`GaussianNoise`, the `sa-*` executables and `Tools/convert_stream.py`/`quantize.py`/`coreai_parity.py`. No compat aliases. The only dependency is mlx-swift.

## Build & test
```bash
swift build                                    # all targets
swift test                                     # offline tests; weights/metallib tests skip without them
swift build -c release --product sa3-mlx       # the driver: generate / tokenize / --dump stages
$(swift build -c release --show-bin-path)/sa3-mlx generate --model medium --prompt "…" --seconds 10 --seed 3 --out x.wav
```
Weights: `MLX/` of `stabilityai/stable-audio-3-optimized` (HF cache snapshot, or `--folder`, or `$SA3_MLX_FOLDER`).

## The MLX metallib
A plain `swift build` emits `mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib` beside each binary and MLX loads it from there — a release ships the binary plus that bundle. The bin path is `.build/out/Products/{Debug,Release}` on this toolchain; ask `swift build --show-bin-path` rather than writing it down.

## The port (StableAudioKitMLX)
Reference: Stability's `optimized/mlx/` (`scripts/sa3_mlx.py`, `models/defs/{t5gemma_mlx,dit_mlx,dit_mlx_medium,same_{s,l}_{en,de}coder,sa3_pipeline}.py`). Mirrored op for op, so it matches to float noise:
- Write non-exact scalar constants as `Float(...)` (Python rounds double → float → dtype; a Swift Double literal rounds once). `Float.pi` rounds the wrong way — use `piFloat`.
- Keep dtypes as Python's: zeros default float32, `t` is fp32 × fp16 → fp32, so much of the "fp16" DiT runs fp32 activations on fp16 weights.
- `silu` is MLXNN's compiled one; `gelu_approx` is a compiled replica of mlx 0.32.5's (clip ±10, stop-gradient).
- Tokenizer: own SentencePiece BPE (`SentencePieceTokenizer`) from `TOKENIZER_MODEL` in `t5gemma_f16.npz` — ids identical to `sentencepiece` on 21 prompts; no BOS/EOS, cut at 256, pad 0.
- Stability's semantics, not 1.x's: latent frames `ceil(s·44100/4096)`, the conditioner is told the requested seconds, no +3 s margin, no 256-frame floor. Noise `mx.random.normal(key(seed))`, sampler key `seed+1` split per step — same RNG as Python, so a seed gives Python's clip.
- Each stage loads its net and lets it go (`Memory.clearCache()`) unless `keepLoaded` — so peak memory is Python's.
- The only op that differs from pip MLX is `fast.rope` in its last bit (all others bit-identical, checked one by one). Probably the metallib's build flags (pip builds kernels `-fno-fast-math`; SwiftPM uses Metal's defaults). Python with a last-bit-different RoPE diverges from itself exactly as much as Swift does — float noise, not a port error. CFG runs (cfg ≥ 3) amplify it most.

- Short clips on the small models blow up (latents ~600 at 0.4–1.3 s, ~8 at 10 s) in Stability's runner too — 1.x's ≥23.8 s window hid it.
- Tensors load with `pread` into anonymous memory (`NPZArchive`): page-faulting an mmap was several times slower when the file had left the page cache (dit_load 2.5–4 s vs 0.4 s), and reading into malloc'd `Data` left ~4 GB in malloc's cache, doubling the footprint.

## ⚠️ Memory
Peak footprint, one clip (2026-12-07, same as Stability's runner or a little under): medium 10 s 4.25 GB, 30 s 4.20, 60 s 4.94, 120 s 6.23; medium fp32 10 s 6.12; small-sfx 10 s 1.94. `ps` RSS is useless (MLX GPU buffers don't count) — measure with `/usr/bin/time -l` "peak memory footprint". Run generation strictly one at a time.

## ⚠️ Never put irreplaceable artifacts in the scratchpad
Session scratchpads under `/private/tmp/claude-501/` are wiped on reboot (a crash on 2026-07-25 destroyed a venv and reference ports). Keep durable work in this repo.

## ⭐ SA3 prompting rules (learned the hard way)

1. **Never use words describing quietness.** "faint", "quietly", "soft hum" produce files at −40 to −59 LUFS that are unusable. Rewriting one as "**loud** flyback whine, **strong** electrical hum" moved it **33 dB**. Generate loud and turn it down in the DAW.
2. **Avoid motion/modulation words** ("evolving", "slow filter sweep", "shifting") — they push the model off its stationary comfort zone into unfocused mush. Prefer static timbral words: "sustained", "slow attack", "chord", "dreamy".
3. **Negation is unreliable** — "no drums" may add drums. (ACE-Step respects negation; SA3 does not.)
4. **SA3 is a texture engine.** Best at continuous stationary ambience, industrial/sci-fi texture, sustained tonal beds, wordless vocal timbre, struck-and-decaying resonance. Worst at tempo (there is *no* tempo conditioning — only text + duration), musical structure, lyrics, and change-over-time. Short designed one-shots (clicks, foley) are weaker but usable.

## ⭐ Quality-floor decision
The user judges **small (0.6 B) not good enough — medium (2 B) is the minimum acceptable quality.** `large` is closed (Stability API/enterprise only; weights unobtainable). Consequence: **the flagship is a Mac-class product, not iPhone.** The iPhone tier is demoted to a "quick sketch" on small; medium-on-iPhone is only *maybe* viable for short clips and only after true in-memory 8-bit (unproven — not a promise). The audience is producers on Macs anyway.

## Rejected / evaluated
- **ACE-Step 1.5 — evaluated and rejected.** Installed, ran, deleted. It genuinely has what SA3 lacks: real `bpm`/`keyscale`/`timesignature` conditioning (asked 90 → measured 90.0), 10–600 s durations, repaint/edit, stem separation, documented LoRA/SFT with working MPS paths, MIT licence, fully native MLX. **But the audio was judged "terrible… not even music".** *Caveat for any re-evaluation:* that verdict was on the **turbo model at 8 steps with `thinking=False`** — the cheapest possible config. Base/XL at 32–100 steps with CoT were never tested. It also writes full songs, not loops, and stem extraction needs the base model.
- **MOSS-SoundEffect-v2** — ~80 s/step on CPU, MPS blocked by complex-RoPE. Impractical.
- **Landscape re-scouted 2026-07-24:** SA3 (released ~May 2026) is current; nothing newer to migrate to. The "459 M vs 0.6 B" confusion is DiT-only vs full-stack count — same models. Vocals gap → cloud (`RemoteEngine`) is the pragmatic path.

## Open direction
LoRA / fine-tune of **medium** on **Freshly Squeezed Samples** (owned, already-tagged, fully-cleared library) → merge LoRA into base weights → existing `convert_stream.py` → MLX engine, giving an on-device "house sound" generator with no new engine. Tags collapse the captioning cost; owned data removes copyright risk; bar-aligned BPM-labelled loops should improve loopability. **TODO:** confirm `stable-audio-tools` LoRA/fine-tune supports the SA3 (T5Gemma) family at the *medium* size, and estimate 2 B fine-tune box/cost.

## Conventions
- Commit only when asked; branch off `main` first if needed.
- Weights/fixtures/venv stay OUT of git.
