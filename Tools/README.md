# Tools

Python helpers for inspecting generated audio. Nothing
here is built or shipped — SwiftPM only scans `Sources/` and `Tests/`, so this
directory is invisible to the package.

**numpy and the standard library only.** No torch, no virtualenv. Weights need
no conversion since 2.0.0: `MLXEngine` reads Stability's `.npz` files as
published.

```bash
python3 Tools/<script>.py            # every script prints its own usage
```

## Audio inspection

All three read 16-bit PCM WAVs and refuse anything else rather than reporting
confident nonsense.

| Script | Question it answers |
|---|---|
| `wavchk.py` | Did that generate sensibly? Duration, rate, channels, peak, RMS. |
| `crest.py` | How peaky is it? Ranks a glob by crest factor (peak minus RMS). |
| `tempo.py` | What tempo actually came out? For checking `loopBPM` crops. |

```bash
python3 Tools/wavchk.py out/*.wav
python3 Tools/crest.py 'out/*.wav'    # quote the glob — one argument
python3 Tools/tempo.py out/*.wav
```

`tempo.py`'s confidence figure is **not** a "is there a beat" score — see its
docstring. A beatless pad measures higher than a real drum pattern.
