# Supertonic-Tools

Turn your own EN/PL voice samples into a **Supertonic 3 voice style** — a
`Tomek.json` that drops in beside the shipped `F1…M5` presets and speaks in
your voice, in any of the engine's 31 languages, in every project that runs
Supertonic 3 (JayaApp, the blog, anything else).

> **[VOICE-PROFILES.md](VOICE-PROFILES.md)** — the complete map: every
> profile variant (merged / per-language / per-sample), optimal samples, and
> how to deploy each one into the blog and JayaApp.

```bash
./bootstrap.sh
python3 make_voice.py --name Tomek --samples ../Piper-Tools/samples
python3 render_probe.py --style styles/Tomek.json   # listen before adopting
```

## Why this baseline

Two upstream projects extract styles from a WAV:

| | [kdrkdrkdr/supertonic.embed](https://github.com/kdrkdrkdr/supertonic.embed) | [saurabhv749/supertonic3-voice-clone](https://github.com/saurabhv749/supertonic3-voice-clone) |
|---|---|---|
| method | gradient-based inverse optimization against WavLM layer 4 (timbre) + duration-predictor inversion (speaking rate) | style training with a SpeechBrain ECAPA identity loss + vocoder steps |
| measured fidelity | 147 speakers: ECAPA similarity 0.129 → **0.419**, WavLM-SV 0.703 → **0.837**, speaking-rate error ~2% | no benchmark published; identity only, limited prosody |
| output | the preset JSON format directly (`{style_ttl, style_dp, metadata}`) | style JSON, trained via a longer loop |
| licence | MIT | MIT |

**The baseline is `supertonic.embed`** — it is the more precise method (its
numbers above), it writes the exact preset format, and the older trainer's own
README points at it as the successor. That said, the practical shape here is a
**combination**: `supertonic.embed`'s method, wrapped in the auto-runnable
Colab workflow patterned on [Piper-Tools](../Piper-Tools), and — the important
part — pointed at the **supertonic-3** assets.

### Extraction targets the same model generation the runtime speaks

`supertonic.embed`'s README names the `supertonic-2` weights. These tools
invert **supertonic-3** at the pinned revision JayaApp serves
(`supertone-oss-archive/supertonic-3 @ aafc6e32`): a style is a vector in a
*model's* latent space, so extracting against the generation you will actually
run is what makes the result transfer instead of sounding plausible-but-wrong.
The two generations carry the same schema (the four ONNX modules + `tts.json`
keys the extractor reads), so the extractor loads v3 unchanged.

## Quick start — Google Colab (recommended)

Extraction needs a GPU in practice (~15–60 min per voice on a T4; hours on a
CPU). The notebook follows the Piper-Tools auto-run pattern — run the cells
top to bottom:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tkoziara/Supertonic-Tools/blob/main/StyleTraining.ipynb)

1. Put your samples in Google Drive as `Supertonic-Tools/samples/{en,pl}/`
   (or point `SAMPLES_DIR` at any folder of takes).
2. Open the notebook, **Runtime → Run all**.
3. Probe clips play in the notebook; the style JSONs are copied back to
   Drive (`Supertonic-Tools/styles/`).

## Local usage

```bash
./bootstrap.sh                # .venv + deps + vendored extractor + ~400 MB models
python3 make_voice.py --name Tomek --samples ../Piper-Tools/samples --dry-run   # the plan
python3 make_voice.py --name Tomek --samples ../Piper-Tools/samples             # extract
python3 render_probe.py --style styles/Tomek.json                               # audition
```

`make_voice.py` flags:

| flag | meaning |
|---|---|
| `--per-language` | also extract one style per language group (`Tomek_en.json`, `Tomek_pl.json`) |
| `--per-sample` | one style per input file instead of merging |
| `--min-seconds` / `--min-total` | input floor per take / per reference (3 s / 20 s) |
| `--max-seconds` | cap per reference (60 s — WavLM sees the whole file at once) |
| `--dry-run` | show takes, verdicts and merged length; extract nothing |

No NVIDIA GPU here? The extractor falls back to CPU and works — slowly
(overnight territory). The Colab path is the practical one.

## What you get

`styles/<name>.json` in the format the engine ships its presets in:

```json
{ "style_ttl": {"data": …, "dims": [1, 50, 256], "type": "float32"},
  "style_dp":  {"data": …, "dims": [1, 8, 16],  "type": "float32"},
  "metadata":  {"source_file": …, "extracted_at": …} }
```

- `style_ttl` — timbre (50 unit rows); the part that reaches the audio;
- `style_dp` — duration style (8 unit rows); matched to the reference
  speaking rate, so the synthesized voice talks at your pace;
- `<name>.manifest.json` — provenance: which takes went in (with durations and
  speech fractions), extractor commit, model revision, and the run's own
  numbers (chosen preset, loss, steps, rate before/after).

Every style is validated before it is placed: shapes, finiteness, and unit
sphere (the presets' rows are unit vectors; the extractor projects back to the
sphere after every step — a file that fails this never reaches `styles/`).

## Using a profile anywhere

- **The blog** (`tomek-koziara.pl`): `TTS_ENGINE=SUPERTONIC` +
  `SUPERTONIC_VOICE=Tomek.json` in `environment_variables.sh`.
- **JayaApp and any Supertonic 3 setup**: copy the JSON next to the shipped
  presets (`voice_styles/`) — it loads exactly like `F1…M5`.
- One merged style speaks every language the engine does; `--per-language`
  gives you dedicated EN/PL variants if you prefer.

## Responsible use

Extract styles only from voices you have the right to use: get the speaker's
consent, never impersonate anyone without permission, and label synthetic
audio as AI-generated when you distribute it. The Supertonic weights are
**OpenRAIL-M** (use restrictions — no unlawful use, impersonation, deception,
discrimination, automated legal/medical decisions); those restrictions carry
over to anything made with them. The extractor is MIT, © Gyeongmin Kim
([arXiv:2607.25351](https://arxiv.org/abs/2607.25351)).

## Layout

| path | what it is |
|---|---|
| `make_voice.py` | the universal script: samples → validated `styles/<name>.json` |
| `render_probe.py` | audition a style (fresh EN/PL sentences, the frozen model) |
| `sttools.py` | shared plumbing: pins, model manifest, generated extractor config |
| `bootstrap.sh` | idempotent setup (`.venv`, deps, vendored extractor, model assets) |
| `StyleTraining.ipynb` | the auto-runnable Colab workflow (Piper-Tools pattern) |
| `samples/` | your takes (`en/`, `pl/`) — gitignored |
| `styles/` | your profiles + manifests |
| `models/`, `vendor/`, `work/`, `probe/` | downloaded assets, pinned extractor, intermediates, audition WAVs — gitignored |
