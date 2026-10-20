# Voice profiles — produce every variant, integrate them anywhere

This is the complete map: what a profile is, how to produce **every** possible
variant of your own voice (merged, per-language, per-sample) in any of the
languages the engine speaks, and how to put each one to work in a Supertonic 3
setup.

---

## 1. What a profile is (and is not)

A profile is one **style JSON** — the same format as the engine's shipped
`F1…M5` presets:

```json
{ "style_ttl": {"data": …, "dims": [1, 50, 256], "type": "float32"},   // timbre
  "style_dp":  {"data": …, "dims": [1, 8, 16],  "type": "float32"},   // speaking rate
  "metadata":  {"source_file": …, "extracted_at": …} }
```

What this means in practice:

- **The profile is WHO speaks, not WHICH language.** The language is chosen
  per utterance by the engine (all 31 of them, plus a language-agnostic
  mode). A single `Tomek.json` speaks Polish, Japanese, Arabic — anything
  the engine does.
- **There are no per-language slots inside one file.** Per-language profiles
  are therefore *separate files*, each with its own timbre estimate and its
  own speaking rate (that rate is the one genuinely language-specific thing —
  `style_dp`).
- **One merged profile = one constant voice identity** across languages (the
  estimate pools your takes from every language). Per-language profiles can
  capture each language's pace, but the voice itself is estimated from fewer
  takes and may differ subtly between them.

---

## 2. Samples — what optimal cloning needs

Structure: one subfolder per language, named with the language code (any of
the engine's 31: `ar bg cs da de el en es et fi fr hi hr hu id it ja ko lt
lv nl pl pt ro ru sk sl sv tr uk vi`). A single flat folder works too — it
is then one language-agnostic group.

```
samples/
├── en/   your English takes (*.wav, *.flac, *.mp3, *.ogg, *.m4a)
├── de/   your German takes
└── …     any other languages you want the profile to carry
```

Per language you plan to include:

| | advised | the tool enforces |
|---|---|---|
| total clean speech | **~30–60 s** | ≥ 20 s per reference |
| takes | **6–12** (3–10 s each) | ≥ 3 s each |
| speakers | one — you | — |

Quality beats quantity — the objective pools voice statistics over time, so
several clean takes outperform one rambling one:

- **mostly speech** — takes under 25% speech are skipped (a silent file
  describes the room, not the voice);
- quiet room, natural reading voice, no music;
- **every language you care about is welcome**: the merged profile is built
  language-balanced (takes alternate across the language folders so none
  dominates);
- beyond ~60 s per reference the gains flatten — the reference is capped at
  60 s by default (`--max-seconds` raises it, but the extractor pushes the
  whole reference through WavLM in one pass, so large values cost memory on a
  GPU).

---

## 3. The profile matrix — every possible output

| # | what you want | command | output |
|---|---|---|---|
| 1 | **one voice, every language** (recommended default) | `python3 make_voice.py --name Tomek --samples samples/` | `Tomek.json` |
| 2 | **the merged one AND one per language, in ONE run** | add `--per-language` | `Tomek.json` **+** `Tomek_en.json`, `Tomek_de.json`, … |
| 3 | one voice per take (A/B auditioning) | `--per-sample` | one JSON per take |
| 4 | one language only | a samples dir with a single language folder | `Tomek.json` (that language's voice) |

**Yes — the per-language profiles come from a single training run.**
`--per-language` puts one reference per language group plus the all-takes
merge into one extractor batch: one command, one Colab run, one validated
style per reference, each with its own provenance manifest.

Every run: takes are validated (speech fraction, length), references are
built language-balanced under the 60 s cap, extraction runs against the same
supertonic-3 generation the targets speak, and outputs are checked (shapes,
finite values, unit sphere) before they reach `styles/`. Preview any plan
first with `--dry-run`.

Full flag reference: `make_voice.py --help` (or the README table).

### Audition before adopting

```bash
python3 render_probe.py --style styles/Tomek.json                 # English probe
python3 render_probe.py --style styles/Tomek.json --lang de       # + German
python3 render_probe.py --style styles/Tomek.json --lang de --lang ja
```

One probe sentence is built in for every language the engine speaks (31);
`--text "…"` (or `--text de:"…"`) uses your own wording. The probes are
fresh sentences the extraction never saw, rendered by the same frozen model
the targets run. Listen for: recognisable identity, natural pace in each
language, no robotic edges. The Colab notebook plays these probes inline.

---

## 4. Colab (the recommended path)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tkoziara/Supertonic-Tools/blob/main/StyleTraining.ipynb)

1. Upload your takes to Google Drive as `Supertonic-Tools/samples/<lang>/`
   (one subfolder per language).
2. Open the notebook, pick a **GPU runtime** (T4), **Runtime → Run all**.
3. Set `VOICE_NAME = 'Tomek'` and `PER_LANGUAGE = True` in the parameters
   cell if you want the per-language profiles as well (one run produces
   everything).
4. The run: bootstrap (clones this repo, fetches the ~400 MB engine at the
   pinned revision) → validation → extraction (~15–60 min per reference
   batch) → probe clips play in the notebook → `styles/*.json` copied back to
   Drive.

CPU-only machines work too (`./bootstrap.sh` then the commands above) —
hours instead of minutes, fine for an overnight run.

---

## 5. Integrating a profile

A profile is universal: copy the JSON next to the shipped presets
(`voice_styles/`) of any Supertonic 3 setup and it loads exactly like
`F1…M5`. The profile never changes between applications — only where the
setup keeps its presets and how it names voices.

Applications that run the engine carry their own integration instructions
(their voice pickers, import flows, environment settings) — look for their
`SUPERTONIC.md`. This repo stays agnostic about where the audio ends up.

---

## 6. Responsible use

Extract styles only from voices you have the right to use: get the speaker's
consent, never impersonate anyone without permission, and label synthetic
audio as AI-generated when you distribute it. The Supertonic weights are
OpenRAIL-M — those use restrictions carry over to anything made with them
(see README.md, "Responsible use").
