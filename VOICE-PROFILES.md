# Voice profiles — produce every variant, deploy them everywhere

This is the complete map: what a profile is, how to produce **every** possible
variant of your own voice (merged, per-language, per-sample), and how to put
each one to work in the blog and in JayaApp.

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
  per utterance by the engine (`lang: 'pl' | 'en' | …`, all 31 of them). A
  single `Tomek.json` speaks Polish and English and everything else.
- **There are no per-language slots inside one file.** `Tomek_en` and
  `Tomek_pl` are therefore *separate files*, each with its own timbre estimate
  and its own speaking rate (that rate is the one genuinely language-specific
  thing — `style_dp`).
- **One merged profile = one constant voice identity** across languages (the
  estimate pools your takes from every language). Per-language profiles can
  capture each language's pace, but the voice itself is estimated from half
  the data and may differ subtly between them.

---

## 2. Samples — what optimal cloning needs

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
- both languages welcome: the merged profile is built language-balanced
  (takes alternate across `en/` and `pl/` so neither dominates);
- beyond ~60 s per reference the gains flatten — the reference is capped at
  60 s by default (`--max-seconds` raises it, but the extractor pushes the
  whole reference through WavLM in one pass, so large values cost memory on a
  T4).

Your existing takes in `../Piper-Tools/samples/{en,pl}` (26 takes, ~278 s of
speech) are more than enough for every variant below.

---

## 3. The profile matrix — every possible output

Layout of the samples directory (language subfolders, or one flat folder):

```
samples/
├── en/   your English takes
└── pl/   your Polish takes
```

| # | what you want | command | output |
|---|---|---|---|
| 1 | **one voice, every language** (recommended default) | `python3 make_voice.py --name Tomek --samples ../Piper-Tools/samples` | `Tomek.json` |
| 2 | **all three in ONE run** | add `--per-language` | `Tomek.json` **+** `Tomek_en.json` **+** `Tomek_pl.json` |
| 3 | one voice per take (A/B auditioning) | `--per-sample` | one JSON per take |
| 4 | one language only | a samples dir with just `en/` (or just `pl/`) | `Tomek.json` (that language's voice) |

**Yes — the per-language profiles come from a single training run.**
`--per-language` puts three references (EN merge, PL merge, all-takes merge)
into one extractor batch: one command, one Colab run, three validated styles,
each with its own provenance manifest.

Every run: takes are validated (speech fraction, length), references are
built language-balanced under the 60 s cap, extraction runs against the same
supertonic-3 generation the targets speak, and outputs are checked (shapes,
finite values, unit sphere) before they reach `styles/`. Preview any plan
first with `--dry-run`.

Full flag reference: `make_voice.py --help` (or the README table).

### Audition before adopting

```bash
python3 render_probe.py --style styles/Tomek.json
```

renders fresh EN + PL sentences (not the ones the extraction saw) with the
same frozen model the targets run. Listen for: recognisable identity, natural
pace in **both** languages, no robotic edges. The Colab notebook plays these
probes inline.

---

## 4. Colab (the recommended path)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tkoziara/Supertonic-Tools/blob/main/StyleTraining.ipynb)

1. Upload your takes to Google Drive as `Supertonic-Tools/samples/en/` and
   `Supertonic-Tools/samples/pl/`.
2. Open the notebook, pick a **GPU runtime** (T4), **Runtime → Run all**.
3. Set `VOICE_NAME = 'Tomek'` and `PER_LANGUAGE = True` in the parameters
   cell if you want all three profiles (one run).
4. The run: bootstrap (clones this repo, fetches the ~400 MB engine at the
   pinned revision) → validation → extraction (~15–60 min per reference
   batch) → probe clips play in the notebook → `styles/*.json` copied back to
   Drive.

CPU-only machines work too (`./bootstrap.sh` then the commands above) —
hours instead of minutes, fine for an overnight run.

---

## 5. Deploying a profile

### 5a. The blog (`tomek-koziara.pl`)

```bash
# once: the engine assets (~400 MB, gitignored like the Piper voices)
./setup_supertonic_assets.sh

# per profile: copy the JSON(s) next to the presets
cp styles/Tomek.json player/voice_styles/
```

Then in `environment_variables.sh` and restart the server:

**One voice, every language** (profile #1):

```bash
export TTS_ENGINE="SUPERTONIC"
export SUPERTONIC_VOICE="Tomek.json"
```

**Per-language voices** (profile #2) — a post's language picks its style
(`/en/` posts use the EN style, Polish posts the PL one; a missing override
falls back to `SUPERTONIC_VOICE`):

```bash
export TTS_ENGINE="SUPERTONIC"
export SUPERTONIC_VOICE="Tomek.json"          # fallback / mixed pages
export SUPERTONIC_VOICE_EN="Tomek_en.json"
export SUPERTONIC_VOICE_PL="Tomek_pl.json"
```

Built-in presets work the same way (`SUPERTONIC_VOICE="M1"`), so Supertonic
can go live before your own profile is ready. `TTS_ENGINE="PIPER"` keeps the
existing per-language Piper voices.

### 5b. JayaApp

1. Settings → **Voice** → the Supertonic block → **Import profile (JSON)**.
2. Pick `Tomek.json` (or `Tomek_en.json`, …). The profile joins the voice
   pickers — the answers voice and the player male/female slots — and speaks
   in every language the engine does.
3. That is all: no files to place, no engine restart.

Notes:

- **Profiles are device-local** (not synced): a profile is a voice likeness
  (~291 KB), not a preference — it never rides the settings sync. Import it
  once per device; a synced voice *choice* pointing at a profile another
  device lacks falls back to the preset default.
- The import is **validated** (shapes, finite values, unit sphere — the same
  contract `make_voice.py` enforces) and rejected with the exact reason if it
  fails; stored profiles are re-validated on every load, so even hand-edited
  storage cannot break the engine.
- Removal is one click in the same block; a removed profile's name can no
  longer be selected (safe fallback to `M1`/`F1`).
- Switch the engine family (Piper ↔ Supertonic) in the same settings block;
  Piper's per-language voices are untouched.

### 5c. Anywhere else

A profile is universal: drop it beside any Supertonic 3 setup's presets
(`voice_styles/`) and it loads exactly like `F1…M5` — the JayaApp chat
player, the blog, or any other project that runs the engine.

---

## 6. Responsible use

Extract styles only from voices you have the right to use: get the speaker's
consent, never impersonate anyone without permission, and label synthetic
audio as AI-generated when you distribute it. The Supertonic weights are
OpenRAIL-M — those use restrictions carry over to anything made with them
(see README.md, "Responsible use").
