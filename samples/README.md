# Samples

Your voice recordings go here — in language subfolders (any of the engine's
31 languages; name the folder with the language code):

```
samples/
├── en/   English takes (*.wav, *.flac, *.mp3, *.ogg, *.m4a)
├── de/   German takes
├── pl/   Polish takes
└── …     any other languages you want the profile to carry
```

A flat folder works too — everything is then merged into one group.

What good input looks like:

- **mostly speech** — a take that is largely silence describes the room, not
  the voice; the tool warns and skips takes under 25% speech;
- **3 s or more per take, 20 s or more in total per language** (the tool
  enforces this); ~30–60 s of clean speech per language is the sweet spot,
  e.g. 6–12 takes of 3–10 s;
- **one speaker, quiet room, natural reading voice** — the same voice you
  want the engine to use;
- **every language you care about is welcome** — the default mode merges
  everything into ONE profile that speaks all of the engine's languages;
  `--per-language` also gives you a dedicated profile per language folder.

Record more rather than longer: several clean takes beat one rambling one.
