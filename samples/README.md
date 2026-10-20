# Samples

Your voice recordings go here, in language subfolders:

```
samples/
├── en/   one or more English takes (*.wav, *.flac, *.mp3)
└── pl/   one or more Polish takes
```

(A flat folder works too — everything is then merged into one group.)

What good input looks like:

- **mostly speech** — a take that is largely silence describes the room, not
  the voice; the tool warns and skips takes under 25% speech;
- **3 s or more per take, 20 s or more in total** (the tool enforces this);
- **one speaker, quiet room, natural reading voice** — the same voice you
  want the engine to use;
- **both languages welcome** — the default mode merges everything into ONE
  style that speaks all of the engine's languages; `--per-language` also
  gives you separate `_<lang>` profiles.

Record more rather than longer: several clean takes beat one rambling one.
