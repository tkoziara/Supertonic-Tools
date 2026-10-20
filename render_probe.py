#!/usr/bin/env python3
"""Audition a voice style before adopting it.

    python3 render_probe.py --style styles/Tomek.json              # English
    python3 render_probe.py --style styles/Tomek.json --lang pl    # + Polish
    python3 render_probe.py --style styles/Tomek.json --text "Your own sentence"

synthesizes probe sentences with the extracted style, by the SAME frozen
Supertonic 3 the extraction inverted — so what you hear is exactly what a
runtime using this style will speak. WAVs land in probe/. GPU recommended;
CPU works, slower.

One probe sentence is built in for every language the engine speaks (31);
pick any of them with --lang, or supply your own with --text (use lang:text
to set its language). The probes are deliberately NOT the sentences the
extraction saw, so a mangled style cannot hide behind overfit prompts.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor",
                                "supertonic.embed", "src"))

import sttools

# The extraction pipeline's tokenizer is the release's, whose language gate
# covers five languages (its tag table). The v3 runtime emits the SAME
# <lang></lang> tags for all 31 of its languages (the worker's
# AVAILABLE_LANGS) — so widen the gate to the runtime's set and leave the
# release's cleanup untouched: the model then hears exactly what a runtime
# using this style will feed it.
import text_tokenizer as _text_tokenizer

_TOKENIZER_LANGS = [
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et",
    "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl",
    "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
]
_orig_normalize_for_tts = _text_tokenizer.normalize_for_tts


def _normalize_for_tts(text, lang):
    if lang in _text_tokenizer.LANGS:
        return _orig_normalize_for_tts(text, lang)
    if lang not in _TOKENIZER_LANGS:
        raise ValueError("unsupported language %r; expected one of %s"
                         % (lang, _TOKENIZER_LANGS))
    tagged = _orig_normalize_for_tts(text, "en")   # the release's cleanup, unchanged
    inner = tagged[len("<en>"):-len("</en>")]
    return "<%s>%s</%s>" % (lang, inner, lang)


_text_tokenizer.normalize_for_tts = _normalize_for_tts

# One probe sentence per language the engine speaks (31 + the language-
# agnostic mode, which needs no probe of its own). Fresh sentences — the
# extraction never saw these.
PROBE_SENTENCES = {
    "en": "The sun rises over the quiet hills and the day begins.",
    "ko": "해가 고요한 언덕 위로 떠오르고 새로운 하루가 시작됩니다.",
    "ja": "太陽が静かな丘の上に昇り、新しい一日が始まります。",
    "ar": "تشرق الشمس فوق التلال الهادئة ويبدأ يوم جديد.",
    "bg": "Слънцето изгрява над тихите хълмове и започва нов ден.",
    "cs": "Slunce vychází nad tichými kopci a začíná nový den.",
    "da": "Solen stiger over de stille bakker, og en ny dag begynder.",
    "de": "Die Sonne geht über den stillen Hügeln auf und ein neuer Tag beginnt.",
    "el": "Ο ήλιος ανατέλλει πάνω από τους ήσυχους λόφους και μια νέα μέρα αρχίζει.",
    "es": "El sol sale sobre las colinas tranquilas y comienza un nuevo día.",
    "et": "Päike tõuseb vaiksete kohal ja algab uus päev.",
    "fi": "Aurinko nousee yli hillien ja uusi päivä alkaa.",
    "fr": "Le soleil se lève sur les collines tranquilles et une nouvelle journée commence.",
    "hi": "सूरज शांत पहाड़ियों के ऊपर उगता है और एक नया दिन शुरू होता है।",
    "hr": "Sunce izlazi iznad tihih brežuljaka i počinje novi dan.",
    "hu": "A nap felkel a csendes dombok fölött, és új nap kezdődik.",
    "id": "Matahari terbit di atas bukit yang tenang dan hari baru dimulai.",
    "it": "Il sole sorge sopra le colline silenziose e inizia una nuova giornata.",
    "lt": "Saulė teka virš tylių kalvų ir prasideda nauja diena.",
    "lv": "Saule aust pār klusajiem pakalniem un sākas jauna diena.",
    "nl": "De zon komt op boven de stille heuvels en een nieuwe dag begint.",
    "pl": "Słońce wschodzi nad spokojnymi wzgórzami i zaczyna się nowy dzień.",
    "pt": "O sol nasce sobre as colinas silenciosas e um novo dia começa.",
    "ro": "Soarele răsare peste dealurile liniștite și începe o zi nouă.",
    "ru": "Солнце встаёт над тихими холмами и начинается новый день.",
    "sk": "Slnko vychádza nad tichými kopcami a začína sa nový deň.",
    "sl": "Sonce vzhaja nad tihimi griči in začne se nov dan.",
    "sv": "Solen går upp över de tysta kullarna och en ny dag börjar.",
    "tr": "Güneş tepelerin üzerinde doğar ve yeni bir gün başlar.",
    "uk": "Сонце сходить над тихими пагорбами і починається новий день.",
    "vi": "Mặt trời mọc trên những ngọn đồi yên tĩnh và một ngày mới bắt đầu.",
}


def make_prompt(tts, text, lang):
    """One sentence at the length the sizing preset (M1) commands.

    Mirrors the extractor's build_prompts, but tokenizes with the TEXT's
    language (its builder assumes English).
    """
    import numpy as np
    import torch
    from config import DEVICE, SPEED
    from frozen_tts import Prompt
    from style_file import preset_path, read_style

    torch.manual_seed(42)
    np.random.seed(42)
    ids, mask = tts.encode(text, lang=lang)
    _, sizing_dp = read_style(preset_path("M1"))
    with torch.no_grad():
        seconds = float((tts.duration(ids, sizing_dp, mask) / SPEED).reshape(()))
    frames = max(4, int(np.ceil(int(seconds * 44100) / tts.chunk)))
    latent = np.random.randn(1, tts.latent_dim, frames).astype(np.float32)
    return Prompt(ids=ids, mask=mask,
                  latent=torch.tensor(latent, device=DEVICE),
                  latent_mask=torch.ones(1, 1, frames, device=DEVICE))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", required=True, help="style JSON, e.g. styles/Tomek.json")
    ap.add_argument("--out", default="probe", help="output directory (default: probe)")
    ap.add_argument("--lang", action="append", metavar="CODE",
                    help="probe in this language (repeatable; one probe sentence "
                         "is built in for each of the engine's 31 languages). "
                         "Default: English only.")
    ap.add_argument("--text", action="append",
                    help="probe sentence (repeatable). Use lang:text to set "
                         "its language. Overrides the built-in sentence for "
                         "your own wording.")
    args = ap.parse_args()

    sttools.ensure_models()
    sttools.ensure_config(batch=1)

    import numpy as np
    import soundfile
    from frozen_tts import FrozenTTS
    from style_file import read_style

    with open(args.style, encoding="utf-8") as f:
        meta = json.load(f).get("metadata", {})
    style_ttl, style_dp = read_style(args.style)

    probes = []
    for item in args.text or []:
        lang, _, text = item.partition(":")
        if not text:
            lang, text = "en", lang
        probes.append((lang, text))
    for lang in args.lang or []:
        if lang not in PROBE_SENTENCES:
            sttools.die('no built-in probe for "%s" (supported: %s)'
                        % (lang, ", ".join(sorted(PROBE_SENTENCES))))
        probes.append((lang, PROBE_SENTENCES[lang]))
    if not probes:
        probes = [("en", PROBE_SENTENCES["en"])]

    print("loading the frozen Supertonic 3 (four modules)…", flush=True)
    started = time.time()
    tts = FrozenTTS()
    print("loaded in %.0f s" % (time.time() - started), flush=True)

    os.makedirs(args.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.style))[0]
    written = []
    for lang, text in probes:
        prompt = make_prompt(tts, text, lang)
        wav, seconds = tts.synthesize_at_own_length(prompt, style_ttl, style_dp)
        path = os.path.join(args.out, "%s_%s.wav" % (base, lang))
        soundfile.write(path, np.asarray(wav, dtype=np.float32), 44100, subtype="PCM_16")
        written.append(path)
        print("  [%s] %5.1f s  %s" % (lang, seconds, path))

    print("\n%d clip(s). Listen before adopting the profile" % len(written))
    if meta:
        print("style extracted from %s at %s"
              % (meta.get("source_file", "?"), meta.get("extracted_at", "?")))


if __name__ == "__main__":
    main()
