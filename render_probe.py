#!/usr/bin/env python3
"""Audition a voice style before adopting it.

    python3 render_probe.py --style styles/Tomek.json

synthesizes one English and one Polish probe sentence with the extracted
style, by the SAME frozen Supertonic 3 the extraction inverted — so what you
hear is exactly what a runtime using this style will speak. WAVs land in
probe/. GPU recommended; CPU works, slower.

The probe sentences are deliberately NOT the sentences the extraction saw,
so a mangled style cannot hide behind overfit prompts.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor",
                                "supertonic.embed", "src"))

import sttools

PROBES = [
    ("en", "JayaApp reads the Mahabharata aloud, one verse at a time, in a voice you choose."),
    ("pl", "JayaApp odczytuje Mahabharatę na głos, wers po wersie, wybranym głosem."),
]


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
    ap.add_argument("--text", action="append",
                    help="probe sentence (repeatable; default: one EN + one PL). "
                         "Use lang:text to set its language.")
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
    for i, item in enumerate(args.text or []):
        lang, _, text = item.partition(":")
        if not text:
            lang, text = "en", lang
        probes.append((lang, text))
    if not probes:
        probes = PROBES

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
