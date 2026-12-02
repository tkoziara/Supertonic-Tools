#!/usr/bin/env python3
"""Turn your voice samples into a Supertonic 3 voice style — <name>.json.

    python3 make_voice.py --name Tomek --samples samples/

reads every recording under the samples directory (language subfolders such
as en/ and de/ are picked up automatically — a flat directory works too),
checks each take is mostly SPEECH, merges the takes into one reference,
extracts the style against the same Supertonic 3 generation the target
runtimes speak, validates the result, and drops it beside the shipped
presets as styles/<name>.json.

Any of the engine's 31 languages work — the style is WHO speaks; the
language is chosen by the runtime, per utterance.

Modes:
    (default)       one style from ALL samples    -> styles/<name>.json
    --per-language  also one per language group   -> styles/<name>_<lang>.json
    --per-sample    one per input file            -> styles/<sample>.json

The extraction is the gradient-based inverse optimization of
kdrkdrkdr/supertonic.embed (vendored, pinned — see README.md): only the style
vector moves; the model is frozen. A GPU turns this into minutes, CPU into
hours (the Colab notebook in this repo is the practical path).

The output is the preset JSON format ({style_ttl, style_dp, metadata}) — it
drops in beside F1..M5 in any Supertonic 3 setup.

Responsible use: extract styles only from voices you have the right to use.
The OpenRAIL-M restrictions of the Supertonic weights carry over to anything
made with them (see README.md).
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

import sttools

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
SPEECH_DB = -45.0          # frames louder than this count as speech


def load_audio(path):
    """-> (mono float32 at sttools.SR). Raises on unreadable input."""
    import librosa
    return librosa.load(path, sr=sttools.SR, mono=True)[0]


def inspect_take(path, min_seconds):
    """-> (wav, info) or (None, info-with-verdict). A take must be speech."""
    info = {"path": path, "seconds": 0.0, "speech_fraction": 0.0, "verdict": "ok"}
    try:
        wav = load_audio(path)
    except Exception as e:
        info["verdict"] = "unreadable: %s" % e
        return None, info
    info["seconds"] = round(len(wav) / sttools.SR, 2)
    if info["seconds"] < min_seconds:
        info["verdict"] = "too short (< %.1f s)" % min_seconds
        return None, info
    frame, hop = int(0.02 * sttools.SR), int(0.01 * sttools.SR)
    if len(wav) < frame:
        info["verdict"] = "too short (< %.1f s)" % min_seconds
        return None, info
    frames = np.lib.stride_tricks.sliding_window_view(wav, frame)[::hop]
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-12)
    info["speech_fraction"] = round(float((rms_db > SPEECH_DB).mean()), 3)
    if info["speech_fraction"] < 0.25:
        # A file that is largely silence describes the room, not a voice.
        info["verdict"] = "mostly silence (speech %.0f%%)" % (info["speech_fraction"] * 100)
        return None, info
    return wav, info


def discover(samples_dir):
    """-> {'en': [paths], 'pl': [paths], ...} — language subdirs or one flat group."""
    if not os.path.isdir(samples_dir):
        sttools.die("no such samples directory: %s" % samples_dir)
    groups = {}
    subdirs = [d for d in sorted(os.listdir(samples_dir))
               if os.path.isdir(os.path.join(samples_dir, d))]
    if subdirs:
        for d in subdirs:
            files = [p for p in sorted(glob.glob(os.path.join(samples_dir, d, "*")))
                     if p.lower().endswith(AUDIO_EXTS)]
            if files:
                groups[d] = files
    if not groups:
        files = [p for p in sorted(glob.glob(os.path.join(samples_dir, "*")))
                 if p.lower().endswith(AUDIO_EXTS)]
        if files:
            groups["all"] = files
    if not groups:
        sttools.die("no audio files found under %s" % samples_dir)
    return groups


def merge(wavs, gap_seconds):
    """One reference from many takes, with silence between them."""
    gap = np.zeros(int(gap_seconds * sttools.SR), dtype=np.float32)
    parts = []
    for i, w in enumerate(wavs):
        if i:
            parts.append(gap)
        parts.append(w)
    merged = np.concatenate(parts).astype(np.float32)
    peak = float(np.abs(merged).max())
    if peak > 0:
        merged = merged * (0.89 / peak)
    return merged


def interleave(groups):
    """Takes from all groups, alternating languages, best-quality first.

    A merged EN/PL style should hear BOTH languages early and often — the
    timbre loss pools over time, so a run of one language then the other
    would weight whichever dominates the cap.
    """
    queues = {g: sorted(t, key=lambda x: -x[2]["speech_fraction"]) for g, t in groups.items() if t}
    out = []
    while queues:
        for g in list(queues):
            if not queues[g]:
                del queues[g]
                continue
            out.append(queues[g].pop(0))
    return out


def build_reference(takes, gap_seconds, max_seconds):
    """Whole takes under a cap; the best take survives even alone (trimmed).

    The cap matters: the extractor pushes the ENTIRE reference through
    WavLM-Large in one forward pass (its attention runs over the conv-reduced
    frames — ~50/s), and the upstream was tested on 5-20 s clips. A merged
    multi-minute reference is uncharted and a T4 pays for it.
    """
    used, total = [], 0.0
    for p, w, info in takes:
        if used and total + info["seconds"] > max_seconds:
            continue
        used.append((p, w, info))
        total += info["seconds"]
        if total >= max_seconds:
            break
    if not used:
        p, w, info = takes[0]
        w = w[:int(max_seconds * sttools.SR)]
        used = [(p, w, {"path": p, "seconds": round(len(w) / sttools.SR, 2),
                        "speech_fraction": info["speech_fraction"], "verdict": "trimmed to cap"})]
    return merge([w for _, w, _ in used], gap_seconds), [(p, i) for p, _, i in used]


def write_wav(path, wav):
    import soundfile
    soundfile.write(path, wav, sttools.SR, subtype="PCM_16")


def validate_style(path):
    """The contract a runtime relies on: shapes, finite rows, unit sphere."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    problems = []
    for key, dims in (("style_ttl", [1, 50, 256]), ("style_dp", [1, 8, 16])):
        if key not in d:
            problems.append("%s missing" % key)
            continue
        if d[key].get("dims") != dims:
            problems.append("%s dims %s != %s" % (key, d[key].get("dims"), dims))
        data = np.asarray(d[key].get("data"), dtype=np.float64)
        if not np.isfinite(data).all():
            problems.append("%s has non-finite values" % key)
        rows = data.reshape(-1, data.shape[-1])
        norms = np.linalg.norm(rows, axis=1)
        deviation = float(np.abs(norms - 1.0).max())
        if deviation > 1e-3:
            problems.append("%s rows off the unit sphere (max %.4f)" % (key, deviation))
    return problems


def incremental_plan(base_id, out_dir):
    """Return (init_style_path_or_None, output_id) for incremental mode."""
    highest = -1
    pat = re.compile(r"^%s_(\d+)\.json$" % re.escape(base_id))
    if os.path.isdir(out_dir):
        for name in os.listdir(out_dir):
            m = pat.match(name)
            if m:
                highest = max(highest, int(m.group(1)))
    if highest >= 0:
        return os.path.join(out_dir, "%s_%d.json" % (base_id, highest)), "%s_%d" % (base_id, highest + 1)
    base_path = os.path.join(out_dir, base_id + ".json")
    if os.path.isfile(base_path):
        return base_path, "%s_1" % base_id
    return None, "%s_1" % base_id


def run_extraction(wavlist, out_dir, timbre_threshold=0.24, timbre_max_steps=0,
                   init_style=None):
    batch = len(open(wavlist, encoding="utf-8").read().splitlines())
    sttools.ensure_config(batch=batch, timbre_threshold=timbre_threshold,
                          timbre_max_steps=timbre_max_steps)
    script = os.path.join(sttools.VENDOR, "src", "run_extract_style_batch.py")
    cmd = [sys.executable, script, wavlist, "--out", out_dir]
    if init_style:
        cmd += ["--init-style", init_style]
    print("timbre tuning: threshold=%.4g max_steps=%s"
          % (float(timbre_threshold),
             "unlimited" if int(timbre_max_steps) == 0 else int(timbre_max_steps)),
          flush=True)
    if init_style:
        print("init style: %s" % init_style, flush=True)
    print("running: %s" % " ".join(cmd), flush=True)
    started = time.time()
    proc = subprocess.run(cmd, env=sttools.extractor_env(), cwd=sttools.ROOT)
    if proc.returncode != 0:
        sttools.die("extraction failed (exit %d) — see output above" % proc.returncode)
    print("extraction finished in %.1f min" % ((time.time() - started) / 60), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="Tomek", help="profile name (default: Tomek)")
    ap.add_argument("--samples", default="samples",
                    help="samples dir: en/ and pl/ subdirs, or a flat dir (default: samples)")
    ap.add_argument("--out", default="styles", help="output directory (default: styles)")
    ap.add_argument("--work", default="work", help="working directory (default: work)")
    ap.add_argument("--per-language", action="store_true",
                    help="also extract one style per language group")
    ap.add_argument("--per-sample", action="store_true",
                    help="extract one style per input file instead of merging")
    ap.add_argument("--min-seconds", type=float, default=3.0,
                    help="minimum length of a single take (default: 3)")
    ap.add_argument("--min-total", type=float, default=20.0,
                    help="minimum total speech per reference (default: 20 s)")
    ap.add_argument("--gap", type=float, default=0.35,
                    help="silence between merged takes, seconds (default: 0.35)")
    ap.add_argument("--max-seconds", type=float, default=60.0,
                    help="cap per reference — WavLM sees the whole file at once "
                         "(default: 60)")
    ap.add_argument("--timbre-threshold", type=float, default=0.24,
                    help="timbre WavLM loss target; lower is stricter/closer but "
                         "slower and may not converge (default: 0.24)")
    ap.add_argument("--timbre-max-steps", type=int, default=0,
                    help="safety cap on timbre optimizer steps per style; 0 means "
                         "unlimited, preserving the original behavior (default: 0)")
    ap.add_argument("--incremental", action="store_true",
                    help="continue from the highest numbered style in --out "
                         "(<name>_N.json -> init from N, write N+1); if only <name>.json "
                         "exists, init from it and write <name>_1.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="show the plan (takes, verdicts, merged length) and stop")
    args = ap.parse_args()

    if not args.dry_run:
        # A dry run must work before bootstrap — it is how you check the plan
        # first. Everything else needs the vendored extractor + model assets.
        sttools.ensure_vendor()
        sttools.ensure_models()

    groups = discover(args.samples)
    print("samples: %s" % ", ".join("%s=%d" % (k, len(v)) for k, v in groups.items()))

    # ---- inspect every take; only speech survives --------------------------
    kept = {}
    for group, paths in groups.items():
        kept[group] = []
        for p in paths:
            wav, info = inspect_take(p, args.min_seconds)
            print("  [%s] %-44s %6.1f s  speech %3.0f%%  %s"
                  % (group, os.path.basename(p), info["seconds"],
                     info["speech_fraction"] * 100, info["verdict"]))
            if wav is not None:
                kept[group].append((p, wav, info))
    total = {g: sum(len(w) for _, w, _ in t) / sttools.SR for g, t in kept.items()}

    # ---- build the reference(s) ------------------------------------------
    plans = []   # (id, [ (path, info), ... ], reference wav)
    if args.per_sample:
        for group in kept:
            for p, w, info in kept[group]:
                wav, used = build_reference([(p, w, info)], args.gap, args.max_seconds)
                plans.append((os.path.splitext(os.path.basename(p))[0], used, wav))
    else:
        if args.per_language:
            for group in kept:
                if kept[group]:
                    ranked = sorted(kept[group], key=lambda x: -x[2]["speech_fraction"])
                    wav, used = build_reference(ranked, args.gap, args.max_seconds)
                    plans.append(("%s_%s" % (args.name, group), used, wav))
        wav, used = build_reference(interleave(kept), args.gap, args.max_seconds)
        plans.append((args.name, used, wav))

    # plans: (id, takes, wav, init_style)
    out_dir = os.path.abspath(args.out)
    if args.incremental:
        new_plans = []
        for ref_id, takes, wav in plans:
            init_style, out_id = incremental_plan(ref_id, out_dir)
            new_plans.append((out_id, takes, wav, init_style))
        plans = new_plans
    else:
        plans = [(ref_id, takes, wav, None) for ref_id, takes, wav in plans]

    print("\nplan:")
    for ref_id, takes, wav, init_style in plans:
        seconds = len(wav) / sttools.SR
        init_msg = ("  init %s" % os.path.basename(init_style)) if init_style else ""
        print("  %-22s %2d take(s), %.1f s reference%s" % (ref_id, len(takes), seconds, init_msg))
        if seconds < args.min_total and not args.per_sample:
            sttools.die("reference %s is %.1f s of audio — below --min-total %.0f s; "
                        "record more speech" % (ref_id, seconds, args.min_total))
    print("  timbre: threshold=%.4g max_steps=%s"
          % (float(args.timbre_threshold),
             "unlimited" if int(args.timbre_max_steps) == 0 else int(args.timbre_max_steps)))
    if args.dry_run:
        print("\n(dry run — nothing extracted)")
        return

    # ---- extract ---------------------------------------------------------
    work = os.path.abspath(args.work)
    refs_dir = os.path.join(work, "refs")
    ext_dir = os.path.join(work, "styles")
    for d in (refs_dir, ext_dir):
        os.makedirs(d, exist_ok=True)

    def write_wavlist(path, plan_items):
        with open(path, "w", encoding="utf-8") as f:
            for ref_id, _, wav, _ in plan_items:
                ref_path = os.path.join(refs_dir, ref_id + ".wav")
                write_wav(ref_path, wav)
                f.write("%s|%s\n" % (ref_path, ref_id))

    report = {"styles": []}
    init_values = [p[3] for p in plans]
    if len(set(init_values)) <= 1:
        wavlist = os.path.join(work, "wavlist.txt")
        write_wavlist(wavlist, plans)
        run_extraction(wavlist, ext_dir,
                       timbre_threshold=args.timbre_threshold,
                       timbre_max_steps=args.timbre_max_steps,
                       init_style=init_values[0] if init_values else None)
        report_path = os.path.join(ext_dir, "extraction_report.json")
        if os.path.isfile(report_path):
            with open(report_path, encoding="utf-8") as f:
                report = json.load(f)
    else:
        for i, plan in enumerate(plans, 1):
            wavlist = os.path.join(work, "wavlist_%d.txt" % i)
            write_wavlist(wavlist, [plan])
            run_extraction(wavlist, ext_dir,
                           timbre_threshold=args.timbre_threshold,
                           timbre_max_steps=args.timbre_max_steps,
                           init_style=plan[3])
            report_path = os.path.join(ext_dir, "extraction_report.json")
            if os.path.isfile(report_path):
                with open(report_path, encoding="utf-8") as f:
                    part = json.load(f)
                report["styles"].extend(part.get("styles", []))

    # ---- validate + place ------------------------------------------------
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    outputs, failures = [], []
    for ref_id, takes, wav, init_style in plans:
        produced = os.path.join(ext_dir, ref_id + ".json")
        if not os.path.isfile(produced):
            failures.append("%s: extractor produced no style" % ref_id)
            continue
        problems = validate_style(produced)
        if problems:
            failures.append("%s: %s" % (ref_id, "; ".join(problems)))
            continue
        target = os.path.join(out_dir, ref_id + ".json")
        shutil.copyfile(produced, target)
        manifest = {
            "name": ref_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "extractor": {"repo": sttools.EXTRACTOR_REPO, "commit": sttools.EXTRACTOR_COMMIT},
            "model": {"repo": sttools.MODEL_REPO, "revision": sttools.MODEL_REV},
            "reference_seconds": round(len(wav) / sttools.SR, 2),
            "takes": [{"path": p, "seconds": i["seconds"], "speech_fraction": i["speech_fraction"]}
                      for p, i in takes],
            "init_style": init_style,
            "extraction": next((s for s in report.get("styles", []) if s.get("id") == ref_id), None),
        }
        with open(os.path.join(out_dir, ref_id + ".manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        outputs.append(target)
        print("style  -> %s" % target)

    if failures:
        print("\nFAILURES:", file=sys.stderr)
        for msg in failures:
            print("  %s" % msg, file=sys.stderr)
        sys.exit(1)
    print("\n%d style(s) ready. Use one as SUPERTONIC_VOICE=%s.json"
          % (len(outputs), os.path.basename(outputs[0]).rsplit(".", 1)[0]))


if __name__ == "__main__":
    main()
