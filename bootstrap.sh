#!/usr/bin/env bash
# Bootstrap Supertonic-Tools: Python deps + the vendored extractor + the
# Supertonic 3 model assets. Idempotent — re-running skips what exists.
#
#   ./bootstrap.sh            local machine (creates .venv)
#   ./bootstrap.sh --colab    Google Colab (installs into the runtime env)
#   ./bootstrap.sh --models   only (re)fetch the model assets (~400 MB)
set -euo pipefail
cd "$(dirname "$0")"

MODEL_REPO="supertone-oss-archive/supertonic-3"
MODEL_REV="aafc6e32416a594460b32413efc49d7fe4ce6d46"
EXTRACTOR_URL="https://github.com/kdrkdrkdr/supertonic.embed"
EXTRACTOR_COMMIT="6c38a94af2c429d7f4098708686af80d23ccadc0"

# name size (the archive's byte sizes — used for skip-if-present checks)
ASSETS="
onnx/tts.json 8253
onnx/unicode_indexer.json 277676
voice_styles/M1.json 291748
voice_styles/M2.json 292055
voice_styles/M3.json 290198
voice_styles/M4.json 291522
voice_styles/M5.json 291469
voice_styles/F1.json 292046
voice_styles/F2.json 292423
voice_styles/F3.json 290794
voice_styles/F4.json 291808
voice_styles/F5.json 291479
onnx/duration_predictor.onnx 3700147
onnx/text_encoder.onnx 36416150
onnx/vocoder.onnx 101424195
onnx/vector_estimator.onnx 256534781
"

MODELS_ONLY=0
IN_COLAB=0
for arg in "$@"; do
    case "$arg" in
        --models) MODELS_ONLY=1 ;;
        --colab) IN_COLAB=1 ;;
        *) echo "unknown option: $arg" >&2; exit 1 ;;
    esac
done
[ -d /content ] && IN_COLAB=1

PYTHON="python3"
if [ "$MODELS_ONLY" -eq 0 ]; then
    if [ "$IN_COLAB" -eq 1 ]; then
        echo "Colab runtime: installing into the current environment"
    else
        if [ ! -d .venv ]; then
            echo "creating .venv"
            python3 -m venv .venv
        fi
        PYTHON=".venv/bin/python"
        echo "using $PYTHON"
    fi
    "$PYTHON" -m pip install --quiet --upgrade pip
    "$PYTHON" -m pip install --quiet -r requirements.txt

    if [ ! -d vendor/supertonic.embed/.git ]; then
        echo "vendoring the extractor ($EXTRACTOR_COMMIT)"
        mkdir -p vendor
        git clone --quiet "$EXTRACTOR_URL" vendor/supertonic.embed
        git -C vendor/supertonic.embed checkout --quiet "$EXTRACTOR_COMMIT"
    fi
    if [ -d overrides/supertonic.embed ]; then
        echo "applying local overrides to vendored extractor"
        cp -a overrides/supertonic.embed/. vendor/supertonic.embed/
    fi
    echo "extractor at $(git -C vendor/supertonic.embed rev-parse --short HEAD)"
    "$PYTHON" -m pip install --quiet -r vendor/supertonic.embed/requirements.txt
    if [ "$IN_COLAB" -eq 0 ] && ! command -v nvidia-smi >/dev/null 2>&1; then
        # No GPU: the matched torch+torchvision CPU pair from the PyTorch CPU
        # index (~200 MB instead of the ~2.5 GB CUDA wheels). AFTER the vendor
        # requirements, and probe-gated — torchvision arrives as an onnx2torch
        # dependency FROM PYPI, and a PyPI-vision + cpu-torch pair registers no
        # torchvision ops ("operator torchvision::nms does not exist").
        if ! "$PYTHON" -c "import torch, torchvision; torch.ops.torchvision.nms" 2>/dev/null; then
            echo "installing the matched CPU torch+torchvision pair"
            "$PYTHON" -m pip install --quiet --force-reinstall --no-deps \
                torch torchvision --index-url https://download.pytorch.org/whl/cpu
        fi
    fi
fi

echo "fetching model assets ($MODEL_REPO @ $MODEL_REV)"
BASE="https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV"
echo "$ASSETS" | while read -r name size; do
    [ -z "$name" ] && continue
    dest="models/$name"
    if [ -f "$dest" ] && [ "$(stat -c%s "$dest" 2>/dev/null || echo 0)" = "$size" ]; then
        echo "  present  $name"
        continue
    fi
    echo "  fetching $name ($size bytes)"
    mkdir -p "$(dirname "$dest")"
    tmp="$dest.part"
    # Resume-capable: a flaky link (this machine's field reality) must not
    # throw away a 256 MB partial and start over. -C - continues the .part.
    ok=0
    for attempt in 1 2 3 4 5; do
        if [ -f "$tmp" ] && [ "$(stat -c%s "$tmp" 2>/dev/null || echo 0)" = "$size" ]; then
            ok=1
            break
        fi
        if curl -sSL --fail -C - -o "$tmp" "$BASE/$name"; then
            ok=1
            break
        fi
        echo "  retry $name (attempt $attempt)"
        sleep 2
    done
    if [ "$ok" != 1 ]; then
        echo "  FAILED $name after 5 attempts" >&2
        exit 1
    fi
    mv "$tmp" "$dest"
done

echo
echo "bootstrap complete."
if [ "$MODELS_ONLY" -eq 0 ]; then
    echo "next:  $PYTHON make_voice.py --name Tomek --samples <dir with en/ and pl/> --dry-run"
fi
