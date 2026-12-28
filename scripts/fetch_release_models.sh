#!/bin/bash
# Bake all models at build time or, with TURBO_SLIM=1, populate only the
# selected server's missing files in the persistent cache at startup.
#
# Output layout (matches what the server reads at startup):
#   /app/models/
#     det.onnx + rec.onnx + keys.txt            # PP-OCRv6 medium (flat default)
#     det_small.onnx + rec_small.onnx           # PP-OCRv6 small tier
#     det_tiny.onnx + rec_tiny.onnx + keys_tiny.txt   # PP-OCRv6 tiny tier
#     cls.onnx                                  # angle classifier (script-agnostic)
#     rec/greek/{rec.onnx, dict.txt}            # retained PP-OCRv5 scripts
#     rec/eslav/{rec.onnx, dict.txt}            # (v6 covers Latin/CJK only)
#     rec/arabic/{rec.onnx, dict.txt}
#     rec/korean/{rec.onnx, dict.txt}
#     rec/thai/{rec.onnx, dict.txt}
#     layout/layout.onnx                        # PP-DocLayoutV3 (?layout=1)
#     doc_ori.onnx                              # autorotate (variant release)

set -euo pipefail

# The whole cold-start self-heal depends on this release base being reachable.
# MODELS_RELEASE_URL is the primary (override to point at any HTTP mirror that
# hosts the same asset names + SHA256SUMS.txt). MODELS_RELEASE_URL_FALLBACK is
# tried per-asset when the primary download fails, so a mirror can stand in if
# the GitHub release vanishes or rate-limits. Empty fallback = primary only.
MODELS_RELEASE_URL="${MODELS_RELEASE_URL:-https://github.com/aiptimizer/TurboOCR/releases/download/models-v3.0.0-ppocrv6}"
MODELS_RELEASE_URL_FALLBACK="${MODELS_RELEASE_URL_FALLBACK:-}"
OUT="${OUT:-models}"

mkdir -p "$OUT"
echo "[fetch_release_models] base=$MODELS_RELEASE_URL  out=$OUT"
[[ -n "$MODELS_RELEASE_URL_FALLBACK" ]] && \
  echo "[fetch_release_models] mirror=$MODELS_RELEASE_URL_FALLBACK"

# Download $1 (asset path) to $2, trying a primary base ($3, default
# MODELS_RELEASE_URL) then an optional mirror ($4, default
# MODELS_RELEASE_URL_FALLBACK). Hard-fails (exit 1) if neither serves it.
fetch_asset() {
  local asset=$1 dest=$2
  local base="${3:-$MODELS_RELEASE_URL}" mirror="${4:-$MODELS_RELEASE_URL_FALLBACK}"
  if wget --tries=3 --timeout=60 --retry-connrefused -nv \
      "${base}/${asset}" -O "$dest"; then
    return 0
  fi
  if [[ -n "$mirror" ]]; then
    echo "    primary failed for $asset, trying mirror" >&2
    if wget --tries=3 --timeout=60 --retry-connrefused -nv \
        "${mirror}/${asset}" -O "$dest"; then
      return 0
    fi
  fi
  echo "    ERROR: could not download $asset from primary or mirror" >&2
  return 1
}

# Publish only verified complete files. Unique temporaries also allow concurrent
# cold starts sharing a volume. A warm slim start needs no release metadata.
slim=${TURBO_SLIM:-0}
sums= part=
cleanup() {
  if [[ -n $part ]]; then rm -f "$part"; fi
  if [[ -n $sums ]]; then rm -f "$sums"; fi
}
trap cleanup EXIT

fetch_verified() {
  local asset=$1 target=$2 expected=${3:-}
  if [[ $slim == 1 && -s $target ]]; then return 0; fi
  if [[ -z $expected ]]; then
    if [[ -z $sums ]]; then
      sums=$(mktemp "$OUT/.SHA256SUMS.XXXXXXXX")
      fetch_asset SHA256SUMS.txt "$sums"
    fi
    local hash name
    while read -r hash name; do
      if [[ $name == "$asset" ]]; then expected=$hash; break; fi
    done < "$sums"
    [[ -n $expected ]] || { echo "ERROR: no SHA entry for $asset" >&2; exit 1; }
  fi
  echo "  $asset -> $target"
  mkdir -p "$(dirname "$target")" || return 1
  part=$(mktemp "$target.part.XXXXXXXX") || return 1
  if ! fetch_asset "$asset" "$part" "${4:-}" "${5:-}" ||
     ! printf '%s  %s\n' "$expected" "$part" | sha256sum -c --status; then
    echo "ERROR: download failed or sha256 mismatch for $asset" >&2
    rm -f "$part"
    return 1
  fi
  chmod 0644 "$part" && mv "$part" "$target" || return 1
  part=
}

# PP-LCNet_x1_0 textline-orientation variant (~6.8 MB) — OPTIONAL, selected via
# CLS_ONNX=x1_0 / CLS_MODEL=x1_0. Lives on its own release (the base v3.0.0
# models release is immutable), sha pinned here like doc_ori below (recipe:
# scripts/export_textline_ori_x1_0.py). Opt-in only: a failed fetch must not
# abort the build — the server refuses to boot loudly if a user selects x1_0
# without the file, so skipping stays visible, not silent.
CLS_X1_0_RELEASE_URL="${CLS_X1_0_RELEASE_URL:-https://github.com/aiptimizer/TurboOCR/releases/download/models-v3.4.0-textline-ori-x1-0}"
CLS_X1_0_RELEASE_URL_FALLBACK="${CLS_X1_0_RELEASE_URL_FALLBACK:-}"
CLS_X1_0_SHA256="e1e089ca7669e0ae28842a3b018152b6c320121fcd30e54664b4b5abbacda5a5"

# PP-LCNet_x1_0_doc_ori (~6.5 MB) — OPTIONAL autorotate (?autorotate=1). Lives on
# the pdf-page-images variant release, not the base bundle; sha pinned here so the
# asset can't change under us. Recipe: scripts/export_doc_ori.py. Because
# autorotate is opt-in and this asset comes from a SEPARATE (older) release, a
# failure here must NOT abort the whole fetch — every core model already succeeded
# above. Warn and continue so a vanished/renamed doc_ori release can't break the
# text/layout/table/formula cold start.
DOC_ORI_RELEASE_URL="${DOC_ORI_RELEASE_URL:-https://github.com/aiptimizer/TurboOCR/releases/download/models-v2.4.0-pdf-page-images}"
DOC_ORI_RELEASE_URL_FALLBACK="${DOC_ORI_RELEASE_URL_FALLBACK:-}"
DOC_ORI_SHA256="96e898f047a0e460ba0652e9afb8c874e53872821cfd7a3fec53a5ab62df92f0"

# Match resolve_model: OCR_LANG only aliases retained scripts. They share
# medium's detector; small and medium share a dictionary.
langs=(greek eslav arabic korean thai)
tiers=(medium small tiny)
det= rec= dict= cls= layout= layout_trt= table= decoder= table_dict= formula= tokenizer=
cpu=0
if [[ $slim == 1 ]]; then
  model=${OCR_MODEL:-}
  if [[ -z $model ]]; then
    model=tiny
    for lang in "${langs[@]}"; do
      if [[ ${OCR_LANG:-} == "$lang" ]]; then model=$lang; fi
    done
  fi
  case "$model" in
    tiny|medium|small) tiers=("$model"); langs=() ;;
    greek|eslav|arabic|korean|thai) tiers=(); langs=("$model") ;;
    *) echo "ERROR: unknown OCR_MODEL: $model" >&2; exit 1 ;;
  esac
  if [[ ${1:-} == *turboocr-cpu-server ]]; then
    cpu=1
    det=${DET_MODEL:-} rec=${REC_MODEL:-} cls=${CLS_MODEL:-}
  else
    det=${DET_ONNX:-} rec=${REC_ONNX:-} cls=${CLS_ONNX:-}
    layout_trt=${LAYOUT_TRT:-}
  fi
  dict=${REC_DICT:-}
  layout=${LAYOUT_ONNX:-${LAYOUT_MODEL:-}}
  disabled=${DISABLE_LAYOUT:-0}
  case ${disabled,,} in 1|true|yes|on) layout=disabled ;; esac
  for arg in "$@"; do
    case $arg in
      --det-onnx|--det-onnx=*) det=explicit ;;
      --cls-onnx|--cls-onnx=*) cls=explicit ;;
      --layout-onnx|--layout-onnx=*|--layout-trt|--layout-trt=*) layout=explicit ;;
    esac
  done
  table=${TABLE_BACKEND:-none}
  if [[ -n ${TABLE_SLANEXT_ENCODER_ONNX:-} ]]; then table=explicit; fi
  decoder=${TABLE_SLANEXT_DECODER_BIN:-} table_dict=${TABLE_SLANEXT_DICT:-}
  formula=${FORMULA_BACKEND:-none}
  if [[ -n ${FORMULA_ONNX:-} ]]; then formula=explicit; fi
  tokenizer=${FORMULA_TOKENIZER:-}
fi

for tier in "${tiers[@]}"; do
  suffix=_$tier keys=keys.txt
  if [[ $tier == medium ]]; then suffix=; fi
  if [[ $tier == tiny ]]; then keys=keys_tiny.txt; fi
  [[ -n $det ]] || fetch_verified "det$suffix.onnx" "$OUT/det$suffix.onnx"
  [[ -n $rec ]] || fetch_verified "rec$suffix.onnx" "$OUT/rec$suffix.onnx"
  if [[ -z $dict && ( $tier != small || $slim == 1 ) ]]; then
    fetch_verified "$keys" "$OUT/$keys"
  fi
done
for lang in "${langs[@]}"; do
  if [[ $slim == 1 && -z $det ]]; then fetch_verified det.onnx "$OUT/det.onnx"; fi
  [[ -n $rec ]] || fetch_verified "rec-$lang.onnx" "$OUT/rec/$lang/rec.onnx"
  [[ -n $dict ]] || fetch_verified "dict-$lang.txt" "$OUT/rec/$lang/dict.txt"
done

# Both servers require a classifier file even with DISABLE_ANGLE_CLS=1.
if [[ -z $cls || $cls == x0_25 ]]; then fetch_verified cls.onnx "$OUT/cls.onnx"; fi
if [[ $slim != 1 || $cls == x1_0 ]]; then
  if ! fetch_verified cls_x1_0.onnx "$OUT/cls_x1_0.onnx" "$CLS_X1_0_SHA256" \
      "$CLS_X1_0_RELEASE_URL" "$CLS_X1_0_RELEASE_URL_FALLBACK"; then
    if [[ $slim == 1 ]]; then exit 1; fi
    echo 'WARN: optional cls_x1_0.onnx unavailable' >&2
  fi
fi
if [[ -z $layout && -z $layout_trt ]]; then
  fetch_verified layout.onnx "$OUT/layout/layout.onnx"
fi

if [[ $slim != 1 || $table == slanext ]]; then
  dir=$OUT/table/slanext_encoder
  fetch_verified slanext_wired_encoder.onnx "$dir/SLANeXt_wired_encoder.onnx"
  [[ -n $decoder ]] || fetch_verified slanext_wired_decoder.bin "$dir/SLANeXt_wired_decoder.bin"
  [[ -n $table_dict ]] || fetch_verified slanext_dict_infer.txt "$dir/SLANeXt_dict_infer.txt"
fi

s=$OUT/formula/ppformulanet_s
m=$OUT/formula/ppformulanet_plus_m
if [[ $slim != 1 || $formula == ppformulanet_s || $formula == auto ]]; then
  if [[ $slim != 1 || $cpu == 0 ]]; then
    fetch_verified ppformulanet_s_fast_encoder.onnx "$s/fast/encoder.onnx"
    fetch_verified ppformulanet_s_fast_prep.onnx "$s/fast/prep.onnx"
    fetch_verified ppformulanet_s_fast_step_batched.onnx "$s/fast/step_batched.onnx"
  fi
  if [[ $slim != 1 || $cpu == 1 ]]; then
    fetch_verified ppformulanet_s_trt.onnx "$s/inference_trt.onnx"
  fi
  [[ -n $tokenizer ]] || fetch_verified ppformulanet_s_tokenizer.json "$s/tokenizer.json"
fi
if [[ $slim != 1 || $formula == ppformulanet_plus_m || $formula == auto ]]; then
  for graph in encoder prep decoder_step decoder_step_384; do
    fetch_verified "ppformulanet_plus_m_$graph.onnx" "$m/$graph.onnx"
  done
  # Both engines use the same tokenizer; auto always loads the plus-M sibling.
  if [[ $slim != 1 ]]; then
    cp "$s/tokenizer.json" "$m/tokenizer.json"
  elif [[ ! -s $m/tokenizer.json && ( -z $tokenizer || $formula == auto ) ]]; then
    if [[ -s $s/tokenizer.json ]]; then
      part=$(mktemp "$m/tokenizer.json.part.XXXXXXXX")
      cp -p "$s/tokenizer.json" "$part"
      mv "$part" "$m/tokenizer.json"
      part=
    else
      fetch_verified ppformulanet_s_tokenizer.json "$m/tokenizer.json"
    fi
  fi
fi

if [[ $slim != 1 || -z ${DOC_ORI_ONNX:-} ]]; then
  if ! fetch_verified doc_ori.onnx "$OUT/doc_ori.onnx" "$DOC_ORI_SHA256" \
      "$DOC_ORI_RELEASE_URL" "$DOC_ORI_RELEASE_URL_FALLBACK"; then
    echo 'WARN: optional doc_ori.onnx unavailable, autorotate disabled' >&2
  fi
fi
if [[ $slim != 1 ]]; then
  cleanup
  echo '[fetch_release_models] baked:'
  find "$OUT" -type f -printf "  %-40p  %s bytes\n" | sort
fi
