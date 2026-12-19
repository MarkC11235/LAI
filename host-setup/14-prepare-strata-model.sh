#!/usr/bin/env bash
# Prepare the existing four-shard Flash-Next IQ4_XS and verified runtime draft.
# Undo by retiring ~/models/strata/flash-next-iq4-xs after stopping the trial.
# No downloads, changes to GGUFs, or model launches.
set -euo pipefail

root="${STRATA_ROOT:-$HOME/strata/4f07a6b182}"
trial="${STRATA_TRIAL:-$HOME/.local/share/ai-box/home/.local/share/lai/strata-trial}"
models="${STRATA_MODELS:-$HOME/models}"
dest="$models/strata/flash-next-iq4-xs"
prefix="$models/Qwen3.8-Flash-Next/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS"
for shard in 1 2 3 4; do
    file="$prefix-0000$shard-of-00004.gguf"
    [[ -s "$file" ]] || { echo "Missing shard $file" >&2; exit 1; }
done
verify_draft() {
    (cd "$1" && sha256sum --check <<'SUM'
c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a  dense.bin
991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd  dense.txt
09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f  experts.bin
SUM
    )
}
if [[ -d "$dest" ]]; then
    verify_draft "$dest/rt"
    test -s "$dest/pack/native_experts.txt"
    test -s "$dest/pack/tokenizer/tokenizer.json"
    echo "Already prepared in $dest"
    exit 0
fi
test -x "$root/env/bin/python" || { echo "Run 13-install-strata.sh first" >&2; exit 1; }
mkdir -p "$models/strata"
stage=$(mktemp -d "$models/strata/.prepare.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/rt"
cp "$trial"/draft/rt/{dense.bin,dense.txt,experts.bin} "$stage/rt/"
verify_draft "$stage/rt"
"$root/env/bin/python" "$root/src/terminal/tools/iq_pack.py" \
    --gguf "$prefix-00001-of-00004.gguf" --out "$stage/pack" --compat-bf16
test -s "$stage/pack/native_experts.txt"
test -s "$stage/pack/tokenizer/tokenizer.json"
mv -T "$stage" "$dest"
trap - EXIT
echo "Prepared $dest"
