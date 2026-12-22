#!/usr/bin/env bash
# Muse Glimmer 1.5 30B (EXL3 3.0bpw) 用の追加分を glimmer/overlay に組み立てる。先に上の階層の ./setup.sh を済ませておく。
# 上の bonsai_ext は書き換えない(写しに差分を当てる)。
set -euo pipefail
cd "$(dirname "$0")"
R=$(cd .. && pwd); PY=$R/venv/bin/python
mkdir -p src overlay pkgs extso

# 1. 自作の拡張の写し + Glimmer 用の差分
rm -rf overlay/bonsai_ext; cp -r "$R/bonsai_ext/src/bonsai_ext" overlay/
patch -s -p1 -d overlay < patches/bonsai_ext-glimmer.patch
cp ext/*.py overlay/bonsai_ext/

# 2. vllm-quantpack 0.1.19 + 差分(名前の対応2つと lm_head の切り方)
QP=224d53c2554e3bf06f9168128134bd341caa4fdd
[ -d src/quantpack ] || git clone -q https://github.com/jramirez-uab/vllm-quantpack.git src/quantpack
git -C src/quantpack checkout -q $QP
rm -rf overlay/vllm_quantpack; cp -r src/quantpack/vllm_quantpack overlay/
patch -s -p1 -d overlay < patches/vllm-quantpack-0.1.19-glimmer.patch

[ "${SKIP_BUILD:-0}" = 1 ] && exit 0

# 3. ExLlamaV3 1.7.5。torch 2.14 用の wheel が無いので計算部品を手元でビルドする(並列6で約10分)
uv pip install --python "$PY" --no-deps --target pkgs exllamav3==1.7.5 marisa-trie==1.4.2
export CUDA_HOME=$R/cuda130/nvidia/cu13 TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-12.0} MAX_JOBS=${MAX_JOBS:-6} NVCC_THREADS=1
export PATH=$CUDA_HOME/bin:$PATH TORCH_EXTENSIONS_DIR=$PWD/build
PYTHONPATH=pkgs "$PY" -c "from exllamav3 import ext"
# 完成品を直接読ませる。build/ を別の venv と共用すると、起動のたびに212個の作り直しが始まる
cp build/exllamav3_ext/exllamav3_ext.so "extso/exllamav3_ext$("$PY" -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
echo "done. 次は README の「重みと埋め込み」"
