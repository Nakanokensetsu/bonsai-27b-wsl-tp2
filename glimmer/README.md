# Muse Glimmer 1.5 30B(EXL3 3.0bit)を 12GB × 2 の vLLM 0.35 で動かす

[Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw) を、素の vLLM 0.35.0 とプラグインで動かすための追加分です。上の階層の Bonsai 用の一式はそのままで、写しに差分を当てて使います。

## 中身

| パス | 内容 |
|---|---|
| `patches/vllm-quantpack-0.1.19-glimmer.patch` | [vllm-quantpack](https://github.com/jramirez-uab/vllm-quantpack) への直し。重みの名前の対応2つと、lm_head を128列の境目で2枚に分ける処理 |
| `patches/bonsai_ext-glimmer.patch` | `bonsai_ext` への追加。Glimmer の埋め込みの SSD 置き、OSCAR KV の窓の表の一括更新、EXL3 の登録 |
| `ext/pad_full_skip.py` | 窓付きの層と全体を見る層が混ざるモデルで、縮めた KV と縮めない KV の置き場の大きさを揃える |
| `ext/parser_drop_cache.py` | 出力の解析器を作るたびに特別なトークン(2,044個)の正規表現をコンパイルしていたのを、使い回しにする。本家では [vllm#63161](https://github.com/vllm-project/vllm/pull/63161) で修正済み(0.35.0 には未収録) |
| `setup.sh` | 上の2つの差分を当てて `overlay/` に組み立て、ExLlamaV3 1.7.5 の計算部品をビルドする |
| `make_hot_ids.py` | 埋め込みのうち GPU に残す語を、手元の文章から選ぶ |
| `serve.sh` | 起動スクリプト |

## 手順

```bash
./setup.sh            # 上の階層の setup.sh(vLLM 0.35.0 と CUDA 13.0 のコンパイラ)
cd glimmer
./setup.sh            # ExLlamaV3 のビルドに約10分

# 重みと埋め込み
../venv/bin/hf download Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw --local-dir model
../venv/bin/python make_hot_ids.py model/tokenizer.json hot_ids.i32 4096 あなたの文章*.txt
../venv/bin/python ../ssd_embed/export_embed.py model embed_ssd hot_ids.i32

./serve.sh            # 初回は約3分、2回目からは約50秒
```

GPU に残す語の一覧は同梱していません。自分の会話から選んだものだからです。私の場合は4,096語で、出てくる語の8割が当たりました。

## 設定(serve.sh の環境変数)

| 変数 | 既定 | 内容 |
|---|---|---|
| `KV_BYTES` | 1017220301 | KV キャッシュの確保量(1枚あたり、約0.95GiB) |
| `SEQS` | 4 | 同時に処理する本数 |
| `CAPTURE` | `[1,2,4,8]` | CUDA グラフを撮る本数。`SEQS` に合わせる |
| `LEN` | `auto` | 最大の長さ。上の `KV_BYTES` だと 481,792 トークン |
| `KV` | `turboquant_k3v2_oscar` | 全体を見る13層の KV の形式(キー3bit・値2bit)。直近2,048トークンだけを見る39層は縮めない |

16人で使うとき: `KV_BYTES=2684354560 SEQS=16 CAPTURE=[1,2,4,8,16] ./serve.sh`

## 手元の実測

RTX 5070 12GB × 2(2枚目は PCIe x4)、WSL2、2026-12-22。`KV_BYTES=2684354560 SEQS=16`、300トークンずつの生成を2回。

| 同時 | 全体の速さ(待ち時間込み) | 最初の文字まで(最大) |
|---|---|---|
| 1 | 51〜55 tok/s | 0.08〜0.21秒 |
| 4 | 139〜140 tok/s | 0.29〜0.33秒 |
| 8 | 251〜254 tok/s | 0.32〜0.36秒 |
| 16 | 423〜441 tok/s | 0.49〜0.52秒 |

`parser_drop_cache` が無いと、16人のときの最初の文字は最大18.8秒、全体は162 tok/s でした。GPU の使用量は1枚で最大9.9GiB です。

## 注意

- vLLM 0.35.0 と vllm-quantpack 0.1.19 で確認しています。
- 手元で動かしているものと同じコードですが、まっさらな環境に `setup.sh` から入れ直しての確認はしていません。確認したのは、差分を当てた結果が手元のものと一致することと、プラグインと設定の読み込みまでです。
- ExLlamaV3 のビルド先(`build/`)を別の venv と共用しないでください。フォルダの場所が変わると212個の部品がすべて作り直しになります。`setup.sh` は完成品を `extso/` に写して直接読ませます。
- 画像入力は切っています(`--language-model-only`)。

## ライセンス

追加分は Apache-2.0 です。vllm-quantpack(Apache-2.0)への差分を含みます。OSCAR は [arXiv:2605.17757](https://arxiv.org/abs/2605.17757) の方法です。モデルの重みは配布元のライセンスに従ってください。
