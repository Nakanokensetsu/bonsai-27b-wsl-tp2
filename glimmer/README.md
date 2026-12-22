# Muse Glimmer 1.5 30B(EXL3 3.0bit)を 12GB × 2 の vLLM 0.35 で動かす

[Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw) を、素の vLLM 0.35.0 とプラグインで動かすための追加分です。上の階層の Bonsai 用の一式はそのままで、写しに差分を当てて使います。

## 中身

| パス | 内容 |
|---|---|
| `patches/vllm-quantpack-0.1.19-glimmer.patch` | [vllm-quantpack](https://github.com/jramirez-uab/vllm-quantpack) への直し。重みの名前の対応2つと、lm_head を128列の境目で2枚に分ける処理 |
| `patches/bonsai_ext-glimmer.patch` | `bonsai_ext` への追加。Glimmer の埋め込みの SSD 置き、OSCAR KV の窓の表の一括更新、EXL3 の登録、長い資料と短い質問の読む順番と、人数で先読みの長さを変える処理(`scheduler.py`) |
| `ext/pad_full_skip.py` | 窓付きの層と全体を見る層が混ざるモデルで、縮めた KV と縮めない KV の置き場の大きさを揃える |
| `ext/parser_drop_cache.py` | 出力の解析器を作るたびに特別なトークン(2,044個)の正規表現をコンパイルしていたのを、使い回しにする。本家では [vllm#63161](https://github.com/vllm-project/vllm/pull/63161) で修正済み(0.35.0 には未収録) |
| `ext/dflash_ssd_embed.py` | 先読み(DFlash2)を、SSD に置いた埋め込みと GPU 2枚で使うためのつなぎ。`draft/` を置いたときだけ動く |
| `warmup.py` | 起動直後に人数と長さの組み合わせをひと通り流す。OSCAR のカーネルは組み合わせごとに初回だけコンパイルされ、その間は全員の出力が約3秒止まるため |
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

先読みも使うときは、4bit の先読みモデル(1.74GB)を `draft/` に置きます。あれば自動で使い、`DRAFT= ./serve.sh` で切れます。

```bash
../venv/bin/hf download nchapman/Muse-Glimmer-1.5-30B-DFlash2-W4A16-HGPTQ \
  --revision 5d3903d44e132335de602e53be022ca37e27a3c3 --local-dir draft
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
| `PRISM_AR_INT8` | 1 | 192行以上をまとめて読むとき、GPU 間の足し合わせを8bitで送る([bonsai-vllm](https://github.com/Nakanokensetsu/bonsai-vllm/tree/bonsai-tp2-wsl) の部品)。1トークンずつ書くときは16bitのまま |
| `VLLM_STEP_PREFILL_CAP` / `VLLM_PREFILL_EVERY` | 512 / 10 | 誰かが書いている間、長い資料は10回に1回、512トークンずつ読む。`1024` / `3` にすると資料は早く読めるが、書いている人は6トークン/秒まで落ちる |
| `VLLM_SMALL_PROMPT` | 384 | 残りがこれ以下の質問は間引かずに毎回通す |
| `VLLM_CAP_BACKLOG` | 60000 | 未読の合計がこれを超えたら、間引かずに全力で読む |
| `VLLM_SRPT_IDLE` | 1 | 誰も書いていないときも、短い順に読む |
| `SERVED_NAME` | `glimmer` | API で使うモデル名(以前の `NAME` は、WSL が自動で入れる PC 名とぶつかるため変更) |
| `DRAFT` | `draft/` | 先読みモデルの場所。空にすると先読みなし |
| `VLLM_SPEC_BY_BATCH` | `2:5,9:3,16:0` | 先読みの長さ。2人まで5トークン、9人まで3トークン、それより多ければなし |
| `WARMUP` | 1 | 起動後の慣らし(約1分)。結果は `warmup.log` |

先読みを使うときは既定が `KV_BYTES=1610612736 SEQS=16 CAPTURE=[1,2,4,8,16] BLOCK=384` に変わります。`BLOCK` は KV キャッシュの1ページのトークン数で、先読み側の層は128だと入りません。

先読みなしの16人で使うとき: `DRAFT= KV_BYTES=2684354560 SEQS=16 CAPTURE=[1,2,4,8,16] ./serve.sh`

## 手元の実測

RTX 5070 12GB × 2(2枚目は PCIe x4)、WSL2、2026-12-22。先読みなし、`KV_BYTES=2684354560 SEQS=16`、300トークンずつの生成を2回。

| 同時 | 全体の速さ(待ち時間込み) | 最初の文字まで(最大) |
|---|---|---|
| 1 | 55 tok/s | 0.08秒 |
| 4 | 145 tok/s | 0.25〜0.26秒 |
| 8 | 259〜262 tok/s | 0.34〜0.35秒 |
| 16 | 416〜418 tok/s | 0.59〜0.71秒 |

`parser_drop_cache` が無いと、16人のときの最初の文字は最大18.8秒、全体は162 tok/s でした。GPU の使用量は1枚で最大10.3GiB です。

長い資料(1人約8,000トークン、別々の内容)を同時に渡したとき、最初の文字まで(中央 / 最大):

| 同時 | 16bit・到着順 | 8bit・到着順 | 8bit・書いている人を優先(既定) |
|---|---|---|---|
| 1 | 5.5秒 | 3.7秒 | 3.6秒 |
| 4 | 18.6 / 19.3秒 | 13.5 / 14.1秒 | 24.9 / 32.5秒 |
| 16 | 47.2 / 77.1秒 | 35.4 / 61.1秒 | 32.4 / 85.8秒 |

既定の設定は、書いている人の速さ(2→22トークン/秒)と短い質問の待ち(9.6→0.4秒)を優先します。全員が長い資料を渡す使い方なら `VLLM_STEP_PREFILL_CAP=0 VLLM_SRPT_IDLE=0` のほうが早く終わります。

### 先読み(DFlash2)

2026-12-23。同じ起動のまま、先読みなしとありを交互に測った全体の速さ:

| 同時 | なし | あり | 長さ |
|---|---|---|---|
| 1 | 54 tok/s | 79〜145 tok/s(4回の平均 約105) | 5 |
| 4 | 139 tok/s | 204 tok/s | 3 |
| 8 | 243 tok/s | 271 tok/s | 3 |
| 12 | 312 tok/s | 271 tok/s | 3 |
| 16 | 386 tok/s | 294 tok/s | 3 |

12人からは逆に遅くなるので、既定では10人以上で先読みを止めます。

- GPU は1枚あたり約1.06GiB 多く使います。`KV_BYTES` 1.5GiB で、最大は約10.8GiB でした。
- 16人では先読みを止めていても、入れていないときより全体が約4%遅く(415→397 tok/s)、最初の文字の最大は0.9秒から1.6秒に延びました。
- 起動は52秒から79秒になります。設定を変えた初回は約4分です。
- `SEQS` を16以外にした先読みは試していません(3以上が必要です)。

## 注意

- vLLM 0.35.0 と vllm-quantpack 0.1.19 で確認しています。
- 手元で動かしているものと同じコードですが、まっさらな環境に `setup.sh` から入れ直しての確認はしていません。確認したのは、差分を当てた結果と、起動の引数・環境変数が手元のものと揃うことまでです。
- ExLlamaV3 のビルド先(`build/`)を別の venv と共用しないでください。フォルダの場所が変わると212個の部品がすべて作り直しになります。`setup.sh` は完成品を `extso/` に写して直接読ませます。
- 画像入力は切っています(`--language-model-only`)。

## ライセンス

追加分は Apache-2.0 です。vllm-quantpack(Apache-2.0)への差分を含みます。OSCAR は [arXiv:2605.17757](https://arxiv.org/abs/2605.17757) の方法です。モデルと先読みモデルの重みは配布元のライセンスに従ってください。
