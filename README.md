# bonsai-27b-wsl-tp2

**Ternary-Bonsai-2.5-27B**(27B、3値の重み。2026-11-24 公開の公式 2.5 を vLLM 形式に変換し、さらに 1.75bpw の PTQ1_0 に無損失で詰め直した [nakanokensetsu/Ternary-Bonsai-2.5-27B-vllm-PTQ1](https://huggingface.co/nakanokensetsu/Ternary-Bonsai-2.5-27B-vllm-PTQ1))を、**12GB の GPU 2枚**(RTX 5070 × 2、WSL2)で、**素の vLLM 0.35.0** とプラグインで動かすための一式です(vLLM 本体は書き換えません)。

- OpenAI 互換 API(思考・ツール呼び出し・画像入力)
- 文脈 131,072 トークン、同時 24 本
- 単独 約95 tok/s、16本同時で合計 約470 tok/s(1本あたり約32)、24本同時で合計 約470 tok/s(1本あたり約21)(手元の実測・vLLM 0.34.0)
- 2026-11-25: Bonsai 2.5 に切り替え、プロファイルで見つけた3点(GDN `in_proj_ba` の列優先化・MTP ヘッドの FP8 化・小さい prefill の展開なし int8 GEMM)を既定で有効化。単独 107〜114 tok/s(思考あり3問、手元)。同時数を変えた測定は Bonsai 2 のときの値のまま
- 2026-12-04: 重みの既定を PTQ1_0(3値を1バイトに5個、1.75bpw)に変更。2bit版と出力は完全一致(8問で本文・logprob とも)、KV プール 45.0万→54.3万トークン(+21%)、単独 +10%、8本 +2%、16本 +3%、長文の読み込みは同等(手元・vLLM 0.34.0)。スケジューラの1ステップ上限に生成中の行も数える `VLLM_STEP_CAP_INCL_DECODE=1` を既定に。従来の2bit版は `MODEL=2.5-2bit ./model/prepare_model.sh`
- 2026-12-10: vLLM 0.35.0 に更新(torch は同じ 2.14.0+cu130)。手元の比較(0.34→0.35): 正答 17→18/20、単独 107→104、8本 404→394 tok/s、4万トークンの読み込み 36.1→33.1秒、KV プール -6%。あわせて KV 退避の RAM を 8GB、`--max-num-inflight-kv-loads 4`、`VLLM_SOLO_LPT=512` に。要求ごとに使う日本語の混ざり防止と FreeKV 方式の選択読みを追加

解説記事: [12GBのGPU2枚で27BのLLMを24人同時に使う(Qiita)](https://qiita.com/nakanokensetsu/items/66e136acefd5a54b2f1d)
Bonsai 2.5 への切り替えと高速化: [公式「Ternary-Bonsai-2.5-27B」をvLLMで動かす(Qiita)](https://qiita.com/nakanokensetsu/items/fbf674ba7285f5505d49)
PTQ1_0 への詰め直し: [PTQ1_0版の重みをHFで公開(Qiita)](https://qiita.com/nakanokensetsu/items/e3aeca8d8ddc72677496)

## 中身

| パス | 内容 |
|---|---|
| `setup.sh` | venv 作成 → vLLM 0.35.0 → `bonsai_ext` → プラグインのフォークを入れる |
| `requirements-lock.txt` | 動作確認した環境のパッケージの版(vLLM 0.35.0、torch 2.14.0+cu130 など約200個)をすべて固定 |
| `bonsai_ext/` | vLLM のプラグイン(`vllm.general_plugins`)。OSCAR KV(回転+低ビット)、優先度による追い出し(`--scheduler-cls`)、prefill のステップ上限、埋め込みの SSD 化、ビジョンタワーの RAM 退避、WSL2 での KV 退避の修正、SSD の KV を使うたびに更新時刻を付け直す処理、TurboQuant 高速化([vllm#53060](https://github.com/vllm-project/vllm/pull/53060)・[#53410](https://github.com/vllm-project/vllm/pull/53410) の移植)、VRAM の記録(`--worker-cls`)、日本語の混ざり防止(要求ごと)、長文の生成で KV の一部だけを読む FreeKV 方式(要求ごと) |
| `model/prepare_model.sh` | 重み(2.5 の PTQ1_0 版、ビジョンタワー・MTP ヘッド込み)のダウンロード+埋め込みの書き出し。`MODEL=2.5-2bit` で2bit版、`MODEL=2` で旧 Bonsai 2(ビジョンタワー追加+[日本語で学習し直した MTP ヘッド](https://huggingface.co/nakakennnn/Ternary-Bonsai-2-27B-MTP-ja))|
| `serve.sh` | 起動スクリプト。機能はすべて環境変数でオン/オフ |
| `kvcache_prune.sh` | SSD に退避した KV の掃除(vLLM は自分では消さない)。`serve.sh` が10分ごとに実行 |
| `script_ban/` | 指定した文字種(キリル文字など)を出さない logits processor |
| `ssd_embed/` | 埋め込みを SSD に置くための書き出しスクリプトと、GPU に残す語の一覧 |
| `glimmer/` | Muse Glimmer 1.5 30B(EXL3 3.0bit)を同じ環境で動かすための追加分。説明は [glimmer/README.md](glimmer/README.md) |
| `turboquant_ext/` | (任意)`turboquant_4bit_nc` を使う場合の CUDA 高速経路(`bonsai_ext` に入る) |

プラグイン: [Nakanokensetsu/bonsai-vllm](https://github.com/Nakanokensetsu/bonsai-vllm/tree/bonsai-tp2-wsl)(`bonsai-tp2-wsl` ブランチ)。[fraserprice/bonsai-vllm](https://github.com/fraserprice/bonsai-vllm) のフォークで、TP=2 対応・int8 prefill・dp4a decode・int8 AllReduce・PTQ1_0 の読み込みを足したものです。

## 動作確認した環境

| 項目 | 内容 |
|---|---|
| GPU | RTX 5070 12GB × 2(sm_120) |
| OS | Windows 11 + WSL2(Ubuntu)、RAM 64GB を WSL に割り当て |
| ドライバ | CUDA 13.0 対応の NVIDIA ドライバ(Windows 側) |
| Python | 3.12(uv が用意する) |

ほかの GPU では未確認です。sm_120 以外では `TORCH_CUDA_ARCH_LIST` を変えてください。

## 手順

```bash
git clone https://github.com/Nakanokensetsu/bonsai-27b-wsl-tp2.git
cd bonsai-27b-wsl-tp2
./setup.sh                  # 15〜30分(ダウンロード約8GB)
./model/prepare_model.sh    # 重み 約10GB
./serve.sh                  # 初回は 3〜5 分(カーネルのコンパイルと CUDA グラフ)
```

`Application startup complete.` が出たら、別のターミナルで:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bonsai-27b","messages":[{"role":"user","content":"17×23は?"}]}' | python3 -m json.tool
```

## 機能のオン/オフ(serve.sh の環境変数)

| 変数 | 既定 | 内容 |
|---|---|---|
| `KV` | `turboquant_k3v2_oscar` | KV の形式。`turboquant_k2v2_oscar`(さらに小さい、数学で精度低下)/`turboquant_4bit_nc`/`auto` |
| `MEM` | 0.72 | GPU メモリの割合。画面表示と兼用の GPU では下げる |
| `SEQS` | 24 | 同時に処理する本数 |
| `PRISM_AR_INT8` | 1 | prefill の AllReduce を int8 で |
| `VLLM_STEP_CAP_INCL_DECODE` | 1 | prefill の1ステップ上限(256)に生成中の行も含める。GEMM は128行単位なので、256→272行になると線形層が約3割遅くなるのを防ぐ |
| `VLLM_SOLO_LPT` | 512 | ほかに誰もいないときの長文の1ステップの読み込み量。途中に来た短い要求を待たせにくい(0.35 で 256〜1584 を測って決めた値)。起動中も `/dev/shm/bonsai_sched.json` で変えられる |
| `BONSAI_JA_GUARD` | 1 | 日本語の混ざり防止を組み込む。使うのは `"vllm_xargs": {"ja_guard": 1}` を付けた要求だけ([skill-bridge/qwen4-ja-clean](https://github.com/skill-bridge/qwen4-ja-clean)、Apache-2.0 の移植) |
| `BONSAI_FREEKV` | 1 | 長文の生成で KV を選んで読む計算を組み込む。使うのは `"vllm_xargs": {"freekv_tokens": 2048}` などを付けた要求だけ |
| `VLLM_PRIO_PREEMPT` | 1 | `priority` の小さい要求が待っていたら、実行中の大きい要求を追い出す |
| `VLLM_SSD_EMBED_DIR` | `./embed_ssd` | 空にすると埋め込みを全部 GPU に置く |
| `KV_OFFLOAD` | 1 | GPU から追い出された KV を RAM → SSD(`./kvcache_ssd`)に退避 |
| `KV_OFFLOAD_RAM_GB` | 8 | 退避の RAM の段。2 だと高負荷時に SSD から上げた KV が読み戻し前に追い出され、エンジンが止まりました(`Chunk ... not found in cache`) |
| `KV_INFLIGHT` | 4 | RAM/SSD から読み戻した KV を抱えて待てる要求の上限(`--max-num-inflight-kv-loads`、[vllm#65938](https://github.com/vllm-project/vllm/issues/65938) の詰まり回避)。0 で vLLM の既定 |
| `KV_PRUNE_CAP_GB` | 100 | SSD の KV の上限。超えたら最後に使ったのが古い順に消す(`KV_PRUNE=0` で掃除しない) |
| `KV_PRUNE_AGE_MIN` | 120 | これだけの分数使われていない KV は消す |
| `GDN_PREFILL` | `triton` | GDN 層の prefill カーネル。`flashinfer` は要求ごとに途中保存の枠を取るため、手元では KV プールが約9%減り、速度は同じでした |
| `TEMPLATE` | なし | チャットテンプレート。私は [froggeric/Qwen-Fixed-Chat-Templates](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) を使っています |

要求ごとの優先度は、リクエストの JSON に `"priority": 0`(小さいほど先)を入れます。文字種の禁止は `"vllm_xargs": {"ban_scripts": "cyr,arab,thai,hangul,han_simp"}` です。

## 注意

- 非公式です。Prism ML・vLLM プロジェクトとは関係ありません。
- `bonsai_ext` は vLLM **0.35.0 で確認**しています。一部は vLLM 内部のモジュールを差し替えるため、ほかの版では動かない可能性があります。
- vLLM 0.34.0 の版は [`v0.34` タグ](https://github.com/Nakanokensetsu/bonsai-27b-wsl-tp2/tree/v0.34)、vLLM 0.32.0 にパッチを当てる旧版は [`v0.32` タグ](https://github.com/Nakanokensetsu/bonsai-27b-wsl-tp2/tree/v0.32)にあります。
- 2026-12-04 以降の変更(PTQ1_0 既定化・vLLM 0.35.0 など)は、手元の本番(同じコード・同じ重み)で動かして測ったものです。まっさらな環境に `setup.sh` から入れ直しての確認はしていません。
- `bonsai_ext/langfix.py`(言語別の出力補正)はコードだけで、判定の重み(`data/langfix.safetensors`)は同梱していません(社内の利用データを使って作ったため)。`BONSAI_LANGFIX` は既定で切です。
- 出力が素の vLLM と完全に一致するかは確認していません。量子化(KV・int8)による差があります。

## ライセンス

Apache-2.0。vLLM(Apache-2.0)由来のファイル(`bonsai_ext/src/bonsai_ext/vendor/`)と、vllm#53060・#53410 由来のコード、[skill-bridge/qwen4-ja-clean](https://github.com/skill-bridge/qwen4-ja-clean)(Apache-2.0)由来の日本語ガードと語の分類表(`bonsai_ext/src/bonsai_ext/ja_guard.py`・`data/ja_guard_meta.json`)を含みます。モデルの重みは各配布元のライセンスに従ってください。
