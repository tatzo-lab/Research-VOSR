# 実行方法

GPU（T4 で確認）で動かします。記事の第3部の各節と、スクリプトは次のように対応します。

| 記事の節 | スクリプト | 内容 |
|---|---|---|
| 動作実験（動作確認） | `demo.py` | 写真4枚を3つのモデルで4倍にし、比較図を書き出す |
| メモリ、推論速度 | `benchmark.py` | 入力の一辺を64〜512px で変え、時間と GPU のピークメモリーを条件ごとの子プロセスで測定する |
| 動作実験（論文にないデータ） | `real_data.py` | 文字と棒グラフの画像で3つのモデルを比べ、25ステップのモデルでは `cfg_scale` を変える |

## 環境構築

このリポジトリの直下に公式実装をクローンし、`download.py` で重みを `VOSR/preset/ckpts/` に取得します。

```bash
git clone https://github.com/cswry/VOSR.git
git -C VOSR checkout 516f292b99cf23c76fdc33351e86dc4f97711fe8
pip install -r Scripts/requirements.txt
cd Scripts && python download.py
```

公式実装の場所は環境変数 `VOSR_REPO`（既定値はこのリポジトリの直下の `VOSR/`）で変えられます。

## 実行

`Scripts/` で実行します。

```bash
python demo.py
python benchmark.py
python real_data.py
pip install -r requirements-api.txt
python -m pytest src/tests -q
```

記事の画像は `../docs/images/` に、表と出力画像は `exp/`（git の管理外）に書き出します。入力画像はその都度作るので、`data/` はありません。

## 構成

| 層 | 内容 | 依存 |
|---|---|---|
| `src/schemas/` | 推論の指定（`InferParams`）、実験の設定と結果、API の型 | なし |
| `src/dataset/` | 画像のデコード、bicubic での拡大、テンソル化、実験の入力の生成 | なし |
| `src/model/` | 重みの取得、公式実装のモジュールでのモデルの組み立て、2つの条件の作成、推論、色合わせ | `schemas`、`dataset` |
| `src/evaluation/` | PSNR／SSIM（Y チャンネル）、時間とピークメモリーの計測 | なし |
| `src/reporting/` | PNG への変換、比較図、Markdown の表 | なし |
| `src/api/` | FastAPI による配信 | 上記すべて |

別のモデルに差し替えるときは、`src/model/` と `src/api/deps.py` の `build_pipeline()` を書き換えます。

## API

```bash
cd Scripts
VOSR_API_MODEL=VOSR_0.5B_os uvicorn src.api.app:app --port 8000
curl -X POST -F file=@input.png "http://localhost:8000/infer" -o out.png
```

| エンドポイント | 内容 | モデル |
|---|---|---|
| `GET /health` | 読み込んだモデル名とデバイス | 要 |
| `POST /normalize` | bicubic で拡大した入力（PNG） | 不要 |
| `POST /preprocess` | DINOv2 に渡す 448px の画像（PNG） | 不要 |
| `POST /infer` | 超解像の結果（PNG）。25ステップのモデルでは `cfg_scale` を指定できる | 要 |
| `POST /visualize` | 画像を横に並べた比較図（PNG） | 不要 |

画像を返すエンドポイントは、幅と高さを `X-Width` と `X-Height` のヘッダーに入れます。入力の一辺は512px までです。

## ライセンス

- 公式実装（cswry/VOSR）と重み（huggingface.co/CSWRY/VOSR）：Apache License 2.0
- DINOv2（facebookresearch/dinov2）：Apache License 2.0
- 入力の写真：scikit-image の astronaut、rocket、hubble_deep_field（パブリックドメイン）、coffee（CC0）
- 文字と棒グラフの画像：`src/dataset/samples.py` で生成（フォントは matplotlib に含まれる DejaVu Sans）

記事：[../docs/VOSR.md](../docs/VOSR.md)
