# DINOv2の特徴で画像を高解像度にするVOSR

## 論文概要

| 項目 | 内容 |
|---|---|
| 論文 | VOSR: A Vision-Only Generative Model for Image Super-Resolution |
| 著者所属 | The Hong Kong Polytechnic University、OPPO Research Institute |
| 学会 | CVPR 2026 |
| リンク | https://arxiv.org/abs/2604.03225 |

画像のデータで学習した生成型の超解像モデル VOSR を読み、公開された重みを T4 GPU で推論しました。

## 3行まとめ

- **背景と課題：** 生成型の超解像では T2I モデルの流用が中心で、DiT4SR は約214億パラメータあります。
- **提案手法と成果：** DINOv2 の特徴を条件にし、条件を渡した予測と入力を弱めた予測を組み合わせて、拡散モデルを画像のデータでゼロから学習しました。T2I 流用の代表的な手法の1/10未満の学習コストで、知覚品質の指標は同等以上でした。
- **対象読者：** メモリー15GB の GPU（T4）で、写真を4倍に高解像度化したい方向けです。

## 第1部：落合フォーマット

### 技術名

VOSR（Vision-Only Super-Resolution）です。2026年4月に arXiv で公開され、CVPR 2026 に採択されました。低解像度の画像から、入力に忠実な高解像度の画像を生成する手法です。

### 何がすごいのか

| 項目 | SeeSR（T2I 流用・多段） | VOSR-1.4B-ms |
|---|---|---|
| パラメータ数 | 2,510M | 1,742.9M |
| 出力 512px の時間（A100） | 3.943秒 | 2.114秒 |
| LSDIR の MUSIQ | 72.40 | 74.03 |

テキストと画像の事前学習なしで、画像のデータで学習した拡散モデルが、T2I 流用の手法を上回る知覚品質を出しています。

### 技術のキモ

テキストの代わりに、入力から取った DINOv2 の特徴を cross-attention で渡します。classifier-free guidance（CFG）は、条件を渡した予測と、条件を外した予測を組み合わせます。VOSR は、条件を外した予測の代わりに、入力の潜在を弱めて DINOv2 の特徴を外した予測を使います。入力の情報が残るので、2つの予測の差を大きく足すほど、出力が入力に近づきます。

### 何に使えるのか

論文は、実際のカメラで撮った低解像度の画像（RealSR）と、画面をスマートフォンで撮り直した画像（ScreenSR）の高解像度化で評価しています。

## 第2部：論文解説

### 背景

超解像は、劣化した低解像度の画像から高解像度の画像を復元する技術です。2023年以降の生成型の超解像は、Stable Diffusion などの T2I モデルを流用し、入力に合わせて生成させる方式が中心です。

### 目的

テキストと画像の事前学習なしに、画像のデータで学習した生成モデルで T2I 流用の超解像に並ぶ品質を出すことです。テキストにそろえた特徴は位置の情報が粗く、学習と推論のコストも大きくなります。

### 既存技術

| 系統 | 多段 | 1ステップ |
|---|---|---|
| 画像のデータで学習 | ResShift | SinSR |
| T2I を流用 | StableSR、PASD、SeeSR、DiT4SR | OSEDiff、PiSA-SR |

T2I 流用の手法は、プロンプトや ControlNet のような追加のモジュールで入力を生成器に伝えます。汎用の生成器を入力に従わせる作りなので、生成と忠実な復元が両立しにくくなります。

### 提案技術

性能を変える要素は、DINOv2 の特徴と、入力を弱めた予測の2つです。Ablation では、DINOv2 の特徴を外すと RealSR の MUSIQ が4.49下がりました。入力を弱めた予測を通常の CFG に替えると、LSDIR の MUSIQ は18.48下がります。

VOSR は latent diffusion のモデルです。高解像度の画像の潜在 $z_0$ とノイズ $z_1$ を結ぶ速度 $v_t = z_1 - z_0$ を予測します。条件は次の2つです。

| 条件 | 中身 | 渡し方 |
|---|---|---|
| 入力の潜在 $c_{str}$ | 出力サイズに拡大した入力を、同じ VAE で潜在に変えたもの | ノイズの潜在に連結する |
| DINOv2 の特徴 $c_{sem}$ | 入力を DINOv2 に通した特徴 | cross-attention で渡す |

劣化が強いと、入力の潜在からは何が写っているかを1つに決められません。DINOv2 の特徴がその手がかりを与え、テキストを経由しないので入力の位置と対応したまま渡せます。

通常の CFG は、条件を外した予測を使います。ゼロから学習する超解像では、この予測のために汎用の画像生成を一から学ぶことになり、学習がうまく進みません。

VOSR はこの予測を、入力の潜在に係数 $\alpha$ を掛けて弱め、DINOv2 の特徴を外した予測に置き換えます。これが入力を弱めた予測です。学習時は $\alpha$ をステップごとに0.05から0.25の範囲でランダムに選び、2つの予測を同じモデルで学習します。推論時は次の式で合成します。

$$v_{cfg} = v_{pcond} + s\,(v_{cond} - v_{pcond})$$

$s=0$ なら入力を弱めた予測、$s=1$ なら条件をすべて渡した予測です。T2I 流用の手法とは向きが逆で、$s$ を上げるほど入力に忠実になり、下げるほど入力にない細部を描きます。

25ステップのモデル（-ms）を教師にして、1ステップのモデル（-os）に蒸留します。補助の損失は recursive consistency 方式です。

| | VOSR-0.5B | VOSR-1.4B |
|---|---|---|
| 拡散モデル | LightningDiT、幅1024、28層 | LightningDiT、幅1536、36層 |
| VAE | SD2.1 の VAE と軽量デコーダー | Qwen-Image の16チャネルの VAE |
| 特徴を取るモデル | DINOv2-Base | DINOv2-Large |

### 実験

学習データは、Web から集めて絞り込んだ約1億枚の画像に、Real-ESRGAN の劣化をかけたものです。

| 評価データ | 内容 |
|---|---|
| LSDIR | 検証用の250枚に、学習と同じ劣化をかけたもの |
| RealSR | 実際のカメラで撮った低解像度と高解像度の組 |
| ScreenSR | 著者が作った130組。高画質の画像を画面に表示してスマートフォンで撮り直したもの |

LSDIR と RealSR は、512px の正解から 128px の入力を作ります。

| データ | 手法 | 種類 | PSNR | LPIPS | MUSIQ |
|---|---|---|---|---|---|
| LSDIR | SeeSR | T2I・多段 | 19.14 | 0.4180 | 72.40 |
| LSDIR | ResShift | 画像のみ・多段 | 19.87 | 0.4784 | 59.13 |
| LSDIR | VOSR-1.4B-ms | 画像のみ・多段 | 19.39 | 0.3857 | 74.03 |
| LSDIR | PiSA-SR | T2I・1ステップ | 19.69 | 0.3758 | 70.89 |
| LSDIR | VOSR-0.5B-os | 画像のみ・1ステップ | 19.39 | 0.3888 | 72.42 |
| RealSR | SeeSR | T2I・多段 | 25.15 | 0.3007 | 69.82 |
| RealSR | VOSR-1.4B-ms | 画像のみ・多段 | 25.29 | 0.2961 | 70.47 |

LSDIR の多段の手法では、VOSR-1.4B-ms の LPIPS、DISTS、AFINE-FR、MUSIQ が比較した中で良い値でした。

速度は A100、バッチサイズ1、FP16、出力 512px の条件です。

| 手法 | パラメータ数 | 時間 |
|---|---|---|
| VOSR-0.5B-ms | 619.4M | 1.226秒 |
| VOSR-1.4B-ms | 1,742.9M | 2.114秒 |
| SeeSR | 2,510M | 3.943秒 |
| DiT4SR | 21,380M | 12.550秒 |
| VOSR-0.5B-os | 620.7M | 0.094秒 |
| OSEDiff | 1,760M | 0.104秒 |
| PiSA-SR | 1,290M | 0.091秒 |

Ablation は、VOSR-0.5B を 512px で10万ステップ学習した設定です。

| 比較 | データ | LPIPS | MUSIQ |
|---|---|---|---|
| DINOv2 の特徴なし | RealSR | 0.3011 | 63.74 |
| 特徴を CLIP に替える | RealSR | 0.2788 | 63.82 |
| DINOv2 の特徴 | RealSR | 0.2872 | 68.23 |
| CFG なし | LSDIR | 0.3752 | 67.29 |
| 通常の CFG | LSDIR | 0.4053 | 50.78 |
| 入力を弱めた予測 | LSDIR | 0.3772 | 69.26 |

通常の CFG では、条件を外した予測が十分に学習されず、2つの予測の差の向きが不安定になりました。論文の図では、VOSR-1.4B-ms で $s$ を上げると、LPIPS が上がって MUSIQ が下がります。

## 第3部：動かしてみた

公開された重みのうち3つを、T4 GPU で推論しました。VOSR-0.5B-ms、VOSR-0.5B-os、VOSR-1.4B-os です。

### 環境構築と実装

| 項目 | 内容 |
|---|---|
| GPU | NVIDIA Tesla T4（15GB）、ドライバー 580.82.07、CUDA 13.0 |
| CPU とメモリー | Intel Xeon 2.00GHz の2コア、12GB |
| OS と Python | Ubuntu 24.04.5 LTS、Python 3.13.18 |
| 主なライブラリと精度 | torch 2.14.1+cu130、diffusers 0.35.0、timm 1.0.11、einops 0.8.0、fairscale 0.4.13。公式実装の既定値の FP32 |

```bash
# このリポジトリを取得し、直下に公式実装をコミットを固定してクローンする
git clone https://github.com/tatzo-lab/Research-VOSR.git
cd Research-VOSR
git clone https://github.com/cswry/VOSR.git
git -C VOSR checkout 516f292b99cf23c76fdc33351e86dc4f97711fe8
# 依存パッケージを入れる。torch と torchvision は CUDA 13.0 用のホイールを使う
pip install -r Scripts/requirements.txt
# 重みを Hugging Face から、DINOv2 を torch.hub から、公式実装の preset/ckpts/ に取得する。DINOv2 は xFormers の警告を出すが、推論は進む
cd Scripts && python download.py
```

公式実装の関数でモデルを組み立て、拡大した入力から2つの条件を作ってサンプリングし、画像にデコードします。

```python
import os
import time

import numpy as np
import torch

from src.dataset import bicubic_upsample, make_pair, to_model_tensor
from src.evaluation import psnr_y
from src.model import VOSRUpscaler, count_params, load_vosr
from src.model.postprocess import decode, to_image
from src.model.preprocess import build_conditions
from src.schemas import InferParams

REPO = os.environ.get("VOSR_REPO", "../VOSR")  # 公式実装をクローンした場所

# 25ステップのモデルを読み込み、入力の潜在（拡大した入力を VAE に通したもの）と DINOv2-Base の特徴を作る
# 公式実装は重みを strict=False で読み込むので、欠けたキーと余ったキーの件数を表示する
bundle = load_vosr("VOSR_0.5B_ms", REPO)
print(f"DiT {count_params(bundle.dit) / 1e6:.1f}M, missing {len(bundle.missing_keys)}, unexpected {len(bundle.unexpected_keys)}")

gt, lr = make_pair("astronaut")                     # 正解と入力
ref = bicubic_upsample(lr, 4)                       # 入力を4倍に拡大
lq = to_model_tensor(ref, bundle.device)            # 値域を [-1, 1] にする
c_str, c_sem, stats = build_conditions(bundle, lq)  # 入力の潜在と DINOv2 の特徴
print("c_str", tuple(c_str.shape), "c_sem", [tuple(f.shape) for f in c_sem])
# DiT 485.6M, missing 0, unexpected 0
# c_str (1, 4, 48, 48) c_sem [(1, 1024, 768)]

# 式(2)の s を指定して25ステップでサンプリングする。各ステップで、条件をすべて渡した予測と入力を弱めた予測を、同じバッチで計算して合成する
bundle.vosr.cfg_scale = 0.5                         # 式(2)の s
torch.manual_seed(42)
latent = bundle.vosr.sample_multistep_fm(bundle.dit, c_str, n_steps=25, venc_fea=c_sem)
sr = to_image(bundle, decode(bundle, latent, stats), ref)
sr.save("astronaut_s0.5.png")
print(f"PSNR(Y) {psnr_y(sr, gt):.2f}")
# PSNR(Y) 20.41

# 同じ処理をまとめた VOSRUpscaler。シードが同じなら画素まで一致する。s を変えた出力もここで作る
up = VOSRUpscaler(bundle)
same = up.upscale(lr, InferParams(model="VOSR_0.5B_ms", cfg_scale=0.5))
print("max diff", np.abs(np.asarray(same, dtype=int) - np.asarray(sr, dtype=int)).max())
for s in (-0.5, 2.0):
    up.upscale(lr, InferParams(model="VOSR_0.5B_ms", cfg_scale=s)).save(f"astronaut_s{s}.png")
# max diff 0

# 1ステップのモデル。2つの予測を組み合わせた結果を蒸留で学習していて、推論は条件をすべて渡した予測を1回計算する
del up, bundle
torch.cuda.empty_cache()
up1 = VOSRUpscaler(load_vosr("VOSR_0.5B_os", REPO))
up1.upscale(lr, InferParams(model="VOSR_0.5B_os"))  # 1回目はウォームアップ
torch.cuda.synchronize()
t0 = time.perf_counter()
sr1 = up1.upscale(lr, InferParams(model="VOSR_0.5B_os"))
torch.cuda.synchronize()
print(f"1-step {time.perf_counter() - t0:.2f}s, PSNR(Y) {psnr_y(sr1, gt):.2f}")
# 1-step 0.57s, PSNR(Y) 20.23
```

### 動作実験

動作確認には scikit-image の写真4枚を使いました。宇宙飛行士、ロケット、ハッブル深宇宙の星空はパブリックドメイン、コーヒーは CC0 です。384px に切り出して正解とし、1/4 に縮小して JPEG の品質40で圧縮した画像を入力にすると、3つのモデルとも4倍の画像を出力します。左から入力、0.5B の25ステップ（$s=2.0$）、0.5B の1ステップ、1.4B の1ステップ、正解の順です。

![写真4枚を3つのモデルで4倍にした比較](images/demo_grid.png)

入力にない髪の毛、ロケットの塔の格子、カップの縁が出力に現れています。宇宙飛行士のワッペンの文字は正解と別の模様で、星空には正解にない短い破線の模様が出ました。

公式実装と README では設定が違い、比較では引数を省いたときの $s=2.0$ を既定値にしました。

| 設定 | README | 推論スクリプト |
|---|---|---|
| $\alpha$ | `--weak_cond_strength_aelq` で指定、既定値0.1 | 25ステップのモデルでは引数を参照せず、学習時の範囲の中央値0.15を使う |
| $s$ | `--cfg_scale` の推奨値0.5 | `--cfg_scale` の既定値2.0 |

論文にないデータは、matplotlib で自分で描いた文字の画像と棒グラフです。フォントは DejaVu Sans（Bitstream Vera License）です。25ステップのモデルでは、$s$ を README が挙げる範囲の両端−0.5、2.0と推奨値0.5に変えました。

| 画像 | 内容 |
|---|---|
| 文字 | 高さ28、20、16、13、11px の英数字の行と、紺色の「LOT 7F-2291 EXP 2027/03 QTY 48」の行 |
| 棒グラフ | 8本の棒と、棒の上の値、下の Q1〜Q8 のラベル |

| 正解での高さ | 入力での高さ | 結果 |
|---|---|---|
| 28px | 7画素 | 「Super-resolution」は3モデルとも正しい文字。行頭の「28px」は0.5B の25ステップで「2Bpx」、1.4B で「20px」 |
| 20px | 5画素 | 1.4B は正しい文字。0.5B の2モデルは「Superresslution」のように綴りが変化 |
| 16px 以下 | 4画素以下 | 3モデルとも別の文字列 |

次の2枚は、16px 以下の3行と紺色の行を切り出した図です。1枚目が25ステップのモデルで $s$ を変えた結果、2枚目が3つのモデルの比較です。

![文字の画像で s を変えた結果](images/real_text_cfg.png)

![文字の画像を3つのモデルで比べた結果](images/real_text_models.png)

16px の行は、$s=0.5$ で「Supes-ermlkstim 2123435709」でした。1.4B では「Supen resolution 2113456789」です。紺色の行は3モデルとも元の文字列と違い、1.4B は点で区切った数字の並びを出力しています。

![棒グラフで s を変えた結果](images/real_chart_cfg.png)

![棒グラフを3つのモデルで比べた結果](images/real_chart_models.png)

棒の位置と高さは、どの条件でも正解と一致しています。棒の上の値は「7.00」「8.70」のような別の数字です。下のラベルは、$s$ が−0.5と0.5では「285」のような数字、2.0では「ZA」のような英字になりました。

| 条件 | 文字 PSNR / SSIM | 棒グラフ PSNR / SSIM |
|---|---|---|
| bicubic | 17.21 / 0.770 | 19.92 / 0.772 |
| 0.5B 25ステップ $s=-0.5$ | 17.64 / 0.882 | 20.71 / 0.853 |
| 0.5B 25ステップ $s=0.5$ | 17.70 / 0.884 | 20.60 / 0.870 |
| 0.5B 25ステップ $s=2.0$ | 17.24 / 0.875 | 20.45 / 0.860 |
| 0.5B 1ステップ | 17.56 / 0.883 | 20.38 / 0.870 |
| 1.4B 1ステップ | 17.72 / 0.882 | 22.57 / 0.913 |

SSIM は白い背景と輪郭が鮮明になると上がる指標で、文字の正しさは測定の対象外です。

### メモリ

重みのファイルは、拡散モデル、VAE、軽量デコーダー、DINOv2 の合計です。ピークメモリーは `torch.cuda.max_memory_allocated` の値です。入力は、ロケットの写真を正方形に切り出し、一辺を64〜512px に縮小して JPEG の品質40で圧縮した画像です。

| モデル | 重みのファイル | 出力 256px | 出力 512px | 出力 1024px | 出力 2048px |
|---|---|---|---|---|---|
| 0.5B 25ステップ | 2.49GiB | 2.68GiB | 3.15GiB | 5.04GiB | 900秒で打ち切り |
| 0.5B 1ステップ | 2.50GiB | 2.69GiB | 3.16GiB | 5.04GiB | メモリー不足 |
| 1.4B 1ステップ | 6.50GiB | 6.69GiB | 7.03GiB | 8.45GiB | メモリー不足 |

メモリーは時間をおいた2回の実行で、小数点以下2桁まで一致しました。公式実装には潜在と VAE をタイルに分けて処理するオプションがあり、この表はタイル処理なしの値です。

### 推論速度

ロケットの写真を正方形に切り出し、一辺を縮小して JPEG の品質40で圧縮した画像を入力にしました。次の図は、入力 128px（出力 512px）の入力と出力です。

![入力128pxの条件の入出力](images/benchmark_io.png)

条件ごとに別のプロセスで実行し、ウォームアップ1回のあと、入力 128px 以下は3回、256px 以上は1回測定した中央値です。

| モデル | 入力 64px → 出力 256px | 128px → 512px | 256px → 1024px |
|---|---|---|---|
| 0.5B 25ステップ | 6.06秒 | 20.35秒 | 95.57秒 |
| 0.5B 1ステップ | 0.32秒 | 0.95秒 | 4.23秒 |
| 1.4B 1ステップ | 0.63秒 | 1.51秒 | 6.36秒 |

同じ設定で続けて3回実行した時間の差は0〜8%、時間をおいて実行し直した時間の差は1〜9%です。絶対値は実行環境の負荷で変化します。

## まとめ

- **背景と課題：** 生成型の超解像では T2I モデルの流用が中心で、DiT4SR は約214億パラメータあります。
- **提案手法と成果：** DINOv2 の特徴を条件にし、条件を渡した予測と入力を弱めた予測を組み合わせて、拡散モデルを画像のデータでゼロから学習しました。T2I 流用の代表的な手法の1/10未満の学習コストで、知覚品質の指標は同等以上でした。
- **対象読者：** メモリー15GB の GPU（T4）で、写真を4倍に高解像度化したい方向けです。

## 参考資料

- Wu et al., "VOSR: A Vision-Only Generative Model for Image Super-Resolution", arXiv:2604.03225, 2026年4月, https://arxiv.org/abs/2604.03225
- CVPR 2026 Open Access, https://openaccess.thecvf.com/CVPR2026
- 公式実装 cswry/VOSR（Apache License 2.0）, https://github.com/cswry/VOSR
- 学習済みの重み CSWRY/VOSR（Apache License 2.0）, https://huggingface.co/CSWRY/VOSR
- DINOv2 facebookresearch/dinov2（Apache License 2.0）, https://github.com/facebookresearch/dinov2
