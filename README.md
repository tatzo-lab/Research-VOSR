# Research-VOSR

- 背景・課題：生成型の超解像では T2I モデルの流用が中心で、DiT4SR は約214億パラメータあります。
- 手法・結果：DINOv2 の特徴を条件にし、条件を渡した予測と入力を弱めた予測を組み合わせて、拡散モデルを画像のデータでゼロから学習しました。T2I 流用の代表的な手法の1/10未満の学習コストで、知覚品質の指標は同等以上でした。
- 読者対象：メモリー15GB の GPU（T4）で、写真を4倍に高解像度化したい方向けです。

- [調査ドキュメント](docs/VOSR.md)

## ライセンス

| 対象 | ライセンス |
|---|---|
| コード | [Apache-2.0](LICENSE)。公開実装をもとにした部分の表示は [NOTICE](NOTICE) |
| `docs/images/` の画像 | 入力は scikit-image の写真（パブリックドメイン、coffee は CC0）と、`Scripts/src/dataset/samples.py` で描いた文字と棒グラフ（フォントは DejaVu Sans、Bitstream Vera License）。出力は VOSR（Apache-2.0）で高解像度にしたもの |

素材と重みの取得元は [Scripts/README.md](Scripts/README.md) にあります。
