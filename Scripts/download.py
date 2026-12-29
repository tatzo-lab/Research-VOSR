"""環境構築：公式実装の preset/ckpts/ に、3つのモデルの重みと VAE、DINOv2 を取得する。"""
import os
import pathlib

from src.model.weights import ckpt_dir, download_weights

HERE = pathlib.Path(__file__).resolve().parent
REPO = os.environ.get("VOSR_REPO", str(HERE.parent / "VOSR"))


def main():
    paths = download_weights(REPO)
    print(f"{len(paths)} files and DINOv2 in {ckpt_dir(REPO)}")


if __name__ == "__main__":
    main()
