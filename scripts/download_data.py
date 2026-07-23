"""下载 METR-LA / PEMS-BAY 数据（任务书 §7）。

邻接矩阵从 DCRNN 仓库 GitHub 直链下载（稳定）。
速度 h5 官方托管在 DCRNN 作者的公开 Google Drive 文件夹，用 gdown 拉取
（Colab / 境外网络可直连；Zenodo、graphmining.ai 等公开镜像已不可靠）。
"""
import glob
import os
import shutil
import sys
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

ADJ_FILES = {
    "adj_mx.pkl": "https://github.com/liyaguang/DCRNN/raw/master/data/sensor_graph/adj_mx.pkl",
    "adj_mx_bay.pkl": "https://github.com/liyaguang/DCRNN/raw/master/data/sensor_graph/adj_mx_bay.pkl",
}
DCRNN_FOLDER = "https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX"
H5_FILES = ["metr-la.h5", "pems-bay.h5"]

MANUAL = """
手动下载说明：
  浏览器打开 DCRNN 作者公开 Google Drive 文件夹：
  https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX
  下载 metr-la.h5 / pems-bay.h5，放到 data/ 目录下，文件名保持不变。
"""


def download_adj():
    for name, url in ADJ_FILES.items():
        dst = os.path.join(DATA_DIR, name)
        if os.path.exists(dst):
            print(f"已存在,跳过: {name}")
            continue
        print(f"下载 {name} <- {url}")
        urllib.request.urlretrieve(url, dst)


def download_h5():
    need = [f for f in H5_FILES if not os.path.exists(os.path.join(DATA_DIR, f))]
    for f in H5_FILES:
        if f not in need:
            print(f"已存在,跳过: {f}")
    if not need:
        return []
    try:
        import gdown
    except ImportError:
        print("未安装 gdown,请先运行: pip install gdown")
        return need
    tmp = os.path.join(DATA_DIR, "_dcrnn_dl")
    print(f"从官方 Google Drive 文件夹下载 h5: {DCRNN_FOLDER}")
    try:
        gdown.download_folder(DCRNN_FOLDER, output=tmp, quiet=False, remaining_ok=True)
    except Exception as e:
        print(f"gdown 下载失败: {e}")
        return need
    for path in glob.glob(os.path.join(tmp, "**", "*.h5"), recursive=True):
        name = os.path.basename(path)
        if name in H5_FILES:
            shutil.move(path, os.path.join(DATA_DIR, name))
            print(f"就位: {name}")
    shutil.rmtree(tmp, ignore_errors=True)
    return [f for f in H5_FILES if not os.path.exists(os.path.join(DATA_DIR, f))]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    download_adj()
    missing = download_h5()
    if missing:
        print(f"\n以下文件仍缺失: {missing}")
        print(MANUAL)
        sys.exit(1)
    print("全部数据就绪。")


if __name__ == "__main__":
    main()
