import os
import numpy as np
import torch
from osgeo import gdal
import subprocess

PYTHON_BIN = "/miniconda3/bin/python"
BASE_PATH = "/prj/DSIGAN"
DATA_ROOT = os.path.join(BASE_PATH, "data/ZY-3")
OUT_PATH = os.path.join(BASE_PATH, "results")


def create_fake_tiff(path, bands, size):
    driver = gdal.GetDriverByName('GTiff')
    dataset = driver.Create(path, size, size, bands, gdal.GDT_UInt16)
    for i in range(1, bands + 1):
        data = np.random.randint(0, 1024, (size, size)).astype(np.uint16)
        dataset.GetRasterBand(i).WriteArray(data)
    dataset.FlushCache()


def setup_env():
    for mode in ["train", "test"]:
        path = os.path.join(DATA_ROOT, mode)
        os.makedirs(path, exist_ok=True)
        print(f"Creating {mode} dummy data at: {path}")
        for i in range(1, 3):
            prefix = os.path.join(path, f"{i:04d}")
            create_fake_tiff(f"{prefix}_pan.tif", 1, 256)
            create_fake_tiff(f"{prefix}_pan_d.tif", 1, 256)
            create_fake_tiff(f"{prefix}_lr.tif", 4, 64)
            create_fake_tiff(f"{prefix}_lr_u.tif", 4, 256)
            create_fake_tiff(f"{prefix}_mul.tif", 4, 256)
    os.makedirs(OUT_PATH, exist_ok=True)


def run_workflow():
    train_cmd = [
        PYTHON_BIN, os.path.join(BASE_PATH, "main.py"),
        "--dataset_name", "ZY-3",
        "--batch_size", "1",
        "--epochs", "2",
        "--outpath", OUT_PATH,
        "--cuda" if torch.cuda.is_available() else ""
    ]

    checkpoint_path = os.path.join(OUT_PATH, "checkpoints", "dsigan_epoch_2.pth")
    test_cmd = [
        PYTHON_BIN, os.path.join(BASE_PATH, "main.py"),
        "--dataset_name", "ZY-3",
        "--outpath", OUT_PATH,
        "--checkpoint", checkpoint_path,
        "--test_only",
        "--cuda" if torch.cuda.is_available() else ""
    ]

    print("\n" + "=" * 20 + " Train " + "=" * 20)
    subprocess.run([c for c in train_cmd if c], cwd=BASE_PATH)

    print("\n" + "=" * 20 + " Test " + "=" * 20)
    if os.path.exists(checkpoint_path):
        subprocess.run([c for c in test_cmd if c], cwd=BASE_PATH)
    else:
        print(f"Error: Checkpoint {checkpoint_path} not found, skipping test.")


if __name__ == "__main__":
    setup_env()
    run_workflow()