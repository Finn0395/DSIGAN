import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from osgeo import gdal, osr

gdal.UseExceptions()

class RSImageOperator:

    @staticmethod
    def load_tensor(path):
        dataset = gdal.Open(path)
        if not dataset:
            raise FileNotFoundError(f"Source not found: {path}")
        data = dataset.ReadAsArray().astype(np.float32)
        if data.ndim == 2:
            data = data[np.newaxis, :]
        return torch.from_numpy(data)

    @staticmethod
    def save_geotiff(path, tensor, bands):
        array = tensor.detach().cpu().numpy()
        driver = gdal.GetDriverByName('GTiff')

        if bands == 4:
            c, rows, cols = array.shape
        else:
            rows, cols = array.shape[-2:]

        out_ds = driver.Create(path, cols, rows, bands, gdal.GDT_UInt16)
        out_ds.SetGeoTransform((0, 1, 0, 0, 0, 1))

        srs = osr.SpatialReference()
        srs.ImportFromEPSG(4326)
        out_ds.SetProjection(srs.ExportToWkt())

        if bands == 4:
            for b in range(1, 5):
                out_ds.GetRasterBand(b).WriteArray(array[b - 1])
        else:
            out_ds.GetRasterBand(1).WriteArray(array.reshape(rows, cols))

        out_ds.FlushCache()
        out_ds = None


class DataProcessor(Dataset):

    def __init__(self, root_dirs, transform=None):
        super().__init__()
        self.samples = []
        self.transform = transform
        self._initialize_manifest(root_dirs)

    def _initialize_manifest(self, dirs):
        for d in dirs:
            if not os.path.exists(d): continue
            base_names = [f.replace('_pan.tif', '') for f in os.listdir(d) if f.endswith('_pan.tif')]
            for name in base_names:
                self.samples.append(os.path.join(d, name))

    def __getitem__(self, index):
        base_path = self.samples[index]

        data_map = {
            'pan': RSImageOperator.load_tensor(f"{base_path}_pan.tif"),
            'pan_d': RSImageOperator.load_tensor(f"{base_path}_pan_d.tif"),
            'lr': RSImageOperator.load_tensor(f"{base_path}_lr.tif"),
            'lr_u': RSImageOperator.load_tensor(f"{base_path}_lr_u.tif")
        }

        pan_raw = data_map['pan'].numpy().squeeze()
        pan_l = cv2.pyrDown(cv2.pyrDown(pan_raw))
        data_map['pan_l'] = torch.from_numpy(pan_l[np.newaxis, :]).float()

        gt_path = f"{base_path}_mul.tif"
        if os.path.exists(gt_path):
            target = RSImageOperator.load_tensor(gt_path)
        else:
            target = torch.zeros_like(data_map['lr_u'])

        sample_id = int(os.path.basename(base_path))

        if self.transform:
            for key in data_map:
                data_map[key] = self.transform(data_map[key])
            target = self.transform(target)

        return (
            data_map['pan'],
            data_map['pan_d'],
            data_map['lr'],
            data_map['lr_u'],
            target,
            sample_id,
            data_map['pan_l']
        )

    def __len__(self):
        return len(self.samples)