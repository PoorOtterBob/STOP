"""KnowAir dataset loader restored from commit 956529d^ and modernized.

Compatibility fixes over the original file:
- Works with both arrow 0.x (`.timestamp` property) and arrow >=1.0 (`.timestamp()` method).
- Device/dtype-safe `StandardScaler`.
- Optional `knowair_fp` argument (defaults to `data/KnowAir.npy`).
- Uses lowercase `'train'` / `'val'` / `'test'` flags in `__main__`.
"""
import os
import sys
from datetime import datetime

import numpy as np
import torch
from torch.utils import data

proj_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if proj_dir not in sys.path:
    sys.path.append(proj_dir)
from src.utils.util import config


def _arrow_timestamp(t) -> float:
    ts = t.timestamp
    return float(ts() if callable(ts) else ts)


class HazeData(data.Dataset):
    def __init__(
        self,
        graph,
        hist_len=24,
        pred_len=24,
        dataset_num=2015,
        flag="train",
        norm=None,
        knowair_fp=None,
    ):
        self.flag = flag
        self.norm = norm
        if flag == "train":
            start_time_str, end_time_str = "train_start", "train_end"
        elif flag == "val":
            start_time_str, end_time_str = "val_start", "val_end"
        elif flag == "test_default":
            start_time_str, end_time_str = "test_start_ood", "test_end_ood"
        elif flag == "test":
            start_time_str, end_time_str = "test_start", "test_end"
        else:
            raise ValueError(f"Wrong flag: {flag!r}; expected train, val, test, or test_default")

        self.start_time = self._get_time(config["dataset"][dataset_num][start_time_str])
        self.end_time = self._get_time(config["dataset"][dataset_num][end_time_str])
        self.data_start = self._get_time(config["dataset"]["data_start"])
        self.data_end = self._get_time(config["dataset"]["data_end"])

        self.knowair_fp = knowair_fp if knowair_fp is not None else os.path.join("data", "KnowAir.npy")
        self.graph = graph

        self._load_npy()
        self._gen_time_arr()
        self._process_time()
        self._process_feature()
        self.feature = np.float32(self.feature)
        self.pm25 = np.float32(self.pm25)
        self._calc_mean_std()
        seq_len = hist_len + pred_len
        self._add_time_dim(seq_len)
        self._norm()
        print(f"{flag} done!")

    def _norm(self):
        self.feature = (self.feature - self.feature_mean) / self.feature_std
        self.pm25 = (self.pm25 - self.pm25_mean) / self.pm25_std

    def _add_time_dim(self, seq_len):
        def _add_t(arr, length):
            t_len = arr.shape[0]
            assert t_len > length, f"time length {t_len} must exceed seq_len {length}"
            return np.stack([arr[i - length : i] for i in range(length, t_len)], axis=0)

        self.pm25 = _add_t(self.pm25, seq_len)
        self.feature = _add_t(self.feature, seq_len)
        self.time_arr = _add_t(self.time_arr, seq_len)
        self.day = _add_t(self.day, seq_len)
        self.week = _add_t(self.week, seq_len)

    def _calc_mean_std(self):
        if self.flag == "train":
            print("Self norm!")
            self.feature_mean = self.feature.mean(axis=(0, 1))
            self.feature_std = self.feature.std(axis=(0, 1))
            self.wind_mean = self.feature_mean[-2:]
            self.wind_std = self.feature_std[-2:]
            self.pm25_mean = self.pm25.mean()
            self.pm25_std = self.pm25.std()
        else:
            if self.norm is None:
                raise ValueError("norm statistics from training split are required for non-train flags")
            print("Training set norm!")
            (
                self.feature_mean,
                self.feature_std,
                self.wind_mean,
                self.wind_std,
                self.pm25_mean,
                self.pm25_std,
            ) = self.norm

    def return_mean_std(self):
        return [
            self.feature_mean,
            self.feature_std,
            self.wind_mean,
            self.wind_std,
            self.pm25_mean,
            self.pm25_std,
        ]

    def _process_feature(self):
        import metpy.calc as mpcalc
        from metpy.units import units

        metero_var = config["data"]["metero_var"]
        metero_use = config["experiments"]["metero_use"]
        metero_idx = [metero_var.index(var) for var in metero_use]
        self.feature = self.feature[:, :, metero_idx]

        u = self.feature[:, :, -2] * units.meter / units.second
        v = self.feature[:, :, -1] * units.meter / units.second
        speed_q = 3.6 * mpcalc.wind_speed(u, v)
        direc_q = mpcalc.wind_direction(u, v)
        speed = np.asarray(getattr(speed_q, "magnitude", speed_q._magnitude))
        direc = np.asarray(getattr(direc_q, "magnitude", direc_q._magnitude))

        h_arr = np.repeat(np.array([i.hour for i in self.time_arrow])[:, None], self.graph.node_num, axis=1)
        w_arr = np.repeat(np.array([i.isoweekday() for i in self.time_arrow])[:, None], self.graph.node_num, axis=1)

        self.feature = np.concatenate(
            [
                self.feature,
                h_arr[:, :, None],
                w_arr[:, :, None],
                speed[:, :, None],
                direc[:, :, None],
            ],
            axis=-1,
        )

    def _process_time(self):
        start_idx = self._get_idx(self.start_time)
        end_idx = self._get_idx(self.end_time)
        self.pm25 = self.pm25[start_idx : end_idx + 1, :]
        self.feature = self.feature[start_idx : end_idx + 1, :]
        self.time_arr = self.time_arr[start_idx : end_idx + 1]
        self.time_arrow = self.time_arrow[start_idx : end_idx + 1]
        self.day = self.day[start_idx : end_idx + 1]
        self.week = self.week[start_idx : end_idx + 1]

    def _gen_time_arr(self):
        import arrow

        self.time_arrow = []
        self.time_arr = []
        self.day = []
        self.week = []
        i = 1.0
        j = 4 * 8.0
        for time_arrow in arrow.Arrow.interval("hour", self.data_start, self.data_end.shift(hours=+3), 3):
            self.time_arrow.append(time_arrow[0])
            self.time_arr.append(_arrow_timestamp(time_arrow[0]))
            self.day.append((i - 1) / 8.0)
            self.week.append(((j // 8) - 1) / 7.0)
            i += 1
            j += 1
            if i == (8 + 1):
                i = 1.0
            if j == (7 * 8) + 1:
                j = 1.0
        self.time_arr = np.stack(self.time_arr, axis=-1)
        self.day = np.repeat(np.stack(self.day, axis=-1).reshape(-1, 1, 1), self.graph.node_num, axis=-2)
        self.week = np.repeat(np.stack(self.week, axis=-1).reshape(-1, 1, 1), self.graph.node_num, axis=-2)

    def _load_npy(self):
        self.knowair = np.load(self.knowair_fp)
        self.feature = self.knowair[:, :, :-1]
        self.pm25 = self.knowair[:, :, -1:]

    def _get_idx(self, t):
        return int((_arrow_timestamp(t) - _arrow_timestamp(self.data_start)) / (60 * 60 * 3))

    def _get_time(self, time_yaml):
        import arrow

        return arrow.get(datetime(*time_yaml[0]), time_yaml[1])

    def __len__(self):
        return len(self.pm25)

    def __getitem__(self, index):
        return self.pm25[index], self.feature[index], self.time_arr[index], self.day[index], self.week[index]


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)

    def transform(self, x):
        return (x - self.mean.to(device=x.device, dtype=x.dtype)) / self.std.to(device=x.device, dtype=x.dtype)

    def inverse_transform(self, x):
        return (x * self.std.to(device=x.device, dtype=x.dtype)) + self.mean.to(device=x.device, dtype=x.dtype)


def load_dataset(graph, hist_len, pred_len, dataset_num, batch_size, knowair_fp=None):
    dataloader = {}
    scaler = {}
    objective = {}
    for cat in ["train", "val", "test"]:
        objective[cat] = HazeData(
            graph,
            hist_len,
            pred_len,
            dataset_num,
            flag=cat,
            norm=None if cat == "train" else objective["train"].return_mean_std(),
            knowair_fp=knowair_fp,
        )
        dataloader[cat + "_loader"] = torch.utils.data.DataLoader(
            objective[cat],
            batch_size=batch_size,
            shuffle=(cat == "train"),
            drop_last=True,
        )
        scaler[cat] = StandardScaler(mean=objective[cat].pm25_mean, std=objective[cat].pm25_std)
    return dataloader, scaler


if __name__ == "__main__":
    from src.utils.graph import Graph

    graph = Graph()
    train_data = HazeData(graph, flag="train")
    val_data = HazeData(graph, flag="val", norm=train_data.return_mean_std())
    test_data = HazeData(graph, flag="test", norm=train_data.return_mean_std())
    print(len(train_data), len(val_data), len(test_data))
