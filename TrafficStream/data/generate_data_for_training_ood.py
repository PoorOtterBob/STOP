"""Generate TrafficStream OOD splits (restored from commit 3121a4c^ and cleaned up)."""
import argparse
import os

import numpy as np
import pandas as pd


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def generate_data_and_idx(df, x_offsets, y_offsets, add_time_of_day, add_day_of_week):
    num_samples, num_nodes = df.shape
    data = np.expand_dims(df.values, axis=-1)

    feature_list = [data]
    if add_time_of_day:
        time_ind = (df.index.values - df.index.values.astype("datetime64[D]")) / np.timedelta64(1, "D")
        time_of_day = np.tile(time_ind, [1, num_nodes, 1]).transpose((2, 1, 0))
        feature_list.append(time_of_day)
    if add_day_of_week:
        dow = df.index.dayofweek
        dow_tiled = np.tile(dow, [1, num_nodes, 1]).transpose((2, 1, 0))
        day_of_week = dow_tiled / 7.0
        feature_list.append(day_of_week)

    data = np.concatenate(feature_list, axis=-1)
    min_t = abs(min(x_offsets))
    max_t = abs(num_samples - abs(max(y_offsets)))  # Exclusive
    print("idx min & max:", min_t, max_t)
    idx = np.arange(min_t, max_t, 1)
    return data, idx


def generate_train_val_test(args):
    years = [y for y in args.years.split("_") if y]
    if not years:
        raise ValueError("--years must be non-empty")

    x_offsets = np.arange(-(args.seq_length_x - 1), 1, 1)
    y_offsets = np.arange(1, args.seq_length_y + 1, 1)
    base_year = years[0]
    scaler = None

    for y in years:
        print(f"Year={y}")
        df = pd.read_hdf(os.path.join(args.data_dir, f"{y}.h5"))
        print("original data shape:", df.shape)

        data, idx = generate_data_and_idx(df, x_offsets, y_offsets, args.tod, args.dow)
        print("final data shape:", data.shape, "idx shape:", idx.shape)

        num_samples = len(idx)
        num_train = round(num_samples * 0.6)
        num_val = round(num_samples * 0.2)

        idx_train = idx[:num_train]
        idx_val = idx[num_train : num_train + num_val]
        idx_test = idx[num_train + num_val :]

        x_train = data[: idx_val[0] - args.seq_length_x, :, 0]
        if scaler is None:
            print(f"Calculate {y} Mean")
            scaler = StandardScaler(mean=x_train.mean(), std=x_train.std())
        else:
            print(f"Use {base_year} Mean")
        data[..., 0] = scaler.transform(data[..., 0])

        out_dir = os.path.join(args.out_dir, y)
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "his.npz"), data=data, mean=scaler.mean, std=scaler.std)
        np.save(os.path.join(out_dir, "idx_train"), idx_train)
        np.save(os.path.join(out_dir, "idx_val"), idx_val)
        np.save(os.path.join(out_dir, "idx_test"), idx_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--years",
        type=str,
        default="2011_2012_2013_2014_2015_2016_2017",
        help="years separated by underscores, e.g., 2011_2012",
    )
    parser.add_argument("--seq_length_x", type=int, default=12, help="input sequence length")
    parser.add_argument("--seq_length_y", type=int, default=12, help="prediction sequence length")
    parser.add_argument("--tod", type=int, default=1, help="add time of day feature")
    parser.add_argument("--dow", type=int, default=1, help="add day of week feature")
    parser.add_argument("--data_dir", type=str, default=".", help="directory containing <year>.h5")
    parser.add_argument("--out_dir", type=str, default=".", help="root output directory")
    generate_train_val_test(parser.parse_args())
