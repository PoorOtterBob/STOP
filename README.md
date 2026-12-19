<div align="center">

# Robust Spatio-Temporal Centralized Interaction for OOD Learning

[![Venue ICML%202025](https://img.shields.io/badge/Venue-ICML%202025-4b44ce)](https://icml.cc/Conferences/2025)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A51.10-ee4c2c.svg)](https://pytorch.org/)

<p align="center">
  <a href="#1-introduction-about-the-datasets">Datasets</a> |
  <a href="#2-model-running">Running</a> |
  <a href="#-citation">Citation</a> |
  <a href="#-license">License</a>
</p>

</div>

This is the official repository of our ICML 2025 paper. Please note that our code repository only provides some of the pre-processed, directly runnable data for <b>KnowAir</b> and <b>TrafficStream</b>. The raw data for <b>LargeST</b> needs to be obtained and processed as follows, with the corresponding processing files attached in the repository. If not available, they can be obtained from the official repository of the respective dataset.

<img src='STOP.png' alt='The main pipeline of STOP'>

## 1. Introduction about the Datasets
### 1.1 Generating SD, GBA, GLA, CA datasets from LargeST dataset for OOD Setting
In the experiments of LargeST, we used SD, GBA, GLA and CA datasets with years from 2017 to 2021, followed by [LargeST](https://github.com/liuxu77/LargeST/blob/main). For example, you can download CA dataset from the provided [link](https://www.kaggle.com/datasets/liuxu77/largest) and please place the downloaded `archive.zip` file in the `LargeST/data/ca` folder and unzip the file. 

First of all, you should go through the jupyter notebook `process_ca_his.ipynb` in the folder `LargeST/data/ca` to process and generate a cleaned version of the flow data. Then, please go through all the cells in the provided jupyter notebooks `generate_SUBDATASET_dataset.ipynb` in the folder `LargeST/data/SUBDATASET` for `SUBDATASET=sd, gba, gla, ca`. Finally use the commands below to generate the traffic flow data of LargeST for our experiments. 
<!--```
python LargeST/data/generate_data_for_training_ood.py --dataset SUBDATASET
```-->

### 1.2 Generating the TrafficStream Dataset for OOD Setting
We implement extra experiments on [TrafficStream](https://github.com/AprLie/TrafficStream). We have prepared the adjacency matrix data for you, you need to unzip the TrafficStream zip data from the provided [link](https://drive.google.com/file/d/1P5wowSaNSWBNCK3mQwESp-G2zsutXc5S/view?usp=sharing) and put all the files: `20XX.npz` in folder `district3F11T17/finaldata` into `TrafficStream/data`. <!--, then go through the jupyter notebook `generate_ts.ipynb` in the folder `TrafficStream/data` to process the data into the types needed in the STOP framework, and then run similarly to divide the OOD dataset.-->
<!--```
python TrafficStream/data/generate_data_for_training_ood.py
```-->

### 1.3 Generating the KnowAir Dataset for OOD Setting
You need to download the `KnowAir.npy` file from the provided [link](https://drive.google.com/file/d/1R6hS5VAgjJQ_wu8i5qoLjIxY0BG7RD1L/view) and please place the downloaded `Knowair.npy` file in the `Knowair/data` folder to complete the data files.

<br>

<!--## 2. Environmental Requirments
The experiment requires the same environment as [LargeST](https://github.com/liuxu77/LargeST/blob/main), and need to add the libraries mentioned in the requirements in [Knowair](https://github.com/shuowang-ai/PM2.5-GNN).

<br>-->

## 2. Model Running
To run STOP on <b>LargeST</b>, for example, you may enter the folder `LargeST` and directly execute the Python file in the terminal:
```
python experiments/stop/main.py --device cuda:0 --dataset SUBDATASET --checkyears YEARS
```
for `SUBDATASET=sd, gba, gla, ca` and `YEARS=2017, 2018, 2019, 2020, 2021`. 
To run STOP on <b>Knowair</b> or <b>TrafficStream</b>, you may enter the corresponding folder and directly execute the Python file in the terminal:
```
python experiments/stop/main.py --device cuda:0
```

<!--## 4. DIY OOD Parameters As You Want!
`--max_increase_ratio` is the maximum proportion of nodes that can be added to the test set also determines the number of nodes used in the training set.<br>
`--test_increase_ratio` is the proportion of existing nodes to be removed from the test set.<br>
`--test_decrease_ratio` is the proportion of new nodes to be added to the test set relative to the training set.<br>
`--checkyears` controls the years of data in test.<br>-->


## 🧩 GenPU & Spatio-Temporal DRO

The message perturbation mechanism (**GenPU**, Eq. 10–11, 13) and spatio-temporal **DRO** training loop (Eq. 12, Algorithm 2) have been restored from the ICML 2025 paper across `KnowAir`, `LargeST`, and `TrafficStream`:

- `*/src/models/genpu.py`: `GenPU`, `dro_select`, and `genpu_loss` (`M = --K_s` learnable perturbation vectors, masking fraction `--s_sample_ratio`, `K = --core` ConAU replicas).
- `*/src/models/stop.py`: `Core_Adaptive` applies the additive log-mask $G_i \in \{-\infty, 0\}^{K \times N}$ inside the aggregation softmax during training only; validation/test remain unperturbed (Algorithm 1).
- `*/src/engines/stop_engine.py`: evaluates all `M` branches per batch, updates STOP parameters on the worst-case branch $L^* = \max_j L_j$ (DRO), and updates the worst-case GenPU every `--mask_patience` steps via REINFORCE ascent (`--genpu_lr`, corresponding to $\beta$ in Algorithm 2). Pass `--use_genpu 0` to disable GenPU+DRO for ablations.

> **Note:** This is a paper-faithful re-implementation matching the original `s_mask, log_p_s = self.s_mask()` interface. Algorithm 2 in the paper writes the GenPU update line with a notation typo (`((1 - g_tilde_i) g_i^T - log ||exp g_i||_1)`); the implementation uses the exact differentiable categorical/multinomial log-probability `log_softmax(g_i)[keep_idx].sum()`.

Run the standalone unit tests (CPU or CUDA, no external dataset required):

```bash
pytest tests/test_genpu_dro.py
```

## ⚙️ Installation (uv)

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                      # create .venv and install dependencies
cd LargeST && uv run python experiments/stop/main.py --device cuda:0 --dataset sd --checkyears 2019
```

## 📄 Citation

If you find this repository useful, please cite our paper:

```bibtex
@inproceedings{ma2025robust,
  title     = {Robust Spatio-Temporal Centralized Interaction for {OOD} Learning},
  author    = {Ma, Jiaming and Wang, Binwu and Wang, Pengkun and Zhou, Zhengyang and Wang, Xu and Wang, Yang},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year      = {2025}
}
```

## 🙏 Acknowledgements

Built on [LargeST](https://github.com/liuxu77/LargeST), [TrafficStream](https://github.com/AprLie/TrafficStream) and [PM2.5-GNN (KnowAir)](https://github.com/shuowang-ai/PM2.5-GNN). Each dataset keeps the license of its original release.

## 📜 License

The code in this repository is released under the [MIT License](LICENSE).
