<p align="center"><img src="assets/banner.svg" alt="LARK-Net: regional bird species identification from sound" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-5aa9ff?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ff9f43?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.x">
  <img src="https://img.shields.io/badge/Data-Xeno--canto-3ddc97?style=flat-square" alt="Data: Xeno-canto">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-b79bff?style=flat-square" alt="Code licence: MIT"></a>
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> •
  <a href="#results">Results</a> •
  <a href="#quick-start">Quick start</a> •
  <a href="#notebooks">Notebooks</a> •
  <a href="#data">Data</a>
</p>

Code for **LARK-Net: A Lightweight Gated Dual-Stream Network with Two-Stage Training for Regional Bird Species Identification**.

LARK-Net identifies ten bird species of the Western Ghats and peninsular India from 3-second clips. It combines a spectrogram encoder with a small network on 170 handcrafted acoustic features through a learned gate.

## How it works

<p align="center"><img src="assets/architecture.svg" alt="Architecture: a log-mel stream and a handcrafted stream are combined by a learned gate, trained in three stages" width="100%"></p>

| Model | Spectrogram encoder | Parameters | Size |
|---|---|---:|---:|
| **LARK-Net-E** | EfficientNet-B0, ImageNet-pretrained | 4.28 M | 17.1 MB |
| **LARK-Net-Lite** | four-block CNN, trained from scratch | 0.56 M | 2.2 MB |

## Results

<p align="center"><img src="assets/results.svg" alt="Bar charts comparing LARK-Net-E, LARK-Net-Lite and EfficientNet-B0" width="100%"></p>

Test scores, mean ± sample standard deviation over three seeds:

| Model | Macro-F1, recording | Macro-F1, chunk | Parameters |
|---|:---:|:---:|---:|
| SVM, handcrafted features | 0.751 ± 0.003 | 0.719 ± 0.003 | – |
| PANNs embedding, logistic regression | 0.767 ± 0.000 | 0.686 ± 0.000 | 81.9 M |
| EfficientNet-B0, fine-tuned | 0.892 ± 0.011 | 0.846 ± 0.011 | 4.02 M |
| **LARK-Net-E** | 0.891 ± 0.018 | **0.873 ± 0.013** | 4.28 M |
| **LARK-Net-Lite** | **0.896 ± 0.010** | 0.867 ± 0.004 | **0.56 M** |

- The three best models are tied per recording. LARK-Net leads per chunk.
- LARK-Net-Lite has about 7× fewer parameters than EfficientNet-B0, and leads by 4.7 points with a quarter of the training data.
- EfficientNet-B0 is faster on a CPU (29 ms against 52 ms per clip) and more robust to strong noise.

All tables are in [`results/`](results).

## Quick start

```bash
git clone https://github.com/Codewithsayanjib/LARK-Net.git
cd LARK-Net
pip install -r requirements.txt
jupyter lab notebooks
```

**To rebuild the tables only**, open [`10_results.ipynb`](notebooks/10_results.ipynb). It needs no GPU and no audio.

**To run the full pipeline**, run the notebooks in order. Audio, features and new results go to `workspace/`. A GPU is recommended, and finished runs are skipped when a notebook is restarted. PANNs downloads its own checkpoint on first use, and `ffmpeg` is needed for a few audio files.

**On Google Colab**, clone the repository to `/content/LARK-Net` and install the requirements before running a notebook. Outputs are then saved to `MyDrive/LARKNet`.

## Notebooks

| | Notebook | Contents |
|---|---|---|
| 01 | [Download](notebooks/01_download_data.ipynb) | recordings and credits |
| 02 | [Features](notebooks/02_extract_features.ipynb) | chunks, spectrograms, handcrafted features, embeddings |
| 03 | [Classical baselines](notebooks/03_baseline_classical.ipynb) | SVM, random forest, XGBoost |
| 04 | [EfficientNet-B0](notebooks/04_baseline_efficientnet.ipynb) | fine-tuned baseline |
| 05 | [PANNs baselines](notebooks/05_baseline_panns.ipynb) | logistic regression and XGBoost on embeddings |
| 06 | [Joint training](notebooks/06_joint_training.ipynb) | joint models and single streams |
| 07 | [**LARK-Net**](notebooks/07_larknet.ipynb) | staged training of all variants |
| 08 | [Ablations](notebooks/08_ablations.ipynb) | gate, auxiliary loss, staged training |
| 09 | [Efficiency and noise](notebooks/09_efficiency_noise.ipynb) | CPU time, data efficiency, white noise |
| 10 | [Results](notebooks/10_results.ipynb) | tables, McNemar tests, figures |

```text
LARK-Net/
├── src/          data, features, models and training loop
├── notebooks/    experiments in running order
├── metadata/     recording identifiers and split
├── models/       trained weights
├── results/      scores and test predictions
└── assets/       README graphics
```

## Data

The dataset has 981 [Xeno-canto](https://xeno-canto.org) recordings, cut into 3,738 chunks and split 70/15/15 by recording. Audio is not redistributed. [`metadata/metadata_split.csv`](metadata/metadata_split.csv) lists every recording with its recordist, licence and split, and notebook 01 downloads them. Each recording keeps the Creative Commons licence chosen by its recordist.

<details>
<summary><b>Species and number of recordings</b></summary>

| Species | Scientific name | Recordings |
|---|---|---:|
| Common Tailorbird | *Orthotomus sutorius* | 150 |
| Asian Koel | *Eudynamys scolopaceus* | 133 |
| White-throated Kingfisher | *Halcyon smyrnensis* | 119 |
| Puff-throated Babbler | *Pellorneum ruficeps* | 104 |
| Common Iora | *Aegithina tiphia* | 102 |
| White-cheeked Barbet | *Psilopogon viridis* | 99 |
| Purple-rumped Sunbird | *Leptocoma zeylonica* | 78 |
| Red-whiskered Bulbul | *Pycnonotus jocosus* | 72 |
| Malabar Whistling Thrush | *Myophonus horsfieldii* | 69 |
| Greater Coucal | *Centropus sinensis* | 55 |

</details>

<details>
<summary><b>Notes on reproducing the numbers</b></summary>

- `LARK-Net-Lite v2` in the code and result files is LARK-Net-Lite in the paper. `LARK-Net` and `LARK-Net-Lite` without `v2` are the jointly trained versions from notebook 06.
- The noise test uses the saved seed-42 LARK-Net models and retrains the SVM and EfficientNet-B0. The SVM there uses a different random state, so its score without noise is 0.744, against 0.750 for seed 42 in the main results.
- Species needed at least 60 usable recordings. Greater Coucal was included with 55.
- GPU training is not fully deterministic, so retrained models can differ slightly from the published scores.

</details>

## Citation

```bibtex
@unpublished{larknet,
  title  = {{LARK-Net}: A Lightweight Gated Dual-Stream Network with Two-Stage Training for Regional Bird Species Identification},
  author = {Ghosh, Prithwish and Chakrabarty, Sushmita and Kundu, Aurghyadip and Mukhopadhyay, Subhojeet and Pahari, Debjit and Sur, Sayanjib},
  note   = {Manuscript}
}
```

## Licence

The code is released under the [MIT Licence](LICENSE). The Xeno-canto recordings are not covered by it and keep their own Creative Commons licences, many of which do not allow commercial use.
