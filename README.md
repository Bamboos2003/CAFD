<div align="center">

<h1>Learning to Reason with Compressed Context: Ground-Truth-Free Adaptation of OmniLLMs via Self-Distillation</h1>

<p><strong>CAFD: Compressed-Context Adaptation via Full-Context Distillation</strong></p>

<p>
  <a href="https://arxiv.org/abs/2609.39953"><img src="https://img.shields.io/static/v1?label=arXiv&amp;message=Paper&amp;color=red&amp;logo=arxiv" alt="arXiv Paper"></a> &ensp;
  <a href="https://github.com/Bamboos2003/CAFD"><img src="https://img.shields.io/badge/GitHub-Code-black?logo=github" alt="GitHub Code"></a> &ensp;
  <a href="https://github.com/Bamboos2003/CAFD/stargazers"><img src="https://img.shields.io/github/stars/Bamboos2003/CAFD?style=social" alt="GitHub Stars"></a>
</p>

<p>
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Jianghao Wang</ins></a><sup>1</sup>&emsp;
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Ke Meng</ins></a><sup>2</sup>&emsp;
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Jian Li</ins></a><sup>2</sup>&emsp;
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Chi Cheng</ins></a><sup>2</sup>&emsp;
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Longyu Qi</ins></a><sup>2</sup><br>
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Liyin Liang</ins></a><sup>2</sup>&emsp;
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Yifeng Qian</ins></a><sup>2</sup>&emsp;
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Chunbo Lai</ins></a><sup>2</sup>&emsp;
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Yutian Lin</ins></a><sup>1,†</sup>&emsp;
  <a href="https://github.com/Bamboos2003/CAFD"><ins>Zeyu Wang</ins></a><sup>1,†</sup>
</p>

<p><sup>†</sup> Corresponding authors</p>

<p>
  <sup>1</sup> School of Computer Science, Wuhan University &emsp;
  <sup>2</sup> Didi Chuxing
</p>

</div>

![CAFD overview and aggregate results](assets/overview.png)

*CAFD complements token compression (top). Aggregate results before and after
adaptation with the default CAFD implementation (bottom). The red percentages
show recovery of the accuracy gap to full tokens.*

## 🔥 News

- **[2026/12/06]** 🚀 We released the CAFD training and evaluation code for Qwen2.5-Omni-7B.
- **[2026/09/30]** 📄 Our paper was released on [arXiv](https://arxiv.org/abs/2609.39953).

## 👀 Overview

CAFD is a ground-truth-free adaptation framework for OmniLLMs under existing
audio-video token compression. A full-context teacher supervises a student that
receives the compressed view of the same sample. This repository provides the
default implementation for Qwen2.5-Omni-7B, along with training controls, model
merging and evaluation.

- **Five compressors:** Uniform, DivPrune, DivPrune-Merge, OmniZip and SEATS.
- **Five training setups:** default CAFD, question-only, fixed-generic,
  reference-assisted CAFD and reference-target SFT.
- **Five benchmarks:** WorldSense, DailyOmni, AVUT, OmniVideoBench and Video-MME.

## 🏗️ Method

![Default CAFD implementation and deployment](assets/method.png)

*Overview of the default CAFD implementation.*

In the default online implementation, the compressed-context student samples a
response on-policy. The full-context EMA teacher provides next-token distributions
along the student's generated prefixes. The student learns to match those
distributions using Jensen–Shannon divergence (JSD) with pointwise clipping.
Training uses questions and options without reference answers or rationales.
Deployment uses the adapted student with the original compressor.

## 🔧 Installation

1. Clone this repository:

```bash
git clone https://github.com/Bamboos2003/CAFD.git
cd CAFD
```

2. Create and activate a Conda environment.

```bash
conda create -n cafd python=3.10 -y
conda activate cafd
```

3. If `ffmpeg` is missing, install it with your system package manager or run
   `conda install -c conda-forge ffmpeg -y` in the Conda environment.

4. Install PyTorch, the remaining Python dependencies and FlashAttention.

```bash
bash scripts/install.sh
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

Dependencies are listed in [<ins>`requirements.txt`</ins>](requirements.txt).
If building FlashAttention from source fails or takes too long, download a wheel from the
[<ins>official release</ins>](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.4.post1)
matching your Python, PyTorch, CUDA and C++ ABI. For the Linux x86_64 setup
above, select the wheel with `cu12torch2.7cxx11abiTRUE-cp310` in its filename.

```bash
pip install ./flash_attn-*.whl
```

## 📦 Model and Data

### Base model

Download the base model:

```bash
hf download Qwen/Qwen2.5-Omni-7B \
  --local-dir checkpoints/Qwen2.5-Omni-7B
```

### Training data

Our main experiments use a 5,700-sample MCQ subset of
[<ins>OmniVideo-100K</ins>](https://huggingface.co/datasets/MiG-NJU/OmniVideo-100K).
Follow the [<ins>data guide</ins>](docs/DATA.md#training-split) to download the
dataset and prepare the training manifests.

### Evaluation data

Follow the [<ins>data guide</ins>](docs/DATA.md#evaluation-layout) to download and
prepare the benchmarks. If you use a different directory layout, update the paths
in [<ins>`configs/datasets.json`</ins>](configs/datasets.json).

| Benchmark | Dataset | Evaluation script in `scripts/eval/` |
| --- | --- | --- |
| WorldSense | [<ins>WorldSense</ins>](https://huggingface.co/datasets/honglyhly/WorldSense) | [<ins>`worldsense.sh`</ins>](scripts/eval/worldsense.sh) |
| DailyOmni | [<ins>Daily-Omni</ins>](https://huggingface.co/datasets/liarliar/Daily-Omni) | [<ins>`dailyomni.sh`</ins>](scripts/eval/dailyomni.sh) |
| AVUT | [<ins>AVUT Human</ins>](https://huggingface.co/datasets/tsinghua-ee/AVUTBenchmark) | [<ins>`avut.sh`</ins>](scripts/eval/avut.sh) |
| OmniVideoBench | [<ins>OmniVideoBench</ins>](https://huggingface.co/datasets/NJU-LINK/OmniVideoBench) | [<ins>`omnivideobench.sh`</ins>](scripts/eval/omnivideobench.sh) |
| Video-MME | [<ins>Video-MME</ins>](https://huggingface.co/datasets/lmms-eval/Video-MME) | [<ins>`videomme.sh`</ins>](scripts/eval/videomme.sh) |

## 🚀 Training

Set the model and data paths and a new `OUTPUT_DIR` at the top of the
script, then run the default CAFD implementation:

```bash
bash scripts/train/cafd_default.sh
```

Defaults: **DivPrune, 5% training retention, 8 GPUs, 2 epochs and seed 42**.

A 5,700-sample CAFD run at 5% retention takes about **4.5 hours** on eight
RTX 6000D GPUs with BF16 and ZeRO-2. We recommend at least **32 GiB per GPU**
for pre-LLM compressors and **48 GiB per GPU** for SEATS.

All five training scripts support all five compressors:

| Script in `scripts/train/` | Training input and supervision |
| --- | --- |
| `cafd_default.sh` | Question + options; no reference answer or rationale |
| `cafd_question_only.sh` | Question without options or references |
| `cafd_fixed_generic.sh` | Media + one fixed instruction |
| `cafd_with_reference.sh` | Question + options; references supplied to the Teacher |
| `sft.sh` | Question + options with the reference rationale and answer as targets (reference-target SFT baseline) |

Edit the settings at the top of the chosen `.sh` file, then run it with `bash`.
For example, to use OmniZip at 15% training retention, set:

```bash
METHOD=omnizip
RETAINED_RATIO=0.15
```

- `METHOD`: `uniform`, `divprune`, `divprune_merge_weighted`, `omnizip`, `seats`.
- `RETAINED_RATIO`: `0.05`, `0.10`, `0.15`, `0.25`, `0.35`.

The scripts also expose `TRAINING_TYPE` (`cafd` or `sft`), `PROMPT_MODE`,
`CUDA_VISIBLE_DEVICES`, `GPUS`, epochs, gradient accumulation, learning rate,
seed and input/output paths. Keep `BATCH_SIZE=1` per GPU.
Match `GPUS` to the number of GPU IDs in `CUDA_VISIBLE_DEVICES`.
For SFT, keep `PROMPT_MODE=default`.
Other training settings are in
[<ins>`configs/training.json`</ins>](configs/training.json) and
[<ins>`configs/zero2.json`</ins>](configs/zero2.json).

## 🔀 Merge

Set `RUN_DIR` to the training run or saved checkpoint, `MODEL_PATH` to the base
model used for training, and `OUTPUT_DIR` to a new directory in `scripts/merge.sh`.
Then run:

```bash
bash scripts/merge.sh
```

Final checkpoint saving and LoRA merging take about **1–2 minutes** combined.

## 📊 Evaluation

Set `MODEL_PATH` and a new `OUTPUT_DIR` in the chosen evaluation script, then run:

```bash
# All five benchmarks
bash scripts/eval/all.sh

# A single benchmark
bash scripts/eval/worldsense.sh
```

To evaluate another model or compression budget, edit the settings at the top
of the chosen evaluation script:

```bash
METHOD=omnizip
RETAINED_RATIO=0.15
MODEL_PATH="outputs/merged/omnizip_15_default"
OUTPUT_DIR="outputs/eval/omnizip_15_default/worldsense"
```

To evaluate before training, set `MODEL_PATH="checkpoints/Qwen2.5-Omni-7B"`.
To evaluate adapted weights, set it to your `scripts/merge.sh` output directory.
Either works with any `METHOD`; use `METHOD=full` to evaluate without token compression.
Use `LIMIT=10` for a quick test or `LIMIT=all` for the full benchmark.
`all.sh` writes each benchmark to its own subdirectory under a new `OUTPUT_DIR`.

**Evaluation always uses the same multiple-choice prompt, regardless of the
training setup.**

For single-GPU evaluation at 5% DivPrune retention, we recommend at least
**32 GiB** for WorldSense, DailyOmni, AVUT, or OmniVideoBench and **80 GiB**
for Video-MME. The paper's 84 GiB GPUs are a reference for higher retention
budgets and full-token runs.

## 📈 Results

Set the output paths explicitly. The scripts use this layout in their examples:

```text
outputs/
├── train/TRAIN_RUN_NAME/
├── merged/TRAIN_RUN_NAME/
└── eval/EVAL_RUN_NAME/BENCHMARK/
```

Training saves the final LoRA adapter, intermediate checkpoints and training
logs. Evaluation saves `evaluation_results.json` with per-sample predictions and
`accuracy_metrics.json` with accuracy, token retention, analytical prefill cost,
latency and peak GPU memory.

For a new evaluation, keep `RESUME=false` and choose an `OUTPUT_DIR` that does not
exist. To resume an interrupted run, set `RESUME=true` in the single-benchmark
script and reuse the same settings and output directory. See
[<ins>metrics</ins>](docs/METRICS.md) for metric definitions.

## 📁 Repository Structure

```text
cafd/
├── compressors/      # Uniform, DivPrune, DivPrune-Merge, OmniZip and SEATS
├── models/           # Qwen model integration
├── data/             # Training data and prompt builders
├── training/         # CAFD and SFT
└── evaluation/       # Benchmark inference, scoring and statistics
scripts/              # Installation, training, merge and evaluation
configs/              # Dataset paths, training settings and compression budgets
datasets/             # Preparation lists, downloaded data and generated manifests
tools/                # Data preparation and optional data checks
docs/                 # Data preparation and metrics
```

## 🤝 Acknowledgements

We are grateful to the [<ins>Qwen2.5-Omni</ins>](https://github.com/QwenLM/Qwen2.5-Omni)
team for the base model, the authors of
[<ins>DivPrune</ins>](https://github.com/vbdi/divprune),
[<ins>OmniZip</ins>](https://github.com/KD-TAO/OmniZip) and
[<ins>SEATS</ins>](https://github.com/xxayt/SEATS) for their compression implementations,
and the [<ins>OPSD</ins>](https://github.com/siyan-zhao/OPSD) authors for their
self-distillation code. These openly shared models and implementations were
valuable foundations for developing CAFD.

## ✏️ Citation

If you find this work useful, please consider citing:

```bibtex
@misc{wang2026cafd,
      title={Learning to Reason with Compressed Context: Ground-Truth-Free Adaptation of OmniLLMs via Self-Distillation},
      author={Jianghao Wang and Ke Meng and Jian Li and Chi Cheng and Longyu Qi and Liyin Liang and Yifeng Qian and Chunbo Lai and Yutian Lin and Zeyu Wang},
      year={2026},
      eprint={2609.39953},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2609.39953},
}
```

## 📜 License

CAFD's original code is released under [<ins>Apache-2.0</ins>](LICENSE). Third-party
components retain their [<ins>original licenses</ins>](THIRD_PARTY_NOTICES.md).
