# Data preparation

Download the datasets from their authors. The table lists the files used for
training and evaluation and the revisions used in the paper. Run the commands
below from the CAFD repository root.

| Dataset | Source | Files used | Paper revision |
| --- | --- | --- | --- |
| OmniVideo-100K | [MiG-NJU/OmniVideo-100K](https://huggingface.co/datasets/MiG-NJU/OmniVideo-100K) | `train_mcq_30k.jsonl`, `videos.tar.part_*` | `fc57fe1fdaf688a12bfea9cbc7683a89d68bc686` |
| WorldSense | [honglyhly/WorldSense](https://huggingface.co/datasets/honglyhly/WorldSense) | `worldsense_qa.json`, `videos/*.mp4` | `850b3266ff95b3949aa2cf30927c79a780964ec2` |
| DailyOmni | [liarliar/Daily-Omni](https://huggingface.co/datasets/liarliar/Daily-Omni) | `qa.json`, extracted `Videos/` | `bf5a6ee4c829510b7a14869e3104efeafc330b07` |
| AVUT | [tsinghua-ee/AVUTBenchmark](https://huggingface.co/datasets/tsinghua-ee/AVUTBenchmark) | **Human** `AV_Human_data.json` and its videos | `558ca95ac16c972a4de2028fbecef2a8b82fdb00` |
| OmniVideoBench | [NJU-LINK/OmniVideoBench](https://huggingface.co/datasets/NJU-LINK/OmniVideoBench) | `data.parquet`, extracted `videos/` | `1b1aa0899fca5aa92e4fe5dcd3b60be58efff6ca` |
| Video-MME | [lmms-eval/Video-MME](https://huggingface.co/datasets/lmms-eval/Video-MME) | `videomme/test-00000-of-00001.parquet` and video MP4s | `ead1408f75b618502df9a1d8e0950166bf0a2a0b` |

## Training split

```bash
hf download MiG-NJU/OmniVideo-100K --repo-type dataset \
  --revision fc57fe1fdaf688a12bfea9cbc7683a89d68bc686 \
  --include "train_mcq_30k.jsonl" "videos.tar.part_*" \
  --local-dir datasets/downloads/OmniVideo-100K
```

The video archive parts total about 49 GiB. Join and extract them in order
directly into the download directory:

```bash
cat datasets/downloads/OmniVideo-100K/videos.tar.part_* | \
  tar -xf - -C datasets/downloads/OmniVideo-100K
```

The MP4 files should be under `datasets/downloads/OmniVideo-100K/videos/`.
Edit the paths and `SUBSET` in [`scripts/prepare_data.sh`](../scripts/prepare_data.sh):

- `paper_5700` (default): the paper's 5,700 MCQs, using the exact IDs and order
  in [`train_seed42.json`](../datasets/data_preparation/train_seed42.json).
- `full_mcq`: all 29,841 MCQs prepared using the same rules.

Set `OUTPUT_DIR` to a directory that does not yet exist:

```bash
bash scripts/prepare_data.sh
```

Set `DATA_DIR` in the training script to the generated manifest directory and
`VIDEO_DIR` to the extracted video directory. Manifests contain absolute video
paths; regenerate them if you move the videos.

## Evaluation layout

To download an evaluation dataset at the paper revision, use
`hf download REPOSITORY --repo-type dataset --revision REVISION --local-dir DESTINATION`
with the repository and revision from the table.

Use these local directory names under `datasets/downloads/` to match
[`configs/datasets.json`](../configs/datasets.json), or update the config for your paths:

- `WorldSense`: extract `worldsense_videos_*.zip` so the MP4s are directly in `videos/`.
- `DailyOmni`: extract `Videos.tar` in the download directory, keeping its `Videos/` tree.
- `AVUTBench`: keep `AV_Human_data.json` and the upstream video directory tree as downloaded.
- `OmniVideoBench`: accept the dataset's access terms on Hugging Face and sign
  in with `hf auth login` before downloading. Rename the downloaded `videos/`
  directory to `original_videos/` for the preparation step below, leaving
  `data.parquet` in the dataset root.
- `Video-MME`: extract `videos_chunked_*.zip` so the MP4s are directly in `data/`.

Convert the Video-MME annotations to an Arrow stream:

```bash
python tools/prepare_videomme.py \
  --parquet datasets/downloads/Video-MME/videomme/test-00000-of-00001.parquet \
  --output datasets/downloads/Video-MME/video-mme-test.arrow
```

### AVUT and OmniVideoBench transcoding

To reproduce the paper's prepared videos, use the recorded repair lists:
[AVUT](../datasets/data_preparation/avutbench_transcodes.json) (397 videos)
and [OmniVideoBench](../datasets/data_preparation/omnivideobench_transcodes.json)
(`video_605.mp4` only). The tool transcodes the listed MP4s to H.264 and copies
the rest unchanged. The lists contain the encoding settings, including faststart
for AVUT only.

Keep AVUT’s downloaded directory structure. The script finds the 691 videos
listed in `AV_Human_data.json` and prepares them for evaluation.

```bash
python tools/prepare_videos.py --dataset avut \
  --input-dir datasets/downloads/AVUTBench \
  --output-dir datasets/downloads/AVUTBench/AV_Human_videos_h264
python tools/prepare_videos.py --dataset omnivideobench \
  --input-dir datasets/downloads/OmniVideoBench/original_videos \
  --output-dir datasets/downloads/OmniVideoBench/videos
```

The default config reads the prepared videos at the paths above. Use separate
input and output directories; the tool refuses to overwrite existing videos.
Temporary files are written to `/tmp` by default. Use `--work-dir` to choose
a different directory.

Optionally run `python tools/check_data.py` to verify that the evaluation
annotations and referenced videos are available.
