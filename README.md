# DynaCLIP: A Novel Framework for Video-Text Retrieval via Dynamic Curriculum Learning and Adaptive Prompt Mixture-of-Experts

**Ning Chen, Xingming Liao, Chengzhong Lin, Zhuowei Wang, Peijian Zeng**  
Guangdong University of Technology · IEEE International Conference on Data Mining (ICDM), 2025

[Paper (DOI)](https://doi.org/10.1109/ICDM65498.2025.00019) · [Scored TEMPO training set](data/tempo/tempoTL+didemo+CL_train.json.gz) · [Benchmark results](#benchmark-results) · [Downloads](#downloads) · [Reproduce the experiments](#training-and-evaluation) · [Citation](#citation)

DynaCLIP learns to distinguish the order of events in video. For example, “sit before standing” and “stand before sitting” describe the same actions but match different videos. DynaCLIP combines a curriculum based on caption difficulty with soft prompts conditioned on each candidate video and query.

![Figure 2 from the paper. The curriculum selects training examples by difficulty, and APMoE combines dynamic and static prompts for the text encoder.](docs/framework.png)

## Method

- **Curriculum Learning (CL)** assigns each TEMPO training caption a difficulty score based on verb abstractness and semantic similarity. The eligible training pool grows from the easiest 70% to the full split. [Curriculum implementation](package/curriculum_learning.py)
- **Adaptive Priority-based Policy Optimization (APPO)** learns which eligible difficulty tier to sample from using validation feedback. The TEMPO runner shuffles the selected examples before batching. [Policy](package/models/appo.py) · [Training schedule](experiments/tempo_full.py)
- **Adaptive Prompt-based Mixture-of-Experts (APMoE)** generates a dynamic prompt from the candidate video and uses video and text features to select four of 16 static experts. Their weighted prompts are added to the dynamic prompt and passed to the final two text encoder layers. [Prompt generator and router](package/models/apmoe.py) · [Candidate-pair scoring](package/models/dynaclip.py)

## Scored TEMPO training set

The release includes **28,427 training annotations from 3,904 distinct videos**. Each JSON record contains the caption, video ID, event pair, temporal annotations and three score fields. The scores are precomputed. [Download the training annotations (.json.gz, 5.3 MiB)](data/tempo/tempoTL+didemo+CL_train.json.gz)

| JSON field | Meaning | Observed range |
| --- | --- | ---: |
| `Abstraction_Score` | Abstractness of the action expressed in the caption | 0–10 |
| `similarity_score` | Semantic similarity score | 2–9 |
| `Total Score` | Arithmetic mean of the two scores, used to order examples in the curriculum | 2–9 |

For example, annotation `before_42895` has an abstractness score of 3 and a similarity score of 4, giving a curriculum score of 3.5. To install the annotations at the path read by the trainer, run these commands from the repository root.

```sh
annotation_dir=all_datasets/Tempo/TEMPO/initial_release_data/CL_data
mkdir -p "$annotation_dir"
gzip -dc data/tempo/tempoTL+didemo+CL_train.json.gz > "$annotation_dir/tempoTL+didemo+CL_train.json"
echo "851ef2f9a2d4ac530de6e3877a5c6f88449b15a8ac36e1340bf22756662a9e83  $annotation_dir/tempoTL+didemo+CL_train.json" | sha256sum -c -
```

## Benchmark results

These are the **seed-42 reproduction runs from this release**. Each row reports the full test split using that arm's validation-selected epoch. Both arms start from the same pretrained VideoCLIP weights. On TEMPO both arms use CL and APPO. On Charades and CharadesEgo both arms train on the full shuffled split.

| Dataset | Test examples | APMoE | Selected epoch | R@1 (%) ↑ | R@5 (%) ↑ | R@10 (%) ↑ | Median rank ↓ | A-time (%) ↑ | GM ↑ |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TEMPO v4 | 1,000 | Off | 20 | 8.244 | 36.069 | 51.969 | 9 | 63.00 | 10.35 |
| TEMPO v4 | 1,000 | On | 25 | 8.244 | 33.787 | 51.859 | 10 | 64.40 | 10.90 |
| Charades v3 | 1,000 | Off | 9 | 4.894 | 15.451 | 22.841 | 48 | 80.80 | 12.28 |
| Charades v3 | 1,000 | On | 8 | 4.511 | 14.971 | 23.225 | 51 | 80.90 | 11.81 |
| CharadesEgo v3 | 420 | Off | 1 | 8.597 | 22.851 | 33.484 | 27 | 67.38 | 12.22 |
| CharadesEgo v3 | 420 | On | 5 | 7.014 | 20.814 | 27.149 | 37 | 70.48 | 11.98 |

**A-time** is the percentage of examples for which the video scores higher with its correct caption than with the event order reversed. The runner computes **GM** as `sqrt(R@1 × max(A-time − 50, 0))`, using percentage values. CharadesEgo shows the largest change in temporal accuracy (+3.10 percentage points) and a decrease in R@1 (−1.58 points).

## Getting started

The benchmark environment used Linux, Python 3.8.8 and PyTorch 1.12.1 with CUDA 11.6. From a Python 3.8 environment, run the following commands at the repository root.

```sh
python -m pip install pip==23.0
python -m pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r requirements.txt
```

## Downloads

Download the inputs for the datasets you plan to run. The four data archives come from the [Test of Time data server](https://isis-data.science.uva.nl/testoftime/datasets/). The authors provide their [dataset download script](https://github.com/bpiyush/TestOfTime/blob/main/setup/download_datasets.sh) and [VideoCLIP setup instructions](https://github.com/bpiyush/TestOfTime/blob/main/setup/env.md).

| Input | Download | Location after preparation |
| --- | --- | --- |
| TEMPO temporal annotations and evaluation splits | [tempo.zip](https://isis-data.science.uva.nl/testoftime/datasets/tempo.zip) | `all_datasets/Tempo/TEMPO/initial_release_data/` |
| DiDeMo video features used by TEMPO | [didemo.zip](https://isis-data.science.uva.nl/testoftime/datasets/didemo.zip) | `all_datasets/DiDeMo/feat/feat_how2_s3d/` |
| DynaCLIP scored TEMPO training annotations | [Training JSON (.gz)](data/tempo/tempoTL+didemo+CL_train.json.gz) | [Installation and checksum](#scored-tempo-training-set) |
| Charades temporal splits and video features | [charades.zip](https://isis-data.science.uva.nl/testoftime/datasets/charades.zip) | `all_datasets/Charades/` |
| CharadesEgo first-person temporal splits and video features | [charadesego.zip](https://isis-data.science.uva.nl/testoftime/datasets/charadesego.zip) | `all_datasets/CharadesEgo/` |
| BERT base uncased configuration, tokenizer and PyTorch weights | [BERT model files](https://huggingface.co/google-bert/bert-base-uncased/tree/main) | `bert-base-uncased/` |
| Original pretrained VideoCLIP | [checkpoint_best.pt](https://dl.fbaipublicfiles.com/MMPT/retri/videoclip/checkpoint_best.pt) | `external/requirements/fairseq/runs/retri/videoclip/checkpoint_best.pt` |

**Prepare the datasets.** The TEMPO archive starts at `TEMPO/`, so extract it one level deeper than the other archives. The commands below prepare all three benchmarks.

```sh
set -e
base=https://isis-data.science.uva.nl/testoftime/datasets
mkdir -p all_datasets/Tempo
for archive in tempo didemo charades charadesego; do
    curl -fL --retry 3 "$base/$archive.zip" -o "all_datasets/$archive.zip"
done
unzip -nq all_datasets/tempo.zip -d all_datasets/Tempo
for archive in didemo charades charadesego; do
    unzip -nq "all_datasets/$archive.zip" -d all_datasets
done
python setup/prepare_charades.py all_datasets Charades CharadesEgo
```

The preparation script converts the upstream `splits_public/` CSV files into the input files expected by the Charades loaders and preserves row order. For TEMPO, unpack the scored annotations using the [training set instructions](#scored-tempo-training-set).

**Prepare the pretrained models.** Run these commands from the repository root. Both experiment arms initialize from the original VideoCLIP checkpoint, whose SHA-256 the runner verifies before training.

```sh
set -e
bert=https://huggingface.co/google-bert/bert-base-uncased/resolve/main
ckpt=external/requirements/fairseq/runs/retri/videoclip
mkdir -p bert-base-uncased "$ckpt"
for file in config.json vocab.txt tokenizer.json tokenizer_config.json pytorch_model.bin; do
    curl -fL --retry 3 "$bert/$file" -o "bert-base-uncased/$file"
done
curl -fL --retry 3 https://dl.fbaipublicfiles.com/MMPT/retri/videoclip/checkpoint_best.pt -o "$ckpt/checkpoint_best.pt"
```

## Training and evaluation

Run the TEMPO comparison on one GPU. The runner trains `none` and `apmoe` for 50 epochs each, then evaluates both the validation-selected and final checkpoints. Charades and CharadesEgo use 10 epochs per arm.

```sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.run_benchmarks_v3 --dataset tempo
```

To run all three datasets and generate the combined summary, use the suite command.

```sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.run_benchmarks_v3 --run-all
```

Each dataset produces a `comparison.json` under `results/`. The suite writes `results/all_benchmarks_v3_summary.json`. To run just the test stage for an arm after completing its training on the same checkout, use the command below.

```sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.run_benchmarks_v3 --dataset tempo --arm apmoe --stage test
```

Run the regression tests on CPU. The Charades integration test also uses the local datasets and pretrained inputs listed above.

```sh
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
```

## Citation

```bibtex
@inproceedings{chen2025dynaclip,
  author    = {Ning Chen and Xingming Liao and Chengzhong Lin and Zhuowei Wang and Peijian Zeng},
  title     = {{DynaCLIP}: A Novel Framework for Video-Text Retrieval via Dynamic Curriculum Learning and Adaptive Prompt Mixture-of-Experts},
  booktitle = {2025 IEEE International Conference on Data Mining (ICDM)},
  year      = {2025},
  pages     = {120--129},
  doi       = {10.1109/ICDM65498.2025.00019}
}
```

## Acknowledgments and licenses

The training pipeline builds on Test of Time and the fairseq MMPT implementation of VideoCLIP. The scored annotations extend the TEMPO-TL training captions. [Test of Time](https://github.com/bpiyush/TestOfTime) · [VideoCLIP](https://github.com/facebookresearch/fairseq/tree/main/examples/MMPT) · [TEMPO](https://arxiv.org/abs/1809.01337)

For source-code license information, see the [Test of Time license](LICENSE), the [fairseq license](external/fairseq/LICENSE) and the [MMPT licensing notice](external/fairseq/examples/MMPT/NOTICE.md).
