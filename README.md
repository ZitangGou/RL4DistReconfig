# RL4DistReconfig

## Reinforcement Learning for LLM-based Distribution Network Reconfiguration with Verifiable Structural Rewards

Official implementation. The pipeline fine-tunes Llama-3.1-8B on XML-structured
distribution network reconfiguration (DNR) tasks: supervised fine-tuning on
XML-formatted examples, followed by verifier-guided reinforcement learning
with GRPO. The verifier checks graph validity and topology matching without
requiring a simulator during RL training.

---

## Installation

SFT environment:

```bash
pip install -r requirements_sft.txt
```

RL environment uses [veRL](https://github.com/volcengine/verl) v0.4.1 with vLLM.
See the official documentation for installation and Docker images:

https://verl.readthedocs.io

---

## Datasets

Network configuration datasets originate from
[grid-datasets](https://github.com/panaschristou/grid-datasets), with raw
simulation CSVs hosted on Hugging Face at
[panaschristou/power-system-grid-reconfiguration-unprocessed](https://huggingface.co/datasets/panaschristou/power-system-grid-reconfiguration-unprocessed).
Download `samples_33bus.csv`, `samples_69bus.csv`, and `samples_84bus.csv` into
`Dataset/Unprocessed/`:

```bash
huggingface-cli download panaschristou/power-system-grid-reconfiguration-unprocessed \
  samples_33bus.csv samples_69bus.csv samples_84bus.csv \
  --repo-type dataset --local-dir Dataset/Unprocessed
```

Preprocessed Parquet files (`Dataset/verl/train_33_69_84_nodes_full_xml/{train,validation}.parquet`,
17,520 rows each) are already included in this repository for RL training.
Building `Dataset/Processed_xml/train_33_69_84_nodes_full_xml.csv` (52,560 rows:
17,520 train / 17,520 validation / 17,520 test) from `Dataset/Unprocessed/`
provides the SFT training split and full 17,520-sample test split.

Included veRL Parquet splits under `Dataset/verl/`:

| Dataset | Description |
|---------|-------------|
| `train_33_69_84_nodes/` | Mixed 33/69/84-bus (original format) |
| `train_33_69_84_nodes_open_lines_xml/` | Open-lines XML schema |
| `train_33_69_84_nodes_full_xml/` | Full XML with node voltages and system loss |

To generate XML-formatted CSVs from raw samples:

```bash
bash Dataset/build_xml_processed_from_unprocessed.sh         # open-lines XML
OUTPUT_MODE=full_output OUTPUT_NAME=train_33_69_84_nodes_full_xml \
  bash Dataset/build_xml_processed_from_unprocessed.sh       # full XML
```

To convert CSVs to veRL Parquet format:

```bash
bash RL/verl/prepare_verl_data.sh
```

---

## Training

### Step 1: Supervised Fine-Tuning

```bash
bash SFT/train_llama_ce.sh
```

This trains the three-epoch Schema SFT warm start used in Table II. For the
LLM4DistReconfig prior-method custom-loss comparison, run
`bash SFT/train_llama_custom.sh` separately.

### Step 2: Merge the Schema SFT adapter

```bash
bash SFT/merge_adapter.sh
```

The default input is the final adapter from Step 1. Both GRPO runs below
start from its merged model.

### Step 3: Train the two GRPO variants

```bash
USE_KL_LOSS=False RUN_NAME=grpo_full_xml_no_kl bash RL/verl/train_verl_grpo.sh
USE_KL_LOSS=True RUN_NAME=grpo_full_xml_with_kl bash RL/verl/train_verl_grpo.sh
```

The default is GRPO without KL. The separate run directories keep both variants'
checkpoints and configurations.

## Evaluation

After generating the full XML CSV from the raw data above, evaluate the merged
Schema SFT model on all 17,520 test examples across the three networks:

```bash
OUTPUT_XML_FORMAT=full_xml SPLIT=test NUM_SAMPLES=-1 bash Eval/eval_xml_lora.sh
```

For each GRPO variant, use the same command with `BASE_MODEL` set to its
exported model, or set `BASE_MODEL` to the merged SFT model and `ADAPTER_PATH`
to the corresponding exported LoRA adapter. Set a separate `OUTPUT_DIR` and
`ADAPTER_NAME` for each run. Validity is reported over parsed examples.

---

## Repository Structure

```
Dataset/              Preprocessed Parquet datasets and data preparation scripts
RL/verl/              veRL GRPO training launcher and reward adapter
RL/reward.py          Core reward implementation
SFT/                  Supervised fine-tuning and LoRA merging
Eval/                 vLLM-based evaluation
utils/                Shared utilities (parsing, metrics, model loading)
tests/                CPU unit and smoke tests
LICENSE               Apache License 2.0
```

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@inproceedings{gou2026rl4distreconfig,
  title={Reinforcement Learning for LLM-based Distribution Network Reconfiguration with Verifiable Structural Rewards},
  author={Gou, Zitang and Zhao, Zhen and Zhao, Bochao and Li, Qiaoqiao and Bai, Lei},
  booktitle={2026 IEEE Conference on Energy Internet and Energy System Integration (EI2)},
  year={2026}
}
```

---

## License & Acknowledgments

This repository is released under the [Apache-2.0 License](LICENSE).
It builds upon
[LLM4DistReconfig](https://github.com/panaschristou/LLM4DistReconfig) (Apache-2.0),
[grid-datasets](https://github.com/panaschristou/grid-datasets), and
[veRL](https://github.com/volcengine/verl) (Apache-2.0).
