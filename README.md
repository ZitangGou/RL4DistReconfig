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
[grid-datasets](https://github.com/panaschristou/grid-datasets).
Place `samples_33bus.csv`, `samples_69bus.csv`, and `samples_84bus.csv` under
`Dataset/Unprocessed/`. Build the full XML CSV below to generate the test split.

Preprocessed Parquet datasets are provided under `Dataset/verl/`:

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
```
