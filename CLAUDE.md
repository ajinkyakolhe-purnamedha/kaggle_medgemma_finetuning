# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MedGemma fine-tuning project for the **Kaggle MedGemma Impact Challenge**. The goal is to build a **Danger Sign Recognition Engine** that helps ASHA (Accredited Social Health Activist) workers in rural India triage maternal and newborn emergencies. The model takes symptom descriptions (Hindi-English mix) and outputs triage decisions: REFER IMMEDIATELY / REFER / MONITOR / TREAT AT HOME.

## Commands

```bash
# Generate synthetic training dataset (180 examples → data/part1_danger_signs.jsonl)
python generate_dataset_part1.py

# Fine-tune MedGemma (run on Kaggle/Colab with GPU, not locally)
# Upload data/part1_danger_signs.jsonl as Kaggle dataset first
python finetune_medgemma_danger_signs.py
```

No test suite, linter, or build system exists. The fine-tuning script requires a GPU with 16GB+ VRAM (Kaggle T4/P100 or Colab A100).

## Architecture

```
Clinical Source Material (book-no-{2,6,7}.pdf)
    ↓  extracted into
which_features.md (decision trees: 12 conditions with triage rules)
    ↓  used by
generate_dataset_part1.py (template-based synthetic data generation)
    ↓  produces
data/part1_danger_signs.jsonl (HF chat format: system/user/assistant messages)
    ↓  consumed by
finetune_medgemma_danger_signs.py (QLoRA SFT on google/medgemma-4b-it)
    ↓  outputs
medgemma-4b-asha-danger-signs/ (LoRA adapter weights)
```

## Key Design Decisions

- **Text-only fine-tuning**: Uses `AutoModelForCausalLM` (not `AutoModelForImageTextToText` from the official vision tutorial in `fine_tune_with_hugging_face.py`)
- **QLoRA 4-bit NF4**: Fits training on 16GB GPUs. Config: r=16, alpha=16, all-linear targets
- **Part 1 scope**: Currently covers maternal danger signs (M1-M6) and newborn danger signs (N1-N6). Part 2 (child illness: diarrhea, ARI, fever) is defined in `which_features.md` but not yet implemented
- **Dataset format**: JSONL with `{messages: [{role: "system"}, {role: "user"}, {role: "assistant"}]}` — standard HF chat format compatible with TRL's SFTTrainer
- **Bilingual templates**: User messages mix Hindi and English to match real ASHA communication patterns

## File Roles

| File | Role |
|------|------|
| `generate_dataset_part1.py` | Dataset generator: 12 branches × 15 templates = 180 examples |
| `finetune_medgemma_danger_signs.py` | Training script adapted for text-only QLoRA SFT |
| `fine_tune_with_hugging_face.py` | Official Google reference notebook (image+text, not used directly) |
| `which_features.md` | Ground-truth clinical decision trees for Parts 1 & 2 |
| `problem.md` | Project goal and motivation |
| `kaggle_competition.md` | Competition rules and judging criteria |

## Dependencies (install on GPU runtime)

`bitsandbytes datasets peft transformers trl accelerate torch`
