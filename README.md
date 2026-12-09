# LLM Fine-Tuning: LoRA vs QLoRA

A practical comparison of **LoRA and QLoRA fine-tuning** using Qwen2.5-0.5B-Instruct on a programming instruction dataset.

This project explores parameter-efficient fine-tuning (PEFT), 4-bit quantization, training efficiency, validation loss, and generated-code quality.

## Project Overview

Fine-tuning large language models can require substantial GPU resources. Parameter-efficient fine-tuning techniques make experimentation more accessible by updating a small subset of model parameters instead of the entire model.

In this project, I implemented and compared:

- **Base Model:** Original Qwen2.5-0.5B-Instruct.
- **LoRA:** Low-Rank Adaptation using trainable adapter layers.
- **QLoRA:** LoRA fine-tuning with 4-bit NF4 quantization.

The goal was to evaluate how these approaches compare in validation loss, training time, GPU memory observations, and manually assessed generation quality.

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- BitsAndBytes
- Accelerate
- Google Colab

## Model and Dataset

| Configuration | Value |
|---|---|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Dataset | flwrlabs/code-alpaca-20k |
| Selected examples | 800 |
| Training samples | 720 |
| Validation samples | 80 |
| Maximum sequence length | 512 |
| Training epochs | 2 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| QLoRA quantization | 4-bit NF4 |
| Compute precision | FP16 |

The 800 examples were selected reproducibly using seed 42.

## Implementation

### 1. LoRA Fine-Tuning

Applied Low-Rank Adaptation to the attention and MLP projection layers:

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

Trainable parameters: **4,399,104 (0.8826%)**.

### 2. QLoRA Fine-Tuning

Applied 4-bit quantization using BitsAndBytes with:

- NF4 quantization
- Double quantization
- FP16 compute
- LoRA adapters

The same dataset split and principal training hyperparameters were used for both fine-tuning methods.

## Results

### Validation Loss

| Model | Validation Loss |
|---|---:|
| Base | 2.428929 |
| LoRA | **0.686567** |
| QLoRA | 0.713469 |

LoRA achieved the lowest validation loss in this experiment.

## Visual Results

### Manual Generation Evaluation

This chart compares the average manually assigned scores across the base model, LoRA, and QLoRA.

![Manual Evaluation Comparison](results/manual_evaluation_chart.png)

### Validation Loss Comparison

This chart compares validation loss across all three models. Lower loss indicates better next-token prediction on the validation sequences.

![Validation Loss Comparison](results/validation_loss_chart.png)



### Manual Generation Evaluation

Generated responses were assessed on 20 prompts selected from the validation split, using a 0–4 rubric.

| Model | Total Score | Average Score | Percentage |
|---|---:|---:|---:|
| Base | 56/80 | 2.8/4 | 70.0% |
| LoRA | 54/80 | 2.7/4 | 67.5% |
| QLoRA | **58/80** | **2.9/4** | **72.5%** |

QLoRA achieved the highest manual evaluation score, while LoRA achieved the lowest validation loss.

### Training Performance

| Metric | LoRA | QLoRA |
|---|---:|---:|
| Training time | 4.11 min | 5.15 min |
| Observed peak GPU memory | 4.53 GB | 8.09 GB |
| Trainable parameters | 4.40M | 4.40M |

**Memory measurement caveat:** These peak-memory readings were collected sequentially in the same Colab runtime, where previous model objects may still have occupied GPU memory. They should not be interpreted as a controlled comparison of LoRA and QLoRA memory requirements.

## Key Findings

1. Both fine-tuned models achieved substantially lower validation loss than the base model.
2. LoRA produced the lowest validation loss.
3. QLoRA achieved the highest score in the 20-example manual evaluation.
4. Lower validation loss did not automatically translate into a higher manual generation score.
5. Fine-tuning outcomes depend on the dataset, training configuration, evaluation methodology, and task.

## Project Structure

```text
llm-finetuning/
│
├── notebooks/
│   └── mini-llm-finetuning.ipynb
│
├── results/
│   ├── final_experiment_results.json
│   ├── lora_metrics.json
│   ├── qlora_metrics.json
│   ├── manual_scoring.csv
│   ├── manual_evaluation_summary.csv
│   ├── evaluation_results.json
│   ├── manual_evaluation_chart.png
│   └── validation_loss_chart.png
│
├── adapters/
│   ├── lora_adapter/
│   └── qlora_adapter/
│
├── README.md
└── requirements.txt
```

The structure above describes the intended repository organization. The adapter directories contain the fine-tuned adapter weights and their configuration files.

## Limitations

- The experiment used only 800 examples from a larger dataset.
- Training was limited to two epochs.
- Manual evaluation covered only 20 prompts.
- Manual scoring is subjective and was not performed by multiple independent evaluators.
- The 20 manual evaluation prompts came from the validation split, not an independent test set.
- Validation loss was calculated over the formatted sequences, including prompt and response tokens.
- Validation loss measures token prediction, not functional code correctness.
- GPU memory measurements were not isolated experimental measurements.
- No statistically significant performance improvement has been established.

## Future Improvements

- Evaluate on a separate, untouched test dataset.
- Increase dataset size and training epochs.
- Compare different LoRA ranks and learning rates.
- Measure GPU memory in isolated runtime sessions.
- Evaluate code correctness using executable test cases.
- Compare inference latency and model loading requirements.
- Experiment with larger open-weight models.

## Conclusion

This project provided hands-on experience with parameter-efficient fine-tuning, LoRA adapters, 4-bit quantization, Hugging Face training workflows, and model evaluation.

The experiment showed that LoRA achieved the lowest validation loss, while QLoRA achieved the highest score in the small manual evaluation sample. These results highlight why model evaluation should consider both quantitative metrics and generated outputs.

**The objective was not simply to fine-tune a model, but to understand and experimentally compare two widely used fine-tuning approaches.**