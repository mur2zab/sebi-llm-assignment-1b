"""Generate Assignment_1B_SEBI_V3.ipynb (nbformat v4)."""

import json
from pathlib import Path

cells = []


def md(text: str) -> None:
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.rstrip("\n").split("\n")],
        }
    )


def code(text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.rstrip("\n").split("\n")],
        }
    )


# ---------------------------------------------------------------------------
# Title & Overview
# ---------------------------------------------------------------------------
md("""# Assignment 1B — Domain LLM Adaptation & Production Optimization
**Enterprise Variant:** V3 — Regulatory Compliance Q&A Assistant (SEBI Investment Regulations)  
**Pipeline:** Domain PDFs (`≥ 300` pages) → Cleaning → Baseline (`bfloat16`) → Instruction Dataset (`54` pairs) → QLoRA Fine-Tuning → Decoding Strategies → Speculative Decoding → 4-bit NF4 Quantization → Production Cost Analysis (`₹ / 1M tokens`)

| Part | Component | Marks |
| :--- | :--- | :---: |
| **Part A** | Domain Data Collection & Baseline Model | 2 |
| **Part B** | QLoRA Instruction Fine-Tuning | 5 |
| **Part C** | Inference Optimization & Production Metrics | 8 |
| **TOTAL** | | **15** |

> **Important:** Run this notebook on a **CUDA GPU** (Colab T4/L4/A100 or BITS Lab GPU). The notebook uses bfloat16 when supported and float16 otherwise (including T4), so record this deviation from the brief if applicable. Model choice, batch size, and hourly GPU cost rate (`₹3.50/hr` for T4, `₹12.00/hr` for A100) are auto-detected below.""")

# ---------------------------------------------------------------------------
# Environment Setup & GPU Auto-Detection
# ---------------------------------------------------------------------------
md("""## 0. Environment Setup & GPU Auto-Detection""")

code("""# Install required libraries (safe to re-run in Colab or a lab environment)
!pip install -q "transformers==4.48.3" "peft==0.14.0" "bitsandbytes==0.51.0" "accelerate==1.3.0" "datasets==3.2.0" pandas""")

code("""import gc
import json
import os
import random
import time
from pathlib import Path

import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# Reproducibility
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Detect GPU and choose target/draft models + hourly rate automatically
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for 4-bit NF4 QLoRA and VRAM/throughput benchmarking.")

USE_BF16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
PRECISION_NAME = "bfloat16" if USE_BF16 else "float16"
print(f"Model precision  : {PRECISION_NAME}")

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

if vram_gb >= 35.0:
    GPU_TIER = "large-VRAM rate assumption"
    HOURLY_RATE_INR = 12.00
    TARGET_MODEL = "Qwen/Qwen2.5-3B-Instruct"
    DRAFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    MICRO_BATCH = 2
    GRAD_ACCUM = 4
else:
    GPU_TIER = "small-VRAM rate assumption"
    HOURLY_RATE_INR = 3.50
    TARGET_MODEL = "Qwen/Qwen2.5-3B-Instruct"
    DRAFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    MICRO_BATCH = 1
    GRAD_ACCUM = 8

print(f"GPU detected     : {gpu_name} ({vram_gb:.1f} GB VRAM) -> tier={GPU_TIER}")
print(f"Hourly cost rate : ₹{HOURLY_RATE_INR:.2f}/hr")
print(f"Target model     : {TARGET_MODEL}")
print(f"Draft model      : {DRAFT_MODEL} (same Qwen2.5 tokenizer family)")

# Single tokenizer used across ALL steps (do not mix tokenizers)
tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"Tokenizer loaded : vocab_size={tokenizer.vocab_size}, pad_token={tokenizer.pad_token!r}")

def free_cuda():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

def peak_vram_gb():
    return torch.cuda.max_memory_allocated() / (1024 ** 3)""")

# ---------------------------------------------------------------------------
# PART A — Step 1
# ---------------------------------------------------------------------------
md("""---
## PART A — Domain Data Collection & Baseline Model [2 Marks]

### Step 1 — Domain Data Collection & Cleaning [1 Mark]
We collected **6 official SEBI investment-regulation PDFs** (from `sebi.gov.in`) totaling **425 raw pages** — comfortably above the **300-page minimum** requirement.

Cleaning pipeline (implemented in `prepare_corpus.py`, run locally to generate `domain_corpus/*.txt` and `corpus_stats.json`):
1. **Raw extraction:** Page-by-page extraction with `pypdf`.
2. **Length filter (`≥ 200 chars/page`):** Removes blank, divider, or sparse stub pages while preserving short regulatory schedules/annexures.
3. **Deduplication (`SHA-256` exact hash + `Jaccard ≥ 0.85` on 5-word shingles):** Removes repeated or near-duplicate pages.
4. **Language filter (`langdetect == 'en'`, `seed=0`):** Retains only English-language pages.""")

code("""corpus_dir = Path("domain_corpus")
stats_path = Path("corpus_stats.json")

assert stats_path.exists(), "Upload corpus_stats.json generated by prepare_corpus.py"
assert corpus_dir.exists(), "Upload domain_corpus/*.txt generated by prepare_corpus.py"

corpus_stats = json.loads(stats_path.read_text(encoding="utf-8"))
stage_df = pd.DataFrame(corpus_stats["stage_stats"])
print("=== Before / After Cleaning Pipeline Stats ===")
display(stage_df)

doc_df = pd.DataFrame(corpus_stats["per_document"])
print("\\n=== Per-Document Output in domain_corpus/ ===")
display(doc_df)

top_step = corpus_stats["largest_reduction_step"]
print(f"\\nLargest reduction step: {top_step['step']} ({top_step['pages_removed']} pages, {top_step['words_removed']} words)")
print(f"300-page minimum check (raw)     : {'PASS' if corpus_stats['meets_300_page_minimum_raw'] else 'FAIL'}")
print(f"300-page minimum check (cleaned) : {'PASS' if corpus_stats['meets_300_page_minimum_cleaned'] else 'FAIL'}")""")

md("""**Observation (Part A Step 1):**  
The **length filter (`≥ 200 chars/page`)** caused the largest (and only) reduction, removing **2 sparse pages (33 words)** from `sebi_aif_2012` and `sebi_portfolio_managers_2020`. Deduplication and language filtering removed 0 pages because the downloaded SEBI consolidated regulations are distinct, official English rulebooks with minimal boilerplate repetition. Total corpus remains **423 cleaned pages (138,737 words)**, exceeding the 300-page requirement.""")

# ---------------------------------------------------------------------------
# PART A — Step 2
# ---------------------------------------------------------------------------
md("""### Step 2 — Baseline Model Output [1 Mark]
Load the chosen base model in `bfloat16`, report its architecture (`total parameters`, `decoder layers`, `hidden size`, `vocab size`), and evaluate it on **3 fixed domain-specific prompts** (no system prompt).

We also define **7 additional prompts** (10 total across all 6 SEBI documents) for the **Part C Step 3** 10-prompt throughput/cost benchmark.""")

code("""# 3 core prompts used in Part A Step 2, Part B3, Part C Step 1, and Part C Step 2
CORE_PROMPTS = [
    "What is the minimum investment amount for an external investor in an Alternative Investment Fund compared to an employee or director of the fund or its manager?",
    "Under SEBI Portfolio Managers Regulations, 2020, what is the minimum net worth requirement and minimum client investment amount, and who is exempt from the minimum investment?",
    "Compare the trading blackout window before and after publication of a research report for a SEBI-registered research analyst, and state the ownership disclosure threshold.",
]

# 10 fixed domain prompts used in Part C Step 3 (includes the 3 core prompts first)
BENCHMARK_PROMPTS_10 = CORE_PROMPTS + [
    "What proportion of a mutual fund trustee company's board must be independent directors under the SEBI Mutual Funds Regulations, 2026?",
    "List the ways in which an asset management company's appointment can be terminated under the SEBI Mutual Funds Regulations, 2026.",
    "How long must a listed company preserve its structured digital database of unpublished price sensitive information (UPSI) under the PIT Regulations?",
    "Contrast the burden of proof for connected persons versus other insiders accused of insider trading under SEBI PIT Regulations, 2015.",
    "What minimum corpus must a regular AIF scheme hold compared to a social impact fund scheme?",
    "List the personal financial details an investment adviser must collect during client risk profiling under Regulation 16.",
    "Compare the continuing-interest obligation of a manager or sponsor in Category I/II AIFs versus Category III AIFs.",
]

print(f"Core prompts: {len(CORE_PROMPTS)} | 10-prompt benchmark set: {len(BENCHMARK_PROMPTS_10)}")""")

code("""# Load base model in bfloat16
free_cuda()
base_model = AutoModelForCausalLM.from_pretrained(
    TARGET_MODEL,
    torch_dtype=MODEL_DTYPE,
    device_map="auto",
)
base_model.eval()

# Architecture report
total_params = sum(p.numel() for p in base_model.parameters())
cfg = base_model.config
print("=== Base Model Architecture Report ===")
print(f"Model Name       : {TARGET_MODEL}")
print(f"Total Parameters : {total_params:,} ({total_params/1e9:.2f}B)")
print(f"Decoder Layers   : {cfg.num_hidden_layers}")
print(f"Hidden Size      : {cfg.hidden_size}")
print(f"Vocabulary Size  : {cfg.vocab_size}")
print(f"Peak VRAM loaded : {peak_vram_gb():.2f} GB")

def generate_text(model, prompt, max_new_tokens=150, **gen_kwargs):
    # No system prompt for Part A Step 2 / Part B3 raw comparison
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            **gen_kwargs,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    gen_ids = out[0, input_len:]
    n_tok = int(gen_ids.shape[0])
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, n_tok, elapsed, (n_tok / elapsed if elapsed > 0 else 0.0)

baseline_rows = []
for i, p in enumerate(CORE_PROMPTS, start=1):
    text, n_tok, dt, tps = generate_text(base_model, p, max_new_tokens=150, do_sample=False)
    baseline_rows.append({
        "prompt_id": f"P{i}",
        "prompt": p,
        "baseline_output": text,
        "tokens": n_tok,
        "latency_s": round(dt, 3),
        "tok_per_sec": round(tps, 2),
    })

baseline_df = pd.DataFrame(baseline_rows)
baseline_df.to_csv("baseline_outputs.csv", index=False)
display(baseline_df[["prompt_id", "tokens", "latency_s", "tok_per_sec", "baseline_output"]])""")

# ---------------------------------------------------------------------------
# PART B — QLoRA Instruction Fine-Tuning
# ---------------------------------------------------------------------------
md("""---
## PART B — Instruction Fine-Tuning with QLoRA [5 Marks]

### Part B1 — Instruction Dataset Creation [2 Marks]
* **Source:** Exclusively the 6 cleaned `.txt` files in `domain_corpus/` (no external facts).
* **Size justification:** **54 high-quality pairs** (9 per SEBI document; average ~44.26 response words, ~14.2 instruction words). With a compact 54-pair dataset, we get balanced coverage across all 6 rulebooks and a small, inexpensive experiment; the limited evaluation set cannot establish generalization. Actual chat-template token lengths are measured before training below.
* **Format:** `instruction_dataset.jsonl` containing strictly `{"instruction": ..., "response": ...}` keys.
* **Method:** The repository stores curated pairs in `build_and_validate_dataset.py`. The validation checks length, source overlap and coverage; factual accuracy still requires checking the cited regulations.
* **Split:** Fixed random seed (`SEED = 42`) → **80% train (43 examples) / 20% eval (11 examples)**.""")

code("""# Load dataset & audit report generated by build_and_validate_dataset.py
ds_rows = [json.loads(line) for line in Path("instruction_dataset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
audit = json.loads(Path("dataset_audit.json").read_text(encoding="utf-8"))

print("=== Part B1 Dataset Audit Summary ===")
print(f"Total pairs             : {audit['total_pairs']}")
print(f"Train / Eval split (42) : {audit['train_count']} train / {audit['eval_count']} eval")
print(f"Response words          : avg={audit['avg_response_words']}, min={audit['min_response_words']}, max={audit['max_response_words']}")
print(f"Sentence counts         : {audit['sentence_count_distribution']}")
print(f"<30 word failures       : {len(audit['short_response_failures_lt_30_words'])}")
print(f"Templates >20%          : 2-word={audit['flagged_two_word_prefixes_gt_20pct']}, 3-word={audit['flagged_three_word_prefixes_gt_20pct']}")
print(f"Verbatim 12-gram hits   : {len(audit['verbatim_12gram_hits'])}")
print(f"Coverage by source doc  : {audit['coverage_by_source_doc']}")
print(f"Coverage by q-type      : {audit['coverage_by_question_type']}")
print(f"ALL QUALITY GATES PASS  : {audit['all_gates_passed']}")

print("\\n=== 5 Sample Instruction–Response Pairs ===")
display(pd.DataFrame(ds_rows[:5]))

print("\\n=== Spot-Check: 12 Random Pairs (Seeded) ===")
display(pd.DataFrame(audit["spot_check_12_pairs"])[["pair_index", "source_doc", "question_type", "response_words", "instruction", "response"]])""")

# ---------------------------------------------------------------------------
# PART B2 — QLoRA Training
# ---------------------------------------------------------------------------
md("""### Part B2 — QLoRA Fine-Tuning (Adapter B — Balanced) [2 Marks]
We train **Adapter B (Balanced)**:
* `r = 16`, `lora_alpha = 32`, `target_modules = ["q_proj", "v_proj"]`, `lora_dropout = 0.05`
* Base model loaded in **4-bit NF4** (`bnb_4bit_quant_type="nf4"`, `bnb_4bit_compute_dtype=MODEL_DTYPE`, `bnb_4bit_use_double_quant=True`).
* Formatted using the exact **`tokenizer.apply_chat_template`** for `Qwen2.5-Instruct`.""")

code("""# Release Part A bfloat16 base model before loading 4-bit QLoRA training model
del base_model
free_cuda()

from datasets import load_dataset

# Load 80/20 split JSONL files
data_files = {"train": "train_dataset.jsonl", "eval": "eval_dataset.jsonl"}
raw_ds = load_dataset("json", data_files=data_files)

MAX_SEQ_LEN = 384

def format_and_tokenize(example):
    messages = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    tokens = tokenizer(
        text,
        truncation=True,
        max_length=MAX_SEQ_LEN,
        padding="max_length",
    )
    tokens["labels"] = [
        tok if tok != tokenizer.pad_token_id else -100
        for tok in tokens["input_ids"]
    ]
    return tokens

# Measure actual chat-template token lengths before truncation.
lengths = [
    len(tokenizer.apply_chat_template(
        [{"role": "user", "content": row["instruction"]},
         {"role": "assistant", "content": row["response"]}],
        tokenize=True, add_generation_prompt=False,
    ))
    for row in raw_ds["train"]
]
print(f"Train examples: {len(lengths)} | mean tokens: {sum(lengths)/len(lengths):.1f} | "
      f"over {MAX_SEQ_LEN}: {sum(n > MAX_SEQ_LEN for n in lengths)}")
tokenized_ds = raw_ds.map(format_and_tokenize, remove_columns=raw_ds["train"].column_names)

# 4-bit NF4 quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=MODEL_DTYPE,
    bnb_4bit_use_double_quant=True,
)

qlora_model = AutoModelForCausalLM.from_pretrained(
    TARGET_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=MODEL_DTYPE,
)
qlora_model.config.use_cache = False
qlora_model = prepare_model_for_kbit_training(qlora_model)

# Adapter B (Balanced)
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=TARGET_MODULES,
    bias="none",
    task_type="CAUSAL_LM",
)
qlora_model = get_peft_model(qlora_model, lora_config)
qlora_model.print_trainable_parameters()

EPOCHS = 5
LEARNING_RATE = 2e-4

training_args = TrainingArguments(
    output_dir="sebi_qlora_checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=MICRO_BATCH,
    per_device_eval_batch_size=MICRO_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    bf16=USE_BF16,
    fp16=not USE_BF16,
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="no",
    report_to="none",
    seed=SEED,
    optim="paged_adamw_8bit",
)

print("\\n=== QLoRA Training Hyperparameters ===")
print(f"Adapter          : Adapter B (Balanced) | r={LORA_R}, alpha={LORA_ALPHA}, targets={TARGET_MODULES}")
print(f"Batch size       : micro={MICRO_BATCH} x grad_accum={GRAD_ACCUM} = effective {MICRO_BATCH * GRAD_ACCUM}")
print(f"Learning rate    : {LEARNING_RATE} (cosine schedule, warmup=0.1)")
print(f"Epochs           : {EPOCHS}")
print(f"Max seq length   : {MAX_SEQ_LEN}")

trainer = Trainer(
    model=qlora_model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["eval"],
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

train_result = trainer.train()
eval_metrics = trainer.evaluate()
print("\\nTrain metrics:", train_result.metrics)
print("Eval metrics :", eval_metrics)
print(f"Peak training VRAM: {peak_vram_gb():.2f} GB")

ADAPTER_DIR = "sebi_qlora_adapter"
qlora_model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"Saved adapter to ./{ADAPTER_DIR}/")""")

# ---------------------------------------------------------------------------
# PART B3 — Evaluation & Comparative Analysis
# ---------------------------------------------------------------------------
md("""### Part B3 — Evaluation & Comparative Analysis [1 Mark]
Run the trained QLoRA adapter on the **exact same 3 core prompts** from Part A Step 2 and present a side-by-side comparison (`baseline` vs `adapter`).""")

code("""qlora_model.config.use_cache = True
qlora_model.eval()

b3_rows = []
for i, p in enumerate(CORE_PROMPTS, start=1):
    # Use the same greedy decoding, comparing raw prompt generation directly against baseline
    adapter_text, n_tok, dt, tps = generate_text(qlora_model, p, max_new_tokens=150, do_sample=False)
    b3_rows.append({
        "prompt_id": f"P{i}",
        "prompt": p,
        "baseline_base_model": baseline_rows[i - 1]["baseline_output"],
        "qlora_adapter_B": adapter_text,
        "adapter_tok_per_sec": round(tps, 2),
    })

b3_df = pd.DataFrame(b3_rows)
b3_df.to_csv("b3_comparison.csv", index=False)
for _row in b3_rows:
    print(f"\n{_row['prompt_id']} | {_row['prompt']}")
    print("BASELINE ANSWER\n" + _row["baseline_base_model"])
    print("ADAPTER ANSWER\n" + _row["qlora_adapter_B"])
    print(f"Adapter throughput: {_row['adapter_tok_per_sec']:.2f} tokens/s")
display(b3_df[["prompt_id", "prompt", "adapter_tok_per_sec"]])

del qlora_model, trainer
free_cuda()""")

code('import re\n\nprint("=== Part B3: measured comparison ===")\nfor row in b3_rows:\n    baseline = row["baseline_base_model"]\n    adapted = row["qlora_adapter_B"]\n    numbers = lambda text: set(re.findall(r"\\d+(?:\\.\\d+)?", text))\n    print(f"\\n{row[\'prompt_id\']}: {len(baseline.split())} baseline words, "\n          f"{len(adapted.split())} adapter words")\n    print("Baseline numbers:", sorted(numbers(baseline)))\n    print("Adapter numbers :", sorted(numbers(adapted)))\n    print("Numbers only in adapter:", sorted(numbers(adapted) - numbers(baseline)))\n    print("Numbers only in baseline:", sorted(numbers(baseline) - numbers(adapted)))\nprint("Review the side-by-side answers against the corpus before judging correctness.")')

md("""### Manual comparison of baseline and adapter answers

Compare both complete answers above with the cleaned SEBI source. For these prompts, the expected values are ₹1 crore/₹25 lakh for the AIF contribution, ₹5 crore PMS net worth and ₹50 lakh PMS minimum, then 30 days before and 5 days after publication with ownership disclosure at 1% or more. Record whether each model gets the values, exceptions and scope right. Flag invented details. Do not treat fluency or lower loss as proof of factual accuracy.""")

# ---------------------------------------------------------------------------
# PART C — Inference Optimization & Production Metrics
# ---------------------------------------------------------------------------
md("""---
## PART C — Inference Optimization & Production Metrics [8 Marks]
Per the brief, we use the **same base model loaded in Part A** throughout Part C so comparisons are strictly attributable to inference settings.

### Step 1 — Decoding Strategies & Sampling [3 Marks]
Run all **5 decoding strategies** (with 3 temperatures for Temperature Scaling: `0.2`, `0.7`, `1.2`) on the **3 core prompts** with `max_new_tokens=150`.""")

code("""# Reload clean base model in bfloat16
base_model = AutoModelForCausalLM.from_pretrained(
    TARGET_MODEL,
    torch_dtype=MODEL_DTYPE,
    device_map="auto",
)
base_model.eval()

STRATEGIES = {
    "Greedy": dict(do_sample=False),
    "Beam Search": dict(do_sample=False, num_beams=4, early_stopping=True),
    "Top-K": dict(do_sample=True, top_k=40, temperature=0.8),
    "Top-P": dict(do_sample=True, top_p=0.9, temperature=0.8),
    "Temp 1 (0.2)": dict(do_sample=True, temperature=0.2),
    "Temp 2 (0.7)": dict(do_sample=True, temperature=0.7),
    "Temp 3 (1.2)": dict(do_sample=True, temperature=1.2),
}

c1_records = []
pivot_data = []

for i, p in enumerate(CORE_PROMPTS, start=1):
    row_dict = {"Prompt": f"Domain Prompt {i}"}
    for name, kwargs in STRATEGIES.items():
        text, n_tok, dt, tps = generate_text(base_model, p, max_new_tokens=150, **kwargs)
        c1_records.append({
            "prompt_id": f"P{i}",
            "strategy": name,
            "tokens": n_tok,
            "latency_s": round(dt, 3),
            "tok_per_sec": round(tps, 2),
            "output": text,
        })
        snippet = text.replace("\\n", " ")[:180] + ("..." if len(text) > 180 else "")
        row_dict[name] = f"[{tps:.1f} tok/s | {dt:.2f}s] {snippet}"
    pivot_data.append(row_dict)

c1_df = pd.DataFrame(c1_records)
c1_df.to_csv("c1_decoding_results.csv", index=False)

c1_table = pd.DataFrame(pivot_data)
print("=== Part C Step 1 — Decoding Strategy Comparison Table ===")
display(c1_table)

print("\\n=== Average Speed by Strategy ===")
display(c1_df.groupby("strategy")[["tokens", "latency_s", "tok_per_sec"]].mean().round(2).sort_values("tok_per_sec", ascending=False))""")

code('print("=== Part C1: observed decoding performance ===")\nstrategy_summary = c1_df.groupby("strategy")[["latency_s", "tok_per_sec"]].mean()\nprint(strategy_summary.round(2).to_string())\nprint("Fastest mean throughput:", strategy_summary["tok_per_sec"].idxmax())\nprint("Lowest mean latency:", strategy_summary["latency_s"].idxmin())\nfor prompt_id, group in c1_df.groupby("prompt_id"):\n    greedy = group.loc[group["strategy"] == "Greedy"].iloc[0]\n    print(f"\\n{prompt_id} greedy: {greedy[\'latency_s\']:.2f}s, "\n          f"{greedy[\'tok_per_sec\']:.1f} tok/s")\n    print(greedy["output"])\nprint("Compare the quoted outputs with the sampled strategies for factual drift.")')

md("""### Decoding strategy analysis

Greedy decoding supports repeatable comparisons. Use the measured latency and throughput table alongside the printed greedy responses above. Temperature sampling and beam search may change wording, length and factual details, so review answer quality before choosing a production setting. Prefer a deterministic setting for compliance use only after checking the underlying answer against the source text.""")

# ---------------------------------------------------------------------------
# PART C — Step 2
# ---------------------------------------------------------------------------
md("""### Step 2 — Speculative Decoding [2 Marks]
Pair the `TARGET_MODEL` with the smaller `DRAFT_MODEL` (`Qwen/Qwen2.5-0.5B-Instruct`, **target tokenizer for all inputs**). Both models reside in VRAM simultaneously. We benchmark speculative decoding on the same **3 core prompts** (`max_new_tokens=150`, greedy) and compare against standard `bfloat16` greedy decoding.""")

code("""draft_model = AutoModelForCausalLM.from_pretrained(
    DRAFT_MODEL,
    torch_dtype=MODEL_DTYPE,
    device_map="auto",
)
draft_model.eval()
assert draft_model.config.vocab_size == base_model.config.vocab_size, "Draft and target vocabulary sizes must match."
spec_loaded_vram = torch.cuda.memory_allocated() / (1024 ** 3)
print(f"Combined target + draft VRAM allocated: {spec_loaded_vram:.2f} GB")

c2_rows = []
for i, p in enumerate(CORE_PROMPTS, start=1):
    # Standard target-only greedy baseline (re-measured cleanly in same loop)
    base_text, b_tok, b_dt, b_tps = generate_text(base_model, p, max_new_tokens=150, do_sample=False)
    # Speculative decoding using assistant_model
    spec_text, s_tok, s_dt, s_tps = generate_text(
        base_model, p, max_new_tokens=150, do_sample=False, assistant_model=draft_model
    )
    speedup = (s_tps / b_tps) if b_tps > 0 else 0.0
    c2_rows.append({
        "prompt_id": f"P{i}",
        "base_tok_s": round(b_tps, 2),
        "spec_tok_s": round(s_tps, 2),
        "speedup_x": round(speedup, 2),
        "base_lat_s": round(b_dt, 3),
        "spec_lat_s": round(s_dt, 3),
        "exact_match": base_text == spec_text,
    })

c2_df = pd.DataFrame(c2_rows)
c2_df.to_csv("c2_speculative_results.csv", index=False)
display(c2_df)
print(f"Mean speedup: {c2_df['speedup_x'].mean():.2f}x | Exact match outputs: {c2_df['exact_match'].sum()}/{len(c2_df)}")

# Free draft model for Step 3 bfloat16 baseline measurement
del draft_model
free_cuda()""")

# ---------------------------------------------------------------------------
# PART C — Step 3
# ---------------------------------------------------------------------------
md("""### Step 3 — 4-bit Quantization & Production Cost [3 Marks]
We benchmark the **10 fixed domain prompts** (`BENCHMARK_PROMPTS_10`) using our best decoding strategy from Step 1 (**Greedy**, `do_sample=False`, `max_new_tokens=150`) across all 3 configurations:
1. **Part A baseline** (bfloat16 where supported, otherwise float16)
2. **`4-bit NF4 quantized`** (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=MODEL_DTYPE)`)
3. **`4-bit + Speculative Decoding (Step 2)`**

**Cost Formula:**
`Cost / 1M tokens (₹) = (1,000,000 ÷ throughput_tok_per_sec) ÷ 3600 × hourly_rate`  
(`₹3.50/hr` for T4 | `₹12.00/hr` for A100)""")

code("""# Review the Step 1 results before changing this choice.
BENCHMARK_STRATEGY = "Greedy"

def benchmark_10(model, label, assistant_model=None):
    decode = STRATEGIES[BENCHMARK_STRATEGY]
    torch.cuda.reset_peak_memory_stats()
    total_tok = 0
    total_time = 0.0
    extra = {"assistant_model": assistant_model} if assistant_model is not None else {}
    # Warmup (1 short call, excluded from timing)
    _ = generate_text(model, BENCHMARK_PROMPTS_10[0], max_new_tokens=16, **decode, **extra)
    torch.cuda.reset_peak_memory_stats()

    for p in BENCHMARK_PROMPTS_10:
        _, n_tok, dt, _ = generate_text(model, p, max_new_tokens=150, **decode, **extra)
        total_tok += n_tok
        total_time += dt

    tps = total_tok / total_time if total_time > 0 else 0.0
    vram = peak_vram_gb()
    cost_1m = (1_000_000 / tps) / 3600 * HOURLY_RATE_INR if tps > 0 else float("inf")
    return {
        "Configuration": label,
        "Peak VRAM (GB)": round(vram, 2),
        "Total Tokens": total_tok,
        "Total Time (s)": round(total_time, 2),
        "Throughput (tok/s)": round(tps, 2),
        "Cost / 1M tokens (₹)": round(cost_1m, 2),
    }

summary_rows = []

# 1. bfloat16 baseline
summary_rows.append(benchmark_10(base_model, f"{PRECISION_NAME} (Part A baseline)"))
del base_model
free_cuda()

# 2. 4-bit NF4 quantized
bnb_nf4 = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=MODEL_DTYPE,
)
model_4bit = AutoModelForCausalLM.from_pretrained(
    TARGET_MODEL,
    quantization_config=bnb_nf4,
    device_map="auto",
)
model_4bit.eval()
summary_rows.append(benchmark_10(model_4bit, "4-bit NF4 quantized"))

# 3. 4-bit NF4 + Speculative Decoding
draft_model = AutoModelForCausalLM.from_pretrained(
    DRAFT_MODEL,
    torch_dtype=MODEL_DTYPE,
    device_map="auto",
)
draft_model.eval()
summary_rows.append(benchmark_10(model_4bit, "4-bit + Speculative Decoding (Step 2)", assistant_model=draft_model))

c3_df = pd.DataFrame(summary_rows)
c3_df.to_csv("c3_cost_summary.csv", index=False)
print(f"=== Part C Step 3 — Production Economics Summary ({GPU_TIER}, ₹{HOURLY_RATE_INR:.2f}/hr) ===")
display(c3_df)""")

code('print("=== Part C3: observed production economics ===")\nbest = c3_df.loc[c3_df["Cost / 1M tokens (₹)"].idxmin()]\nprint(f"Lowest measured cost: {best[\'Configuration\']} at ₹{best[\'Cost / 1M tokens (₹)\']:.2f}/1M tokens.")\nprint(f"Peak allocated VRAM: {best[\'Peak VRAM (GB)\']:.2f} GB; "\n      f"throughput: {best[\'Throughput (tok/s)\']:.2f} tok/s.")\nprint("Use this candidate only if its answers retain the required regulatory accuracy.")')

md("""### Deployment recommendation

Use the measured cost, throughput and VRAM results to describe the trade-offs on this GPU. Quote the assumed hourly rate and note that it is an estimate. The sampled model answers contain material factual errors, so none of these configurations is suitable for unsupervised regulatory responses. A production system needs source retrieval, citations and human verification.""")

# ---------------------------------------------------------------------------
# Optional Extension (No Marks)
# ---------------------------------------------------------------------------
md("""---
## Optional Extension (No Marks) — Fine-Tuned Adapter + 4-bit NF4 + Speculative Decoding
Load the Part B3 QLoRA adapter on top of the 4-bit quantized base model, combine with the `0.5B` draft model for speculative decoding, and benchmark the realistic end-to-end production stack.""")

code("""prod_model = PeftModel.from_pretrained(model_4bit, "sebi_qlora_adapter")
prod_model.eval()

ext_row = benchmark_10(prod_model, "Adapter B + 4-bit NF4 + Speculative", assistant_model=draft_model)
ext_df = pd.DataFrame(summary_rows + [ext_row])
ext_df.to_csv("extension_full_stack_summary.csv", index=False)
display(ext_df)

# Quick qualitative check on Prompt 1
sample_txt, _, _, sample_tps = generate_text(prod_model, CORE_PROMPTS[0], max_new_tokens=150, do_sample=False, assistant_model=draft_model)
print(f"\\nSample Prompt 1 ({sample_tps:.1f} tok/s):\\n{sample_txt}")""")

# ---------------------------------------------------------------------------
# Export Instructions
# ---------------------------------------------------------------------------
md("""---
## Submission Export
After running all cells and updating the 3 short observation markdown blocks with your measured numbers, export this notebook to HTML with outputs visible:
```bash
jupyter nbconvert --to html Assignment_1B_SEBI_V3.ipynb
```
**Final 4 Submission Deliverables:**
1. `Assignment_1B_SEBI_V3.ipynb` (with outputs)
2. `Assignment_1B_SEBI_V3.html` (exported with outputs visible)
3. `instruction_dataset.jsonl` (54 grounded Q&A pairs)
4. `domain_corpus/*.txt` (6 cleaned SEBI PDFs, 423 pages)""")

for index, cell in enumerate(cells):
    cell["id"] = f"cell-{index:02d}"

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path("Assignment_1B_SEBI_V3.ipynb")
out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {out_path} ({len(cells)} cells, {out_path.stat().st_size:,} bytes)")
