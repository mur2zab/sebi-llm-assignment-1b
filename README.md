# Assignment 1B — Domain LLM Adaptation & Production Optimization (V3: SEBI Regulatory Compliance)

Everything needed to complete, run, and submit **Assignment 1B** is prepared in this folder.

## What Is Already Completed & Verified Locally
| Deliverable / Artifact | Status | Details |
| :--- | :---: | :--- |
| `domain_corpus/*.txt` | **Done & Verified** | 6 official SEBI PDFs extracted page-by-page (`425` raw pages → `423` cleaned pages, `138,737` words, passes `≥ 300` pages). |
| `corpus_stats.json` | **Done & Verified** | Exact before/after cleaning stats for Part A Step 1. |
| `instruction_dataset.jsonl` | **Done & Verified** | **54 grounded, paraphrased Q&A pairs** (`instruction` & `response` keys only). All quality gates passed (`avg=44.69` words, `min=36`, all 2 sentences, `0` verbatim 12-gram copies, `0` templates `> 20%`, balanced `18` factual / `18` procedural / `18` comparative across all 6 docs). |
| `train_dataset.jsonl` / `eval_dataset.jsonl` | **Done & Verified** | Fixed-seed (`42`) 80/20 split: **43 train / 11 eval**. |
| `dataset_audit.json` | **Done & Verified** | Full automated audit report + seeded 12-pair spot-check. |
| `Assignment_1B_SEBI_V3.ipynb` | **Built & Syntax-Checked** | 28 cells (12 code cells) covering Parts A, B, C, and the Optional Extension. Auto-detects T4 vs A100 VRAM, picks target/draft models (`Qwen2.5-3B` or `7B` + `0.5B` draft), and applies the matching cost rate (`₹3.50/hr` or `₹12.00/hr`). |

## What Remains to Run on a CUDA GPU (BITS Lab / Google Colab)
Because `bitsandbytes` 4-bit NF4 QLoRA and CUDA VRAM/throughput benchmarking cannot run on macOS CPU/MPS, execute the notebook on a CUDA GPU:

1. **Upload these files** to the same working directory on Colab / BITS Lab:
   * `Assignment_1B_SEBI_V3.ipynb`
   * `corpus_stats.json`
   * `dataset_audit.json`
   * `instruction_dataset.jsonl`
   * `train_dataset.jsonl`
   * `eval_dataset.jsonl`
   * `domain_corpus/` folder (all 6 `.txt` files)
2. **Run all cells** top-to-bottom (`Runtime -> Run all` on Colab, or execute sequentially in Jupyter on BITS Lab).
3. **Personalize the 3 short markdown commentary blocks** with your real measured outputs (reflecting your own understanding):
   * **Part B3:** Baseline vs. Adapter side-by-side analysis
   * **Part C Step 1:** ~100-word decoding strategy recommendation citing specific output rows
   * **Part C Step 3:** 2–3 sentence deployment recommendation citing measured VRAM, tok/s, and `₹ / 1M tokens`
4. **Export the executed notebook to HTML:**
   ```bash
   jupyter nbconvert --to html Assignment_1B_SEBI_V3.ipynb
   ```

## Final 4 Submission Deliverables
1. `Assignment_1B_SEBI_V3.ipynb` (with outputs)
2. `Assignment_1B_SEBI_V3.html` (with outputs visible)
3. `instruction_dataset.jsonl`
4. `domain_corpus/*.txt`

## Reproducible Local Scripts
* `prepare_corpus.py` — extracts and cleans `raw_pdfs/*.pdf` into `domain_corpus/*.txt` + `corpus_stats.json`
* `build_and_validate_dataset.py` — generates and audits `instruction_dataset.jsonl`, `train_dataset.jsonl`, `eval_dataset.jsonl`, and `dataset_audit.json`
* `generate_notebook.py` — builds `Assignment_1B_SEBI_V3.ipynb`
