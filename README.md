# Assignment 1B · SEBI regulatory Q&A

This repository contains the source corpus, validated instruction data, an executed GPU notebook, an HTML export, and a local dataset audit page. The notebook was run on a free Colab Tesla T4 using float16 because that GPU does not provide native bfloat16 support.

## Submission files

- [Executed notebook](Assignment_1B_SEBI_V3.ipynb)
- [HTML export](Assignment_1B_SEBI_V3.html)
- [Instruction dataset](instruction_dataset.jsonl)
- [Corpus text files](domain_corpus/)
- [Twelve-pair manual source review](SAMPLE_REVIEW.md)
- [Generated-answer factual review](MODEL_OUTPUT_REVIEW.md)

## Assignment coverage

| Requirement | Evidence |
| --- | --- |
| At least five PDFs and 300 pages | Six official source PDFs; 425 extracted raw pages and 423 cleaned pages. |
| Dataset and quality checks | 54 instruction/answer pairs (43 train, 11 evaluation), six documents, and 18 each of factual, procedural, and comparative questions. All answers meet the 30-word minimum; no template prefix exceeds 20%; the current verbatim 12-gram audit reports zero hits. |
| Sampled answer verification | Twelve seeded dataset pairs were manually checked against their source text; six were revised. Details and limitations are in `SAMPLE_REVIEW.md`. |
| Baseline and adapter | Executed QLoRA run: train loss 3.424, evaluation loss 2.509, peak training VRAM 3.88 GB. Baseline/adapter outputs are compared in the notebook; three generated prompt pairs were manually reviewed and revealed factual errors. |
| Decoding and production economics | Includes decoding-strategy timings, speculative-decoding comparison, and ten-prompt VRAM, throughput and estimated cost measurements. Values and caveats are discussed in the notebook. |
| Final export | HTML was exported from the executed notebook with outputs. |

## Local audit explorer

The local audit and explorer use only the Python standard library. From the repository root:

```bash
python3 local_audit.py --check
python3 local_audit.py
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). The page is read-only and its dataset checks do not establish regulatory correctness.

## Rebuild and export

`generate_notebook.py` creates the unexecuted notebook. Regenerating it replaces saved outputs, so retain the executed notebook first. To export an executed notebook after making changes:

```bash
python3 export_executed_notebook.py Assignment_1B_SEBI_V3.ipynb
```

The run uses an assumed rate of ₹3.50/hour for estimates; those figures are not actual Colab charges. Although the data gates pass, manual model-output review found invented or omitted regulatory claims. The model is not suitable for unsupervised regulatory advice.

## Contributions and review scope

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md), [SAMPLE_REVIEW.md](SAMPLE_REVIEW.md), and [MODEL_OUTPUT_REVIEW.md](MODEL_OUTPUT_REVIEW.md). The assignment brief says submitted work must reflect the student's own understanding; personally review and rewrite the analysis before submission.
