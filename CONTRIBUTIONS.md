# Contribution notes

The following project contributions are included for review and explanation:

- Built an offline dataset explorer with source and question-type filters, search, and live quality checks.
- Added independent checks for the train/evaluation split, duplicate instructions, answer lengths, repeated prefixes, source overlap, question-type coverage, and corpus page markers.
- Added unit tests for the audit and a deliberately damaged answer.
- Updated the notebook generator to select native bfloat16 when available or float16 otherwise, and to report measured training token lengths.
- Added GPU benchmarking for baseline/adapter inference, decoding strategies, speculative decoding, NF4 quantization, and production cost estimates.
- Added manual source review notes and a generated-answer factual review.
- Exported the executed notebook to HTML.

## Verification scope

The executed notebook was run on a free Colab Tesla T4. It records QLoRA training, baseline-versus-adapter output, decoding timing, speculative decoding, NF4, and ten-prompt cost estimates. The T4 run used float16 because native bfloat16 is unsupported. Twelve seeded dataset pairs were checked against the supplied corpus and six were revised; see [SAMPLE_REVIEW.md](SAMPLE_REVIEW.md). A separate manual review of three generated baseline/adapter prompt pairs found factual errors and an unresolved sample; see [MODEL_OUTPUT_REVIEW.md](MODEL_OUTPUT_REVIEW.md).

The dataset audit reports zero verbatim 12-gram matches, no answer shorter than 30 words, and no instruction prefix over the 20% repetition threshold. These dataset checks do not establish that model answers are legally accurate. Cost figures use an assumed ₹3.50/hour GPU rate and are estimates rather than billed costs.

The graphify report in `graphify-out/` captures structural relationships and a limited set of manually identified semantic links; it does not fully represent notebook cells or PDF contents.
