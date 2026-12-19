# Manual review of generated model answers

Scope: three fixed Part B3 prompts comparing greedy base-model and QLoRA adapter outputs against the supplied source text. This is a small qualitative check, not a general accuracy evaluation. The notebook's rendered table truncates some answer bodies, so where the full claim cannot be verified, the result is marked unresolved.

| Prompt | Source check | Finding |
| --- | --- | --- |
| P1 AIF investor threshold | The supplied AIF text states a ₹1 crore minimum for a standard investor and ₹25 lakh for eligible employees/directors of the manager or sponsor. | The adapter invents a `$100,0ml` example and omits the rupee thresholds and exception. Fail. |
| P2 PMS minimums | The supplied Portfolio Managers Regulations text states ₹5 crore manager net worth and a ₹50 lakh client minimum, subject to specified exceptions. | The baseline asserts a ₹10 crore investment requirement. The adapter does not state the two thresholds clearly and adds unsupported numbered claims. Both fail. |
| P3 Research analyst restrictions | The supplied Research Analysts Regulations text states a 30-day pre-publication and 5-day post-publication restriction, and disclosure at 1% or more beneficial ownership. | The saved output table truncates the answer text; the full claims cannot be reliably certified. Unresolved; do not rely on either answer. |

The optional full-stack sample also repeated the invented dollar example. These checks show that lower latency, memory use, or estimated token cost do not establish answer quality. Do not use the tested model for unsupervised regulatory advice; retrieval, citations, and human review would be required. The assignment's separate 10–15 spot-check concerns sampled dataset pairs; [SAMPLE_REVIEW.md](SAMPLE_REVIEW.md) documents twelve such source checks.
