# What LLM Agreement Hides

Two language models can reach the same recommendation decision while giving different assessments of the options they considered. This project examines those differences using a synthetic product-recommendation benchmark.

I evaluated **GPT-OSS 20B** (`openai/gpt-oss-20b`) and **Qwen 3.8 27B** (`qwen/qwen3.8-27b`) through Groq's API, comparing their final decisions, product-level eligibility and fit labels, and correctness against predefined reference decisions.

## Benchmark

The benchmark uses six fictional lending products with requirements involving employment, income, account activity and customer needs.

- **Phase 1:** 54 scenarios per model, with one product to assess in each.
- **Phase 2:** 30 scenarios per model, with three products to assess in each.

Each model returned an eligibility label, product-fit label, final action and explanation. The dataset includes missing information, simulated eligibility-service results and scenarios that differ by a single customer attribute. There are **168 saved model responses** across both phases.

## Results

| Measure | Agreement |
| --- | ---: |
| Phase 1: final action | 49/54 (90.7%) |
| Phase 1: all eligibility, fit and action labels | 46/54 (85.2%) |
| Phase 2: final action | 28/30 (93.3%) |
| Phase 2: final action and selected product | 27/30 (90.0%) |
| Phase 2: individual eligibility labels | 88/90 (97.8%) |
| Phase 2: individual product-fit labels | 82/90 (91.1%) |
| Phase 2: all six product-level labels in a scenario | 23/30 (76.7%) |

![Phase 2 agreement across three measures](phase2/agreement_chart.png)

The last measure requires all six labels in a three-product scenario to match, so it is stricter than comparing a single final action. **Agreement between models is not the same as correctness.** Each model matched the expected Phase 2 final action in 29 of 30 scenarios.

In **P2-C011**, both models correctly declined to recommend a product, but GPT-OSS marked an ineligible, nonselected product as having insufficient information. The full case is discussed in the Medium article linked below.

## Verify the results

From the repository root, run:

```bash
python3 verify_results.py
```

This recalculates the reported agreement figures from the saved responses, without an API key or new model calls. The `phase1/` and `phase2/` folders contain the prompts, benchmark data, model configurations, scoring code and raw outputs.

## Limitations

The scenarios were designed for this study, not sampled from a deployed system. Each model produced one successful response per scenario; repeated-run consistency was not measured. The phases use different prompts, and some product-fit reference labels allow more than one reasonable interpretation. Results should not be treated as production performance estimates.

**Read the full write-up on Medium:** [What LLM Agreement Hides](https://fiiyinfoluwa.medium.com/what-llm-agreement-hides-07c8e1db06fc?sharedUserId=fiiyinfoluwa)
