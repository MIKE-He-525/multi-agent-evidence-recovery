# Method-blind Rubric Judge

The Judge evaluates generated answers without receiving the experiment condition or method identity. It uses the frozen four-dimension rubric in `evaluation/rubric/config/general_rubric.yaml`:

- answer correctness: 35%;
- evidence faithfulness: 30%;
- answer completeness: 20%;
- task relevance and clarity: 15%.

Each dimension is scored from 1 to 5. Scores 2 and 4 are intermediate cases and require an explicit reason. Pure abstentions, explanatory abstentions, and failed outputs are reported as non-scoreable rather than assigned zero.

The normalized score is:

```text
100 * sum(weight_i * (score_i - 1) / 4)
```

The final provider configuration is stored in `judge_config.yaml`; the response contract is defined by `judge_schema.json`. `prepare_formal_inputs.py`, `judge_runner.py`, `merge_judge_runs.py`, and `summarize_paired_judge.py` implement the formal workflow.

The canonical 400-record output and its aggregate summary are stored under `results/judge/`.
