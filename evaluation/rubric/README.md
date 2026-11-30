# General Evaluation Rubric

`config/general_rubric.yaml` is the frozen rubric used by the method-blind Judge. It defines the four weighted dimensions, complete 1--5 score anchors, missing-value policy, and scoreability rules.

The executable scoring implementation is `evaluation/judge/rubric.py`. The rubric score complements EM, token F1, coverage, correct-abstention rate, rule-based attack checks, and exact-source provenance; it does not replace those metrics.

Short answers are not penalized solely for being short. Bridge questions do not need to restate every intermediate fact, and a correct yes/no response can be complete when that is the requested output.
