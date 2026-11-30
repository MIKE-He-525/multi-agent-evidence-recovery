"""Rubric-based LLM judge for Step 4C.

The package does not call any model at import time. Live API execution requires
an explicit command-line opt-in and a user-approved configuration.
"""

JUDGE_SCHEMA_VERSION = "judge-record-v1"
RUBRIC_VERSION = "v1.1"
PROMPT_VERSION = "judge-prompt-v1.0-rubric-v1.1"

