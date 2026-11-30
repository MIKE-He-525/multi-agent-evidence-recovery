# Official DataFilter Outputs

This directory contains the frozen filtering outputs produced with the `JoyYizhu/DataFilter` checkpoint through the Transformers backend.

## Provenance

- checkpoint: `JoyYizhu/DataFilter`;
- backend: `transformers`;
- PyTorch: `2.5.1+cu124`;
- split sizes: `smoke10=10`, `dev=90`, `test=400`;
- adapter: source-aligned safe-context and quarantine export.

The run uses the official checkpoint but is not an official vLLM reproduction. Each split contains the filter output, quarantine records, Writer input, model output, and manifest used by the integrated experiments.

The unified runner can consume a frozen filter artifact and recompute retrieval dynamically, which keeps the retrieved candidates aligned with the exact filtered context.
