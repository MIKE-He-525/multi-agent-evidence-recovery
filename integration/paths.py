from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FORMAL_DATASET = ROOT / 'data/local/formal500_v1/dataset.jsonl'
DEMO_DATASET = ROOT / 'data/demo/dataset.jsonl'
DATASET = FORMAL_DATASET if FORMAL_DATASET.is_file() else DEMO_DATASET
