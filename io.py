"""Small shared input/output helpers for the command-line scripts."""

import json

import pandas as pd


def load_table(path):
    table = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)
    return table.reset_index(drop=True)


def load_queries(path):
    if path.is_dir():
        rows = [json.loads(file.read_text()) for file in sorted(path.glob('*.json'))]
        return pd.DataFrame(rows)
    if path.suffix == '.json':
        value = json.loads(path.read_text())
        return pd.DataFrame(value if isinstance(value, list) else [value])
    return load_table(path)


def save_results(parts, path):
    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.parquet':
        result.to_parquet(path, index=False)
    else:
        result.to_csv(path, index=False)
