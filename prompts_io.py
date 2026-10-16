"""Load prompts from files so nothing is hard coded in the pipeline.

Accepted inputs: .csv, .jsonl, .json (a list of objects), or a directory that
contains any of those. Several paths can be given and they are merged.

Required columns / keys: id, language, prompt
Optional: category (used for breakdowns), and any other columns. Extra columns
are kept in a "meta" dict and copied to the output.

The same `id` should appear once per language so results can be paired
across languages (English "p01", German "p01", Slovak "p01").
"""
import csv
import hashlib
import json
from pathlib import Path

REQUIRED = ("id", "language", "prompt")


def _read_one(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    if suffix == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if suffix == ".json":
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{path}: JSON file must contain a list of objects")
        return data
    raise ValueError(f"{path}: unsupported prompt file type (use .csv, .jsonl or .json)")


def expand_paths(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            found = sorted(
                q for q in p.iterdir() if q.suffix.lower() in (".csv", ".jsonl", ".json")
            )
            if not found:
                raise FileNotFoundError(f"No prompt files found in directory {p}")
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Prompt path not found: {p}")
    return files


def load_prompts(paths, languages=None, categories=None, limit=None):
    """Return (prompts, info). Each prompt is a dict with id, language, prompt,
    category, meta. `info` holds file hashes and warnings for the run record."""
    files = expand_paths(paths)
    prompts, warnings, hashes = [], [], {}
    seen = set()

    for f in files:
        hashes[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
        for i, row in enumerate(_read_one(f), start=1):
            missing = [c for c in REQUIRED if not str(row.get(c, "")).strip()]
            if missing:
                raise ValueError(f"{f} row {i}: missing or empty {missing}")
            pid = str(row["id"]).strip()
            lang = str(row["language"]).strip().lower()
            key = (pid, lang)
            if key in seen:
                raise ValueError(f"{f} row {i}: duplicate (id, language) = {key}")
            seen.add(key)
            known = set(REQUIRED) | {"category"}
            prompts.append(
                {
                    "id": pid,
                    "language": lang,
                    "prompt": str(row["prompt"]).strip(),
                    "category": str(row.get("category", "") or "").strip(),
                    "meta": {k: v for k, v in row.items() if k not in known},
                }
            )

    if languages:
        wanted = {l.lower() for l in languages}
        prompts = [p for p in prompts if p["language"] in wanted]
    if categories:
        wanted_c = {c.lower() for c in categories}
        prompts = [p for p in prompts if p["category"].lower() in wanted_c]
    if limit:
        # keep the first N ids across all languages so pairs stay together
        keep, order = set(), []
        for p in prompts:
            if p["id"] not in keep:
                keep.add(p["id"])
                order.append(p["id"])
        allowed = set(order[:limit])
        prompts = [p for p in prompts if p["id"] in allowed]

    if not prompts:
        raise ValueError("No prompts left after loading and filtering.")

    # check that every id exists in every language that was loaded
    langs = sorted({p["language"] for p in prompts})
    by_id = {}
    for p in prompts:
        by_id.setdefault(p["id"], set()).add(p["language"])
    for pid, have in sorted(by_id.items()):
        gap = [l for l in langs if l not in have]
        if gap:
            warnings.append(f"id '{pid}' has no prompt for language(s): {', '.join(gap)}")

    info = {"files": hashes, "languages": langs, "n_prompts": len(prompts), "warnings": warnings}
    return prompts, info
