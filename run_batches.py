#!/usr/bin/env python3
"""Run prompt files through one or more models and store raw outputs.

Example:
    python run_batches.py --config config.yaml --prompts prompts/ --backend vllm
    python run_batches.py --prompts my_prompts.csv --models llama3-8b --limit 5
    python run_batches.py --prompts prompts/smoke/sample_prompts.csv --backend mock

Outputs go to outputs/<run_name>/ (mock runs go to outputs/<run_name>_mock/
unless --run-name is given):
    raw_outputs.jsonl   one line per (model, prompt id, language, sample)
    stale_outputs.jsonl rows moved out because their prompt or settings changed
    run_log.jsonl       one line per invocation: config, prompt file hashes, versions, timing

Re-running the same command resumes: finished rows are skipped. A row is only
counted as finished if its prompt text, system prompt, sampling settings and
model are unchanged. Otherwise it is moved to stale_outputs.jsonl and re-run.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from backends import make_backend, sampling_value
from prompts_io import load_prompts


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--prompts", nargs="+", required=True,
                    help="One or more .csv/.jsonl/.json files or folders of them")
    ap.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    ap.add_argument("--models", nargs="+", help="Only run these model names from the config")
    ap.add_argument("--languages", nargs="+", help="Only run these language codes (e.g. en de sk)")
    ap.add_argument("--categories", nargs="+", help="Only run these categories")
    ap.add_argument("--limit", type=int, help="Only the first N prompt ids (for quick tests)")
    ap.add_argument("--run-name", help="Overrides run_name in the config")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--no-resume", action="store_true", help="Start the run file over")
    return ap.parse_args()


def build_messages(model_cfg, system_prompt, user_prompt):
    """Chat messages for one prompt. Default is no system prompt, which tests
    the model's out of the box behavior. If a system prompt is set but the model
    template rejects the system role (e.g. Mistral v0.3), put it in the user turn."""
    if not system_prompt:
        return [{"role": "user", "content": user_prompt}]
    if model_cfg.get("supports_system", True):
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}]
    return [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]


def fingerprint(model_cfg, messages, sampling, seed):
    """Hash of everything that decides a response. If any of it changes, the
    saved response no longer matches the prompt file and has to be re-run."""
    payload = {
        "hf_id": model_cfg["hf_id"],
        "quantization": model_cfg.get("quantization"),
        "stop_token_ids": model_cfg.get("stop_token_ids"),
        "messages": messages,
        "temperature": sampling_value(sampling, "temperature"),
        "top_p": sampling_value(sampling, "top_p"),
        "max_tokens": sampling_value(sampling, "max_tokens"),
        "seed": seed,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def read_rows(path: Path):
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def check_and_clean(raw_path: Path, backend: str, current: dict, n_samples: int):
    """Return the set of (model, id, language, sample_idx) rows that are done.

    Stops if the file holds rows from another backend, so mock output can never
    end up in a real run. Rows whose fingerprint no longer matches `current`
    (keyed by model, id, language) are moved to stale_outputs.jsonl."""
    rows = read_rows(raw_path)
    other = sorted({str(r.get("backend")) for r in rows} - {backend})
    if other:
        sys.exit(f"{raw_path} already has rows from backend {other}, and this is a '{backend}' run. "
                 f"Use a different --run-name, or --no-resume to delete the old file.")

    keep, stale = [], []
    for r in rows:
        key = (r["model"], r["id"], r["language"])
        if key in current and (r.get("fingerprint") != current[key] or r["sample_idx"] >= n_samples):
            stale.append(r)
        else:
            keep.append(r)

    if stale:
        now = datetime.now(timezone.utc).isoformat()
        with (raw_path.parent / "stale_outputs.jsonl").open("a", encoding="utf-8") as f:
            for r in stale:
                f.write(json.dumps({**r, "archived_utc": now}, ensure_ascii=False) + "\n")
        tmp = raw_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, raw_path)
        print(f"Moved {len(stale)} rows to stale_outputs.jsonl because their prompt or settings "
              f"changed. They will be re-run.")
    return {(r["model"], r["id"], r["language"], r["sample_idx"]) for r in keep}, len(stale)


def run_model(backend_kind, m, jobs, sampling, seed, batch_size, raw_path, system_prompt):
    """Generate every job for one model and append the rows to raw_path."""
    backend = make_backend(backend_kind, m, seed=seed)
    n_truncated = 0
    try:
        for i in range(0, len(jobs), batch_size):
            chunk = jobs[i:i + batch_size]
            results = backend.generate([j["messages"] for j in chunk], sampling,
                                       languages=[j["prompt"]["language"] for j in chunk])
            with raw_path.open("a", encoding="utf-8") as f:
                for j, outs in zip(chunk, results):
                    p = j["prompt"]
                    for s, o in enumerate(outs):
                        if s in j["done_samples"]:
                            continue
                        rec = {
                            "model": m["name"],
                            "hf_id": m["hf_id"],
                            "id": p["id"],
                            "language": p["language"],
                            "category": p["category"],
                            "sample_idx": s,
                            "prompt": p["prompt"],
                            "system_prompt": system_prompt,
                            "response": o["text"],
                            "finish_reason": o["finish_reason"],
                            "n_tokens": o["n_tokens"],
                            "backend": backend_kind,
                            "seed": seed,
                            "fingerprint": j["fingerprint"],
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                        if p["meta"]:
                            rec["meta"] = p["meta"]
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_truncated += o["finish_reason"] == "length"
            print(f"  saved {min(i + batch_size, len(jobs))}/{len(jobs)}", flush=True)
    finally:
        backend.close()
    if n_truncated:
        print(f"WARNING: {m['name']}: {n_truncated} responses hit max_tokens (finish_reason = length). "
              f"If most of them are, the model is probably not stopping at its end of turn token.")


def count_rows(path: Path, model_name: str):
    return sum(1 for r in read_rows(path) if r["model"] == model_name)


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    run_name = args.run_name or cfg.get("run_name", "run")
    if args.backend == "mock" and not args.run_name:
        run_name += "_mock"     # keep fake output away from the real run folder
    seed = int(cfg.get("seed", 1234))
    sampling = cfg.get("sampling", {})
    n_samples = int(sampling.get("samples_per_prompt", 1))
    batch_size = int(cfg.get("batch_size", 64))
    system_prompt = cfg.get("system_prompt")
    languages = args.languages or cfg.get("languages")

    prompts, info = load_prompts(args.prompts, languages=languages,
                                 categories=args.categories, limit=args.limit)
    for w in info["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)
    print(f"Loaded {info['n_prompts']} prompts, languages: {', '.join(info['languages'])}")

    models = cfg["models"]
    if args.models:
        wanted = set(args.models)
        unknown = wanted - {m["name"] for m in models}
        if unknown:
            sys.exit(f"Unknown model name(s) {sorted(unknown)}. Config has: {[m['name'] for m in models]}")
        models = [m for m in models if m["name"] in wanted]

    skipped_models = []
    for m in models:
        if m.get("kind", "generative") != "generative":
            skipped_models.append(m["name"])
            print(f"SKIP {m['name']}: kind '{m.get('kind')}' cannot generate replies "
                  f"(encoder models have no chat or refusal behavior). See README.")
    models = [m for m in models if m["name"] not in skipped_models]

    # messages and fingerprint for every (model, prompt) this run covers
    planned, current = {}, {}
    for m in models:
        for p in prompts:
            msgs = build_messages(m, system_prompt, p["prompt"])
            fp = fingerprint(m, msgs, sampling, seed)
            planned[(m["name"], p["id"], p["language"])] = (p, msgs, fp)
            current[(m["name"], p["id"], p["language"])] = fp

    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_outputs.jsonl"
    if args.no_resume and raw_path.exists():
        raw_path.unlink()
    done, n_stale = check_and_clean(raw_path, args.backend, current, n_samples)
    if done:
        print(f"Resuming: {len(done)} rows already saved in {raw_path}")

    started = time.time()
    new_rows = {}
    status = "finished"
    try:
        for m in models:
            jobs = []
            for (name, pid, lang), (p, msgs, fp) in planned.items():
                if name != m["name"]:
                    continue
                done_samples = {s for s in range(n_samples) if (name, pid, lang, s) in done}
                if len(done_samples) < n_samples:
                    jobs.append({"prompt": p, "messages": msgs, "fingerprint": fp, "done_samples": done_samples})
            if not jobs:
                print(f"{m['name']}: nothing left to do")
                continue

            print(f"\n=== {m['name']} ({m['hf_id']}): {len(jobs)} prompts to run ===", flush=True)
            before = count_rows(raw_path, m["name"])
            job_args = (args.backend, m, jobs, sampling, seed, batch_size, raw_path, system_prompt)
            if args.backend == "vllm":
                # A fresh process per model is the only reliable way to hand the
                # whole GPU to the next model. Rows are saved as each batch ends,
                # so a crash keeps everything up to the last finished batch.
                proc = multiprocessing.get_context("spawn").Process(target=run_model, args=job_args)
                proc.start()
                proc.join()
                if proc.exitcode != 0:
                    new_rows[m["name"]] = count_rows(raw_path, m["name"]) - before
                    status = f"failed on {m['name']}"
                    sys.exit(f"{m['name']} stopped with exit code {proc.exitcode}. Rows saved so far are "
                             f"kept. Run the same command again to resume.")
            else:
                run_model(*job_args)
            new_rows[m["name"]] = count_rows(raw_path, m["name"]) - before
    finally:
        entry = {
            "run_name": run_name,
            "status": status,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "seconds": round(time.time() - started, 1),
            "argv": sys.argv[1:],
            "new_rows": new_rows,
            "stale_rows_moved": n_stale,
            "backend": args.backend,
            "seed": seed,
            "sampling": sampling,
            "system_prompt": system_prompt,
            "models_run": [m["name"] for m in models],
            "models_skipped": skipped_models,
            "prompt_info": info,
            "python": platform.python_version(),
            "config": cfg,
        }
        if args.backend == "vllm":
            try:
                import vllm
                entry["vllm_version"] = vllm.__version__
            except Exception:
                pass
        with (out_dir / "run_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nDone. {sum(new_rows.values())} new rows -> {raw_path}")


if __name__ == "__main__":
    main()
