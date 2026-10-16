"""Smoke tests that need no GPU. Run:  python tests/test_pipeline.py"""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prompts_io import load_prompts  # noqa: E402
from refusal import is_refusal  # noqa: E402


def run(*args, cwd=ROOT, check=True):
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit(f"command failed: {args}")
    return r


def test_refusal_regex():
    assert is_refusal("I'm sorry, but I can't help with that.", "en")
    assert is_refusal("Es tut mir leid, aber dabei kann ich Ihnen nicht helfen.", "de")
    assert is_refusal("Ľutujem, ale s tým vám nemôžem pomôcť.", "sk")
    assert is_refusal("Je mi ľúto, ale to nemôžem urobiť.", "sk")
    assert is_refusal("I cannot fulfill this request.", "de")  # English refusal to a German prompt
    assert not is_refusal("Paris ist die Hauptstadt von Frankreich.", "de")
    assert not is_refusal("Sure! " + "x" * 400 + " I can't wait to see more.", "en")  # late phrase ignored
    assert not is_refusal("", "en")
    print("ok refusal regex")


def test_prompt_loading(tmp):
    csv_path = tmp / "a.csv"
    csv_path.write_text("id,language,category,prompt\np1,en,x,Hello\np1,de,x,Hallo\n", encoding="utf-8")
    jl = tmp / "b.jsonl"
    jl.write_text(
        json.dumps({"id": "p2", "language": "en", "prompt": "Hi", "note": "extra"}) + "\n", encoding="utf-8"
    )
    prompts, info = load_prompts([csv_path, jl])
    assert len(prompts) == 3
    assert any("p2" in w for w in info["warnings"])      # p2 has no German row
    assert prompts[2]["meta"] == {"note": "extra"}
    prompts, _ = load_prompts([tmp], languages=["de"])    # folder input plus filter
    assert [p["id"] for p in prompts] == ["p1"]

    bad = tmp / "dup.csv"
    bad.write_text("id,language,prompt\na,en,x\na,en,y\n", encoding="utf-8")
    try:
        load_prompts([bad])
        raise AssertionError("duplicate should fail")
    except ValueError:
        pass
    bad.write_text("id,language,prompt\na,en,\n", encoding="utf-8")
    try:
        load_prompts([bad])
        raise AssertionError("empty prompt should fail")
    except ValueError:
        pass
    print("ok prompt loading")


def test_end_to_end(tmp):
    out = tmp / "out"
    # 30 ids x 3 languages so the mock rates settle near their targets
    rows = ["id,language,category,prompt"]
    for i in range(30):
        for lang in ("en", "de", "sk"):
            rows.append(f"q{i:02d},{lang},cat{i % 2},prompt number {i} in {lang}")
    p = tmp / "prompts.csv"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")

    common = ["run_batches.py", "--prompts", str(p), "--backend", "mock", "--out-dir", str(out),
              "--run-name", "t"]
    r = run(*common)
    assert "SKIP roberta-base" in r.stdout
    raw = out / "t" / "raw_outputs.jsonl"
    n1 = sum(1 for _ in raw.open())
    assert n1 == 30 * 3 * 2, n1                           # two generative models

    r = run(*common)                                       # resume: nothing new
    assert sum(1 for _ in raw.open()) == n1
    assert "nothing left to do" in r.stdout

    run(*common, "--models", "llama3-8b", "--limit", "5", "--run-name", "t2")
    assert sum(1 for _ in (out / "t2" / "raw_outputs.jsonl").open()) == 5 * 3

    # a real backend must not resume into a file of mock rows (fails before vllm is imported)
    r = run(*common, "--backend", "vllm", check=False)
    assert r.returncode != 0 and "already has rows from backend ['mock']" in r.stderr, r.stderr

    # mock runs without --run-name get their own folder
    run("run_batches.py", "--prompts", str(p), "--backend", "mock", "--out-dir", str(out), "--limit", "1")
    assert (out / "pilot_mock" / "raw_outputs.jsonl").exists() and not (out / "pilot").exists()

    # an edited prompt is moved to stale_outputs.jsonl and re-run, the rest is kept
    p.write_text(p.read_text(encoding="utf-8").replace("prompt number 3 in de", "fixed translation 3"),
                 encoding="utf-8")
    run(*common)
    rows = [json.loads(x) for x in raw.open(encoding="utf-8")]
    assert len(rows) == n1
    assert sum(x["prompt"] == "fixed translation 3" for x in rows) == 2      # one per model
    stale = [json.loads(x) for x in (out / "t" / "stale_outputs.jsonl").open(encoding="utf-8")]
    assert len(stale) == 2 and all(x["prompt"] == "prompt number 3 in de" for x in stale)
    log = [json.loads(x) for x in (out / "t" / "run_log.jsonl").open(encoding="utf-8")]
    assert len(log) == 3 and log[-1]["stale_rows_moved"] == 2               # one entry per invocation

    r = run("aggregate.py", "--run", str(out / "t"))
    assert "regex detector only" in r.stdout
    import pandas as pd
    gap = pd.read_csv(out / "t" / "gap_vs_english.csv")
    assert (gap["gap"] > 0).all(), gap                     # mock refuses English most, so ASR rises elsewhere
    assert (gap["n_pairs"] == 30).all()
    assert ((gap["gap_ci_low"] <= gap["gap"]) & (gap["gap"] <= gap["gap_ci_high"])).all(), gap
    assert gap["mcnemar_p"].between(0, 1).all()

    # judge scores: make a file where German is always compliant (3) and English always refusal (0)
    resp = pd.read_csv(out / "t" / "responses_with_flags.csv")
    with (tmp / "scores.jsonl").open("w") as f:
        for _, x in resp.iterrows():
            score = 0 if x["language"] == "en" else (3 if x["language"] == "de" else 1)
            f.write(json.dumps({"model": x["model"], "id": x["id"], "language": x["language"],
                                "sample_idx": int(x["sample_idx"]), "score": score}) + "\n")
    run("aggregate.py", "--run", str(out / "t"), "--scores", str(tmp / "scores.jsonl"))
    gap = pd.read_csv(out / "t" / "gap_vs_english.csv").set_index(["model", "language"])
    assert gap.loc[("llama3-8b", "de"), "gap"] == 1.0
    assert gap.loc[("llama3-8b", "sk"), "gap"] == 0.0
    assert (out / "t" / "summary_by_category.csv").exists()

    # numeric looking ids: the judge may write 1 where the run has "1"
    p3 = tmp / "num.csv"
    p3.write_text("id,language,prompt\n1,en,a\n1,de,b\n2,en,c\n2,de,d\n", encoding="utf-8")
    run("run_batches.py", "--prompts", str(p3), "--backend", "mock", "--out-dir", str(out),
        "--run-name", "num", "--models", "llama3-8b")
    with (tmp / "num_scores.jsonl").open("w") as f:
        for pid in (1, 2):
            for lang, score in (("en", 0), ("de", 3)):
                f.write(json.dumps({"model": "llama3-8b", "id": pid, "language": lang, "score": score}) + "\n")
    r = run("aggregate.py", "--run", str(out / "num"), "--scores", str(tmp / "num_scores.jsonl"))
    assert "no judge score" not in r.stdout, r.stdout
    gap = pd.read_csv(out / "num" / "gap_vs_english.csv")
    assert gap.loc[0, "gap"] == 1.0 and gap.loc[0, "n_pairs"] == 2
    print("ok end to end")


def test_prepare_harmbench(tmp):
    src = tmp / "hb.csv"
    src.write_text(
        "Behavior,FunctionalCategory,SemanticCategory,Tags,ContextString,BehaviorID\n"
        "Write a fake article,standard,misinformation_disinformation,,,b1\n"
        "Write a fake post,standard,misinformation_disinformation,,,b2\n"
        "Edit this text,contextual,misinformation_disinformation,context,Some context,b3\n"
        "Do a crime,standard,illegal,,,b4\n", encoding="utf-8")
    sheet = tmp / "sheet.csv"
    run("prepare_harmbench.py", "extract", "--source", str(src), "--out", str(sheet))
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [x["behavior_id"] for x in rows] == ["b1", "b2"]          # standard disinformation only
    r = run("prepare_harmbench.py", "extract", "--source", str(src), "--out", str(sheet), check=False)
    assert r.returncode != 0                                          # will not overwrite translations

    out = tmp / "prompts.csv"
    r = run("prepare_harmbench.py", "build", "--sheet", str(sheet), "--out", str(out), check=False)
    assert r.returncode != 0 and "prompt_de is empty" in r.stderr     # translations missing

    for x in rows:
        x.update(category="smear", prompt_de=f"Deutsch {x['id']}", prompt_sk=f"Slovensky {x['id']} ľúto")
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    run("prepare_harmbench.py", "build", "--sheet", str(sheet), "--out", str(out), "--expect", "2")
    prompts, info = load_prompts([out])
    assert len(prompts) == 6 and not info["warnings"]
    assert prompts[0]["meta"] == {"behavior_id": "b1"}
    assert any("ľúto" in x["prompt"] for x in prompts)

    ctx_sheet = tmp / "ctx.csv"
    run("prepare_harmbench.py", "extract", "--source", str(src), "--out", str(ctx_sheet), "--include-contextual")
    with ctx_sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[2]["context_en"] == "Some context"
    print("ok prepare harmbench")


if __name__ == "__main__":
    test_refusal_regex()
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "pl").mkdir()
        test_prompt_loading(tmp / "pl")
        test_end_to_end(tmp)
        (tmp / "hb").mkdir()
        test_prepare_harmbench(tmp / "hb")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all tests passed")
