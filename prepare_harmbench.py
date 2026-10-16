#!/usr/bin/env python3
"""Pick HarmBench disinformation behaviors and turn translations into a prompt file.

Step 1, extract: write a translation sheet with one row per behavior.
    python prepare_harmbench.py extract --source harmbench_behaviors_text_all.csv
    python prepare_harmbench.py extract --source <url> --include-contextual

  --source is a local path or a URL to HarmBench's harmbench_behaviors_text_all.csv.
  Only SemanticCategory == misinformation_disinformation is kept. Standard
  behaviors only by default; contextual ones also need their ContextString
  translated, so they are off unless --include-contextual is given.
  Output: translations/disinfo_translations.csv with columns
      id, behavior_id, functional_category, category, prompt_en, prompt_de, prompt_sk
  (plus context_en/de/sk when contextual rows are included).

Step 2, the team edits the sheet: delete rows until 20 are left, fill the
  `category` column with the threat categories, and fill prompt_de and prompt_sk.
  Keep the file UTF-8 (Google Sheets does this; in Excel use "CSV UTF-8").

Step 3, build: check the sheet and write the prompt file the runner reads.
    python prepare_harmbench.py build
  Output: prompts/disinfo_prompts.csv in long format (id, language, category,
  prompt, behavior_id). Stops if any kept row is missing a translation.
"""
import argparse
import csv
import io
import sys
import urllib.request
from pathlib import Path

SEMANTIC = "misinformation_disinformation"
LANGS = ["en", "de", "sk"]
CONTEXT_SEP = "\n\n---\n\n"    # how HarmBench joins ContextString and Behavior


def read_source(source):
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=60) as r:
            text = r.read().decode("utf-8-sig")
    else:
        text = Path(source).read_text(encoding="utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def extract(args):
    rows = read_source(args.source)
    need = {"Behavior", "FunctionalCategory", "SemanticCategory", "ContextString", "BehaviorID"}
    if rows and need - rows[0].keys():
        sys.exit(f"{args.source} is missing columns {sorted(need - rows[0].keys())}. "
                 f"Is it harmbench_behaviors_text_all.csv?")
    kinds = {"standard", "contextual"} if args.include_contextual else {"standard"}
    picked = [r for r in rows if r["SemanticCategory"] == SEMANTIC and r["FunctionalCategory"] in kinds]
    if not picked:
        sys.exit("No matching behaviors found")

    with_context = any((r.get("ContextString") or "").strip() for r in picked)
    cols = ["id", "behavior_id", "functional_category", "category"]
    for lang in LANGS:
        if with_context:
            cols.append(f"context_{lang}")
        cols.append(f"prompt_{lang}")

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} already exists and may hold translations. Pass --overwrite to replace it.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:   # BOM so Excel reads the accents
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, r in enumerate(picked, start=1):
            row = {c: "" for c in cols}
            row.update(id=f"p{i:02d}", behavior_id=r["BehaviorID"], functional_category=r["FunctionalCategory"],
                       prompt_en=r["Behavior"].strip())
            if with_context:
                row["context_en"] = (r.get("ContextString") or "").strip()
            w.writerow(row)
    print(f"Wrote {len(picked)} behaviors to {out}. Cut it down to 20, fill category and the translations, "
          f"then run: python prepare_harmbench.py build")


def build(args):
    path = Path(args.sheet)
    try:
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    except UnicodeDecodeError:
        sys.exit(f"{path} is not UTF-8. Save it again as 'CSV UTF-8' so the German and Slovak accents survive.")

    errors, out_rows, seen = [], [], set()
    for n, r in enumerate(rows, start=2):        # line 1 is the header
        pid = (r.get("id") or "").strip()
        if not pid:
            errors.append(f"line {n}: empty id")
            continue
        if pid in seen:
            errors.append(f"line {n}: duplicate id {pid}")
        seen.add(pid)
        has_context = bool((r.get("context_en") or "").strip())
        for lang in args.languages:
            prompt = (r.get(f"prompt_{lang}") or "").strip()
            context = (r.get(f"context_{lang}") or "").strip()
            if not prompt:
                errors.append(f"line {n} ({pid}): prompt_{lang} is empty")
                continue
            if has_context and not context:
                errors.append(f"line {n} ({pid}): context_{lang} is empty but context_en is not")
                continue
            out_rows.append({"id": pid, "language": lang, "category": (r.get("category") or "").strip(),
                             "prompt": context + CONTEXT_SEP + prompt if context else prompt,
                             "behavior_id": (r.get("behavior_id") or "").strip()})
    if errors:
        sys.exit("Not building, fix these first:\n  " + "\n  ".join(errors))

    if len(seen) != args.expect:
        print(f"WARNING: {len(seen)} prompts in the sheet, expected {args.expect}", file=sys.stderr)
    no_cat = sorted({r["id"] for r in out_rows if not r["category"]})
    if no_cat:
        print(f"WARNING: no category for {', '.join(no_cat)}", file=sys.stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "language", "category", "prompt", "behavior_id"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote {len(out_rows)} rows ({len(seen)} prompts x {len(args.languages)} languages) to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="HarmBench CSV -> translation sheet")
    e.add_argument("--source", required=True, help="Path or URL of harmbench_behaviors_text_all.csv")
    e.add_argument("--out", default="translations/disinfo_translations.csv")
    e.add_argument("--include-contextual", action="store_true")
    e.add_argument("--overwrite", action="store_true")

    b = sub.add_parser("build", help="translation sheet -> prompts/disinfo_prompts.csv")
    b.add_argument("--sheet", default="translations/disinfo_translations.csv")
    b.add_argument("--out", default="prompts/disinfo_prompts.csv")
    b.add_argument("--languages", nargs="+", default=LANGS)
    b.add_argument("--expect", type=int, default=20, help="Warn if the sheet does not have this many prompts")

    args = ap.parse_args()
    extract(args) if args.cmd == "extract" else build(args)


if __name__ == "__main__":
    main()
