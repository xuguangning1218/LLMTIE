"""Refine historical NHC discussions from a JSONL file."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re

WORD_LIMIT = 50
CONTEXT_CHARS = 3000
MAX_ATTEMPTS = 2


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prompts():
    document = Path(__file__).with_name("refinement_prompt.md").read_text(encoding="utf-8")
    system, user = re.findall(r"```text\n(.*?)\n```", document, flags=re.S)
    return system, user


def format_valid(summary, completed):
    return (
        completed
        and 0 < len(summary.split()) < WORD_LIMIT
        and not re.search(r"\n\s*\n|(?m:^\s*(?:[-*#]|\d+[.)])\s+)", summary)
        and not re.match(r"(?:here\b|sure\b|summary\s*:|```)", summary, re.I)
    )


def refine(client, model, messages):
    for _ in range(MAX_ATTEMPTS):
        response = client.responses.create(
            model=model,
            input=messages,
            max_output_tokens=512,
            reasoning={"effort": "none"},
            store=False,
        )
        summary = response.output_text.strip()
        valid = format_valid(summary, response.status == "completed")
        if valid:
            break
    return summary, valid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Discussion records with id and discussion_text")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file for refined records")
    parser.add_argument("--model", default="gpt-6-luna", help="API model used to generate the summaries")
    parser.add_argument("--resume", action="store_true", help="Continue an existing output with the same inputs")
    args = parser.parse_args(argv)

    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    source = read_jsonl(args.input)
    records_by_id = {record["id"]: record for record in source}
    if len(records_by_id) != len(source):
        raise ValueError("Discussion IDs must be unique")

    results = read_jsonl(args.output) if args.resume else []
    completed = set()
    for result in results:
        record = records_by_id.get(result["id"])
        if (
            record is None
            or result["id"] in completed
            or result["discussion_text"] != record["discussion_text"]
            or result["refinement_model"] != args.model
        ):
            raise ValueError(f"Resume input differs for discussion {result['id']}")
        completed.add(result["id"])
    if args.resume and len(completed) == len(source):
        print(f"{args.output} already contains all {len(source)} discussions")
        return

    from openai import OpenAI

    client = OpenAI(timeout=120.0, max_retries=2)
    system, user = prompts()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a" if args.resume else "x", encoding="utf-8") as output:
        for record in source:
            if record["id"] in completed:
                continue
            raw = record["discussion_text"]
            summary, valid = "", False
            if len(raw.strip()) > 10:
                messages = [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": user.format(word_limit=WORD_LIMIT, discussion=raw[:CONTEXT_CHARS]),
                    },
                ]
                summary, valid = refine(client, args.model, messages)
            result = dict(record, llama_summary=summary, refinement_model=args.model, format_valid=valid)
            if result.get("match_satelite_img_path"):
                parts = PurePosixPath(result["match_satelite_img_path"].replace("\\", "/")).parts
                result["match_satelite_img_path"] = "/".join(parts[-2:])
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
    print(f"Refined {len(source)} discussion records into {args.output}")


if __name__ == "__main__":
    main()
