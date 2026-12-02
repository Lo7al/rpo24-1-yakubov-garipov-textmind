"""Time a real TextMind run and export the answers for expert scoring."""

import argparse
import csv
import json
import time
from pathlib import Path

import httpx


def evaluate(cases, base_url, root, output):
    expected_cases = len(cases) == 10 and all(len(case["questions"]) == 5 for case in cases)
    if not expected_cases:
        raise ValueError("Нужно 10 документов по 5 вопросов.")

    fields = [
        "document", "pages", "upload_seconds", "question", "expected_answer", "expected_page",
        "expected_paragraph", "answer", "citations", "answer_seconds", "within_time", "expert_correct",
    ]
    with httpx.Client(base_url=base_url, timeout=40, trust_env=False) as client:
        with output.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for case in cases:
                document = root / case["document"]
                started = time.monotonic()
                with document.open("rb") as source:
                    uploaded = client.post("/api/documents", files={"file": (document.name, source)})
                upload_seconds = time.monotonic() - started
                uploaded.raise_for_status()
                item = uploaded.json()
                api = "/api/documents/" + item["id"]
                try:
                    for question in case["questions"]:
                        started = time.monotonic()
                        response = client.post(api + "/questions", json={"question": question["question"]})
                        response_seconds = time.monotonic() - started
                        payload = response.json()
                        writer.writerow({
                            "document": document.name, "pages": item["pages"],
                            "upload_seconds": round(upload_seconds, 3), "question": question["question"],
                            "expected_answer": question["answer"], "expected_page": question["page"],
                            "expected_paragraph": question["paragraph"], "answer": payload.get("answer", payload.get("detail")),
                            "citations": json.dumps(payload.get("citations", []), ensure_ascii=False),
                            "answer_seconds": round(response_seconds, 3),
                            "within_time": response.is_success and upload_seconds <= 30 and response_seconds <= 10,
                            "expert_correct": "",
                        })
                    file.flush()
                finally:
                    client.delete(api).raise_for_status()


def score(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 50 or any(row["expert_correct"] not in {"0", "1"} for row in rows):
        raise ValueError("Заполните expert_correct значениями 0 или 1 во всех 50 строках.")
    correct = sum(row["expert_correct"] == "1" for row in rows)
    timely = sum(row["within_time"] == "True" for row in rows)
    print(f"Точность: {correct}/50 ({correct * 2}%), порог 43/50. Скорость: {timely}/50 в пределах порогов.")
    return 0 if correct >= 43 and timely == 50 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("manifest", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--url", default="http://127.0.0.1:8000")
    result = commands.add_parser("score")
    result.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        raise SystemExit(score(args.report))
    evaluate(json.loads(args.manifest.read_text(encoding="utf-8")), args.url, args.manifest.parent, args.output)
