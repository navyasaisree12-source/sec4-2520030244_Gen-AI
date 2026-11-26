
import json
import csv
import requests
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

INPUT_FILE = "golden_set.json"
OUTPUT_FILE = "baseline_results.csv"


def load_golden_set():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_question(item):
    question = item["question"]
    expected_answer = item["expected_answer"]
    keywords = item["keywords"]

    prompt = f"""
    Answer the following question clearly and accurately.

    Question: {question}
    """

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0
                }
            },
            timeout=120
        )

        response.raise_for_status()
        actual_answer = response.json()["response"]

        matched_keywords = sum(
            1 for keyword in keywords
            if keyword.lower() in actual_answer.lower()
        )

        score = (matched_keywords / len(keywords)) * 100

        status = "PASS" if score >= 60 else "REVIEW"

        return actual_answer, score, status

    except Exception as error:
        return str(error), 0, "ERROR"


def run_baseline():
    golden_set = load_golden_set()

    results = []

    print("\nStarting Golden Set Evaluation...")
    print("Model:", MODEL_NAME)
    print("Total Questions:", len(golden_set))
    print("-" * 50)

    for item in golden_set:
        print("\nEvaluating:", item["id"])

        answer, score, status = evaluate_question(item)

        results.append({
            "id": item["id"],
            "question": item["question"],
            "expected_answer": item["expected_answer"],
            "actual_answer": answer,
            "score": round(score, 2),
            "status": status,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

        print("Score:", round(score, 2), "%")
        print("Status:", status)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "id",
            "question",
            "expected_answer",
            "actual_answer",
            "score",
            "status",
            "timestamp"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    passed = sum(1 for item in results if item["status"] == "PASS")
    reviewed = sum(1 for item in results if item["status"] == "REVIEW")
    errors = sum(1 for item in results if item["status"] == "ERROR")

    print("\n" + "=" * 50)
    print("BASELINE EVALUATION SUMMARY")
    print("=" * 50)
    print("Total Questions:", len(results))
    print("Passed:", passed)
    print("Need Review:", reviewed)
    print("Errors:", errors)
    print("Results saved to:", OUTPUT_FILE)
    print("\nExperiment Release: v0.1")


if __name__ == "__main__":
    run_baseline()
