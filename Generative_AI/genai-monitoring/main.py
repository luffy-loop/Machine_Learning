
import os
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from llm_client import generate_with_usage
from database import collection
from monitor import monitored_db_call

load_dotenv()


def estimate_cost(input_tokens, output_tokens, provider):
    if provider == "ollama":
        return 0.0

    if input_tokens is None or output_tokens is None:
        return None

    input_rate = float(
        os.getenv("INPUT_RATE_PER_MILLION", "0")
    )

    output_rate = float(
        os.getenv("OUTPUT_RATE_PER_MILLION", "0")
    )

    cost = (
        input_tokens * input_rate
        + output_tokens * output_rate
    ) / 1_000_000

    return round(cost, 8)


def main():
    prompt = input("Enter your question: ").strip()

    if not prompt:
        print("Please enter a prompt.")
        return

    result = generate_with_usage(prompt)

    estimated_cost = estimate_cost(
        result["input_tokens"],
        result["output_tokens"],
        result["provider"]
    )

    request_id = str(uuid.uuid4())

    document = {
        "request_id": request_id,
        "created_at": datetime.now(timezone.utc),
        "prompt": prompt,
        "response": result["answer"],
        "provider": result["provider"],
        "model": result["model"],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "total_tokens": result["total_tokens"],
        "llm_latency_ms": result["llm_latency_ms"],
        "estimated_cost": estimated_cost,
        "cost_currency": "USD"
    }

    write_result, db_latency, attempts = monitored_db_call(
        "upsert_llm_log",
        lambda: collection.update_one(
            {"request_id": request_id},
            {"$setOnInsert": document},
            upsert=True
        )
    )

    print("\nAI response:")
    print(result["answer"])

    print("\nMonitoring details:")
    print("Provider:", result["provider"])
    print("Model:", result["model"])
    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("Total tokens:", result["total_tokens"])
    print("LLM latency (ms):", result["llm_latency_ms"])
    print("Estimated API cost (USD):", estimated_cost)
    print("MongoDB latency (ms):", db_latency)
    print("Database attempts:", attempts)
    print("MongoDB document ID:", write_result.upserted_id)


if __name__ == "__main__":
    main()
