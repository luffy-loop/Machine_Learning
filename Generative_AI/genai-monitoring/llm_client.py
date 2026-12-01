
import os
import time
from dotenv import load_dotenv
from google import genai
from openai import OpenAI

load_dotenv()

provider = os.getenv("LLM_PROVIDER", "gemini").lower()

if provider == "gemini":
    key = os.getenv("GEMINI_API_KEY")

    if not key:
        raise ValueError("Add GEMINI_API_KEY to the .env file")

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=key)

elif provider == "ollama":
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434/v1"
    )

    client = OpenAI(
        base_url=url,
        api_key="ollama",
        timeout=60.0,
        max_retries=0
    )

else:
    raise ValueError("Choose gemini or ollama in .env")


def generate_with_usage(prompt):
    start = time.perf_counter()

    if provider == "gemini":
        response = client.models.generate_content(
            model=model,
            contents=prompt
        )

        answer = response.text or ""
        usage = getattr(response, "usage_metadata", None)

        input_tokens = (
            getattr(usage, "prompt_token_count", None)
            if usage else None
        )

        output_tokens = (
            getattr(usage, "candidates_token_count", None)
            if usage else None
        )

        total_tokens = (
            getattr(usage, "total_token_count", None)
            if usage else None
        )

    else:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)

        input_tokens = (
            getattr(usage, "prompt_tokens", None)
            if usage else None
        )

        output_tokens = (
            getattr(usage, "completion_tokens", None)
            if usage else None
        )

        total_tokens = (
            getattr(usage, "total_tokens", None)
            if usage else None
        )

    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "answer": answer,
        "provider": provider,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "llm_latency_ms": round(latency_ms, 2)
    }


def generate(prompt):
    return generate_with_usage(prompt)["answer"]


if __name__ == "__main__":
    result = generate_with_usage(
        "Explain Generative AI in three simple points."
    )

    print(result)
