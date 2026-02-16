import os
from openai import OpenAI

# 🔹 Model routed via Hugging Face Router
HF_MODEL = "openai/gpt-oss-20b:groq"

def generate(prompt: str) -> str:
    token = os.getenv("API_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set")

    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=token,
    )

    completion = client.chat.completions.create(
        model=HF_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_tokens=256,
    )

    return completion.choices[0].message.content.strip()
