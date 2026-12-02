import httpx


MODEL = "qwen2.5:3b"


def ask_model(prompt: str) -> str:
    response = httpx.post(
        "http://127.0.0.1:11434/api/chat",
        json={
            "model": MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=httpx.Timeout(120, connect=2),
        trust_env=False,
    )
    response.raise_for_status()
    answer = response.json()["message"]["content"].strip()
    if not answer:
        raise ValueError("Ollama вернула пустой ответ.")
    return answer


def summarize(text: str) -> tuple[str, str]:
    excerpt = text[:6000]
    try:
        answer = ask_model(
            "Кратко опиши содержание фрагмента на русском. Используй только "
            "сведения из фрагмента. Текст документа:\n\n" + excerpt
        )
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return "Ollama недоступна. Начало извлечённого текста:\n" + excerpt[:500], "fallback"
    return answer, "ollama"
