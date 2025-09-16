import requests
from typing import Optional

OLLAMA_URL = "http://localhost:11434/api/generate"
LOCAL_MODEL = "qwen2.5:3b-instruct"
TIMEOUT = 600
MAX_INPUT_CHARS = 500


def _ollama_generate(prompt: str,
                     model: str = LOCAL_MODEL,
                     max_tokens: int = 256,
                     temperature: float = 0.2,
                     stop: Optional[list[str]] = None) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }
    if stop:
        payload["stop"] = stop
    r = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "").strip()


def generate_summary(book: str, section: str, text: str) -> str:

    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]

    prompt = f"""
    Generate a summary for the following section of {book}. The summary should be 1-2 sentences long for metadata purposes.
    Book: {book}
    Section: {section}
    """

    return _ollama_generate(prompt)


def add_metadata_to_book(book, metadata, options={}):

    if options.get("section_summary"):
        for section in book:
            print("Querying summary for section:",
                  section["book_section_title"])
            section_text = section.get("section_text")

            if section_text:
                summary = generate_summary(
                    metadata["title"], section["book_section_title"], section_text)
                section["section_summary"] = summary
                print("Summary for section:",
                      section["book_section_title"], summary)

    return book
