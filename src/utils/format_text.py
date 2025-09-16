import re


def clean_text(raw: str) -> str:
    """
    Clean raw extracted text:
    - Replace escaped newlines (\n) and tabs with spaces
    - Collapse multiple spaces into one
    - Strip leading/trailing spaces
    """
    text = raw.replace("\\n", " ").replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text)  # collapse runs of whitespace
    return text.strip()
