import html
import re


def clean_text(text: str) -> str:
    """Apply the same text normalization used in the training notebook."""
    text = html.unescape(str(text))
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_long_text(text: str, min_length: int = 450, min_chunk_length: int = 50) -> list[str]:
    if len(text) < min_length:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        candidate = (current + " " + sentence).strip()
        if len(candidate) < min_chunk_length:
            current = candidate
            continue
        if len(current) >= min_chunk_length:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        if len(current) < min_chunk_length and chunks:
            chunks[-1] = (chunks[-1] + " " + current).strip()
        else:
            chunks.append(current)

    return chunks or [text]
