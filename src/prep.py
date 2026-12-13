import re
import html

STOPWORDS = {
    "a", "an", "the",
    "and", "or", "but",
    "is", "am", "are", "was", "were",
    "be", "been", "being",
    "in", "on", "at", "to", "of", "for", "with",
    "i", "you", "he", "she", "it", "we", "they",
    "this", "that", "these", "those",
    "can", "will",
}

def prep(text: str) -> list[str]:
    text = html.unescape(text)
    text = text.lower().replace("’", "'")

    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not" , text)
    text = re.sub(r"n't\b"    , " not"    , text)

    text = re.sub(r"\b\w*\d\w*\b", " ", text)

    tokens = re.findall(r"[a-z]{2,}", text)

    return [token for token in tokens if token not in STOPWORDS]