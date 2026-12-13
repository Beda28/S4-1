import html
import re
from functools import lru_cache

import nltk
from nltk.tokenize import TreebankWordTokenizer

CONTACT = re.compile(
    r"[\w.+-]+\s*@\s*[\w.-]+"
    r"|(?:https?://|www\.)\S+"
    r"|\b[\w.-]+\.(?:com|org|net|edu|gov)\b"
    r"|(?<!\w)\+?\d[\d ().-]{6,}\d(?!\w)",
    re.IGNORECASE,
)

SENSITIVE = re.compile(
    r"\b(?:diagnosed|diagnosis|cancer|hiv|aids|diabetes|"
    r"depression|medical condition)\b"
    r"|\b\d+\s+(?:[a-z]+\s+){1,4}"
    r"(?:street|road|avenue|lane|drive)\b",
    re.IGNORECASE,
)

TOKENIZER = TreebankWordTokenizer()

@lru_cache(maxsize=1)
def name_detector():
    return nltk.chunk.ne_chunker()

def exclusion_reason(text):
    text = html.unescape(text)

    if CONTACT.search(text):   return "contact"
    if SENSITIVE.search(text): return "sensitive"

    words = TOKENIZER.tokenize(text)
    tree  = name_detector().parse(nltk.pos_tag(words))

    if any(
        isinstance(node, nltk.Tree) and node.label() == "PERSON"
        for node in tree
    ):
        return "person"

    return None