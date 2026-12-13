from collections import Counter
from dataclasses import dataclass
from pathlib     import Path

from sklearn.datasets        import fetch_20newsgroups
from sklearn.model_selection import train_test_split

from src.prep import prep

@dataclass
class Document:
    doc_id: int
    text  : str
    token : list[str]
    label : str

def load_data(p_cate=400):
    categories = [
        "sci.space",
        "comp.graphics",
        "rec.sport.baseball",
    ]

    if p_cate * len(categories) < 500: raise ValueError("전체 문서는 500개 이상이여야 합니다.")

    raw = fetch_20newsgroups(
        subset="all",
        categories=categories,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
        data_home=str(Path(__file__).resolve().parents[1] / "data")
    )

    docs  = []
    seen  = set()
    count = Counter()

    for index, (text, target) in enumerate(zip(raw.data, raw.target)):
        label = raw.target_names[target]

        if count[label] >= p_cate                       : continue
        if not isinstance(text, str) or not text.strip(): continue

        token = prep(text)
        key   = tuple(token)

        if not token or key in seen: continue

        seen.add(key)
        count[label] += 1
        docs.append(Document(index, text, token, label))

        if len(docs) == p_cate * len(categories): break

    if any(count[label] < p_cate for label in categories): raise ValueError(f"분야별 문서 수가 부족합니다: {dict(count)}")
    return docs

def split_data(docs):
    return train_test_split(
        docs, test_size=0.2, random_state=42,
        stratify=[doc.label for doc in docs]
    )