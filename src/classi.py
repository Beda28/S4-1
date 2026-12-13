from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score)

def classify(vec, train, test):
    x_train = vec.trans([doc.token for doc in train])
    x_test  = vec.trans([doc.token for doc in test])
    y_train = [doc.label for doc in train]
    y_test  = [doc.label for doc in test]

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(x_train, y_train)
    predi = model.predict(x_test)
    accur = accuracy_score(y_test, predi)

    f1 = f1_score( y_test, predi, average="macro", zero_division=0 )

    labels = model.classes_
    matrix = confusion_matrix(y_test, predi, labels=labels)

    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(exist_ok=True)

    report = (
        "=== 문서 분류 평가 ===\n"
        "모델: LogisticRegression(max_iter=1000, random_state=42)\n"
        f"Train: {len(train)}, Test: {len(test)}\n"
        f"Accuracy: {accur:.6f}\n"
        f"Macro F1: {f1:.6f}\n\n"
        + classification_report(
            y_test, predi, labels=labels,
            digits=4, zero_division=0,
        )
        + f"\n레이블 순서: {labels.tolist()}\n"
        + f"혼동 행렬 (행=실제, 열=예측):\n{matrix}\n"
    )
    (output / "classification.txt").write_text(
        report, encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels)
    display.plot(
        ax=ax, cmap="Blues", colorbar=False,
        xticks_rotation=20, values_format="d"
    )

    ax.set_title("Document classification")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    errors = np.flatnonzero(predi != np.array(y_test))
    words  = np.array(sorted(vec.voca, key=vec.voca.get))
    lines  = [
        f"전체 오분류: {len(errors)} / {len(test)}",
        "처음 5개 사례. 주요 단어는 TF-IDF 기준이며 오분류 원인을 뜻하지 않음.",
        "",
    ]

    for index in errors[:5]:
        doc = test[index]
        top = np.argsort(-x_test[index])[:10]
        keywords = [
            words[i] for i in top if x_test[index, i] > 0
        ]

        lines.extend([
            f"문서 ID: {doc.doc_id}",
            f"실제: {doc.label}",
            f"예측: {predi[index]}",
            f"주요 단어: {', '.join(keywords)}",
            f"본문: {doc.text}",
            "",
        ])

    (output / "misclassified.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    return report