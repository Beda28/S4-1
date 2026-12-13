from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

def validate(vec, train, test):
    data = {
        "Train": [doc.token for doc in train],
        "Test" : [doc.token for doc in test]
    }

    ref = TfidfVectorizer(
        analyzer=lambda tokens: tokens,
        vocabulary=vec.voca,
        lowercase=False,
        smooth_idf=True,
        sublinear_tf=False,
        norm="l2",
        use_idf=True,
        dtype=np.float64
    )
    ref.fit(data["Train"])

    tol = 1e-6
    idf = np.max(np.abs(vec.idf - ref.idf_))
    pas = bool(np.isfinite(idf) and idf <= tol)


    lines = [
        "=== TF-IDF 검증 ===",
        f"sklearn: {sklearn.__version__}",
        "smooth_idf=True, sublinear_tf=False, norm='l2'",
        "use_idf=True, dtype=float64, 동일 토큰과 사전 사용",
        "직접 구현과 sklearn 모두 Train에서만 학습",
        f"IDF 최대 오차: {idf:.6e}",
    ]

    for name, tokens in data.items():
        act = vec.trans(tokens)
        exp = ref.transform(tokens).toarray()

        if act.shape != exp.shape:
            pas = False
            lines.append(f"{name}: 행렬 크기 불일치")
            continue

        err  = np.abs(act - exp)
        maxi = err.max()
        mean = err.mean()

        pas = pas and bool(np.isfinite(maxi) and maxi <= tol)
        lines.extend([
            f"{name} 행렬 크기: {act.shape}",
            f"{name} 최대 오차: {maxi:.6e}",
            f"{name} 평균 오차: {mean:.6e}",
        ])
    
    lines.append(
        f"결과: {'PASS' if pas else 'FAIL'} "
        f"(허용 오차 {tol})"
    )
    report = "\n".join(lines)

    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(exist_ok=True)
    (output / "validation.txt").write_text(
        report + "\n", encoding="utf-8"
    )

    return pas, report