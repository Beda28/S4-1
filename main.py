import argparse
from collections import Counter

from src.data   import load_data, split_data
from src.tfidf  import Tfidf
from src.search import SearchEngine
from src.vali   import validate
from src.classi import classify

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="space shuttle")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    print("데이터를 불러오는 중입니다.")
    docs = load_data()
    train, test = split_data(docs)

    print(f"전체: {len(docs)}")
    print(f"Train: {len(train)}, Test: {len(test)}")
    print("주제별 문서 수: ", dict(Counter(doc.label for doc in docs)))

    vec = Tfidf()
    vec.fit([doc.token for doc in train])

    passed, report = validate(vec, train, test)
    # print(f"\n{report}\n")

    if not passed: raise ValueError("TF-IDF 검증 실패: results/validation.txt 확인")

    print(classify(vec, train, test))

    print(f"사전 크기: {len(vec.voca)}")

    engine = SearchEngine([doc.text for doc in docs], vec)
    result = engine.search(args.query, args.topk)
    textr  = []

    print(f"\n검색어: {args.query}")

    if not result: print("관련 문서를 찾지 못했습니다.")

    for rank, res in enumerate(result, start=1):
        doc = docs[res["index"]]
        sni = " ".join(doc.text.split())[:200]

        print(
            f"{rank}. 문서 {res['index']} "
            f"| 점수 {res['score']:.4f} "
        )
        textr.append(res['text'])
        print(sni)
    
    # for t in textr:
    #     print("\n\n==================================================\n\n")
    #     print(t)
    #     print("\n\n==================================================\n\n")

if __name__ == "__main__":
    main()