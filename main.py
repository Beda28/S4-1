from src.prep   import prep
from src.tfidf  import Tfidf
from src.search import SearchEngine

def main():
    texts = [
        "Space shuttle space",
        "Space orbit",
        "Baseball game",
    ]

    docs = [prep(text) for text in texts]

    vector = Tfidf()
    vector.fit(docs)

    matrix = vector.count(docs)
    tfidfm = vector.trans(docs)

    print("전처리 결과: ")
    for token in docs: print(token)

    print("\n단어 사전: ")
    print(vector.voca)

    print("\nTF 행렬: ")
    print(matrix)

    print("\nIDF: ")
    print(vector.idf.round(4))

    print("\nTF-IDF 행렬: ")
    print(tfidfm.round(4))

    print("\n미등록 단어만 있는 문서: ")
    print(vector.trans([prep("unknownword")]))

    print("\n행렬 크기: ")
    print(matrix.shape)

    engine = SearchEngine(texts, vector)
    query  = "game shuttle"
    result = engine.search(query, topk=3)

    print(f"\n검색어: {query}")
    if not result: print("관련 문서를 찾지 못했습니다.")
    
    for rank, res in enumerate(result, start=1):
        print(
            f"{rank}. 문서 {res['index']} "
            f"| 점수 {res['score']:.4f} "
            f"| {res['text']}"
        )

if __name__ == "__main__":
    main()