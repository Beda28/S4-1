from src.prep import prep
from src.tfidf import Tfidf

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

if __name__ == "__main__":
    main()