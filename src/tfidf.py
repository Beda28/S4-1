from collections import Counter

import numpy as np

class Tfidf:
    def __init__(self):
        self.voca = {}
        self.fitt = False
        self.idf  = None

    def fit(self, doc):
        docs  = [list(token) for token in doc]
        words = set()

        for tokens in docs: words.update(tokens)
        if not words: raise ValueError("사전을 만들 단어가 없습니다.")

        self.voca = {
            word: index
            for index, word in enumerate(sorted(words))
        }

        df = Counter()

        for token in docs: df.update(set(token))

        dfv = np.array( [df[word] for word in self.voca], dtype=np.float64 )
        lds = len(docs)

        self.idf  = np.log((1 + lds) / (1 + dfv)) + 1
        self.fitt = True
        return self

    def count(self, doc):
        if not self.fitt: raise ValueError("사전을 먼저 만들어야 합니다.")
        docs   = list(doc)
        matrix = np.zeros( (len(docs), len(self.voca)), dtype=np.float64 )

        for row, tokens in enumerate(docs):
            fre = Counter(tokens)

            for word, count in fre.items():
                if word in self.voca:
                    col = self.voca[word]
                    matrix[row, col] = count
        
        return matrix

    def trans(self, docs):
        tf  = self.count(docs)
        mat = tf * self.idf
        nrm = np.linalg.norm(mat, axis=1, keepdims=True)

        np.divide(mat, nrm, out=mat, where=nrm != 0)
        return mat