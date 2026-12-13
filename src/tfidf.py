from collections import Counter

import numpy as np

class Tfidf:
    def __init__(self):
        self.voca = {}
        self.fitt = False

    def fit(self, doc):
        words = set()

        for tokens in doc: words.update(tokens)
        if not words: raise ValueError("사전을 만들 단어가 없습니다.")

        self.voca = {
            word: index
            for index, word in enumerate(sorted(words))
        }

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