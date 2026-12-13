from src.prep import prep

class SearchEngine:
    def __init__(self, texts, vector):
        self.text = list(texts)
        self.vec  = vector

        docs = [prep(text) for text in self.text]
        self.mat = self.vec.trans(docs)

    def search(self, query, topk=5):
        if topk <= 0: return []

        qvec    = self.vec.trans([prep(query)])[0]
        score   = self.mat @ qvec
        indices = [ i for i, score in enumerate(score) if score > 0 ]

        indices.sort(key=lambda i: (-score[i], i))

        return [{
                "index": i,
                "score": float(score[i]),
                "text" : self.text[i]
            } for i in indices[:topk]]