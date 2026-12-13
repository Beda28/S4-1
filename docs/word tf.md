## 단어 사전 및 TF 행렬 구현

- 전처리한 단어 목록으로 공통 단어 사전 생성
- 문서별 단어 출현 횟수(TF) 계산
- IDF 계산과 정규화는 아직 미구현

입력:
- Space shuttle space
- Space orbit
- Baseball game

열 순서: baseball, game, orbit, shuttle, space

TF 행렬:
```
[[0, 0, 0, 1, 2],
 [0, 0, 1, 0, 1],
 [1, 1, 0, 0, 0]]
```
문서 3개와 단어 5개에 대응하는 (3, 5) 행렬을 확인했다.