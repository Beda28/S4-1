## TF-IDF 문서 검색 구현

- 문서와 검색어를 TF-IDF 벡터로 변환
- 코사인 유사도로 점수를 계산하고 내림차순 정렬
- 점수가 0인 문서는 제외

입력:
- Space shuttle space
- Space orbit
- Baseball game

검색어: game shuttle

검색 결과:
```
1. 문서 2 | 점수 0.5000 | Baseball game
2. 문서 0 | 점수 0.3884 | Space shuttle space
```

겹치는 단어 수가 같아도 TF-IDF 가중치에 따라 점수가 달라짐을 확인했다.