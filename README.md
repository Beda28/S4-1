# 1. 문서 개요
> TF-IDF 기반 문서 검색기 구현하기 프로젝트.

# 2. 데이터셋 출처
```
데이터는 scikit-learn 제공 20 Newsgroups 가공본을 사용했다.
[UCI 원본 안내](https://archive.ics.uci.edu/dataset/113/twenty%2Bnewsgroups)는 CC BY 4.0을 명시한다.
[scikit-learn 데이터 안내](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)
```
# 3. 진행 과정

- 기본 세팅
- 영문 텍스트 전처리 구현
- 단어 사전 및 TF 행렬 구현 [ 세부 문서 참고 ](/docs/word%20tf.md)
- IDF 계산 및 TF-IDF 벡터 변환 구현
- TF-IDF 기반 문서 검색 구현
- 실제 데이터셋 연결 및 문서 검색 CLI 구현
- sklearn 기반 TF-IDF 비교 검증 추가
- 문서 분류 평가
- 결과 보고서 추가

# 4. 결과 보고서
[ 보고서 ](/docs/result.md)