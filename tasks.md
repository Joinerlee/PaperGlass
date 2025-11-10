# RAG 시스템 개발 학습 로드맵: 논문부터 프로덕션까지

> **목표**: 8주 동안 RAG 시스템의 이론과 실제 구현을 모두 마스터하여, 실무에서 바로 활용할 수 있는 개발자가 됩니다.

**학습 철학**:
1. **이론 먼저, 구현 나중**: 논문을 읽고 "왜 이렇게 설계했는가"를 이해한 후 코드 작성
2. **처음부터 직접 구현**: 라이브러리에 의존하지 않고 핵심 로직을 직접 구현
3. **실패를 통해 배우기**: 일부러 문제를 만들어보고 디버깅하며 시스템 이해도 향상
4. **측정 가능한 학습**: 모든 단계에서 "내가 정말 이해했는가?"를 코드와 실험으로 증명

---

## 학습 결과물

### 8주 후 당신이 할 수 있게 되는 것들:

**기술적 역량**:
- [ ] RAG 파이프라인의 각 컴포넌트를 밑바닥부터 구현할 수 있음
- [ ] vLLM의 PagedAttention, Continuous Batching 원리를 설명할 수 있음
- [ ] BM25, Dense Retrieval, Graph RAG의 장단점을 실험으로 증명할 수 있음
- [ ] GPU 메트릭을 보고 병목 지점을 정확히 짚어낼 수 있음
- [ ] 레이턴시 급증 시 원인을 5분 안에 파악하고 해결할 수 있음

**실무 적용 능력**:
- [ ] "이 문서에서 정보 추출이 필요해요" → 2일 안에 프로토타입 배포
- [ ] "검색 정확도가 낮아요" → 3가지 개선안을 데이터로 비교하여 제시
- [ ] "시스템이 느려요" → Grafana 대시보드 보면서 실시간 최적화

---

## 프로젝트 구조

```
PaperGlass/
├── learning/                      # 학습 자료
│   ├── papers/                    # 읽은 논문 정리
│   │   ├── rag-foundation.md
│   │   ├── vllm-architecture.md
│   │   ├── hybrid-retrieval.md
│   │   └── evaluation-methods.md
│   ├── concepts/                  # 개념 정리
│   │   ├── embeddings.md
│   │   ├── attention-mechanism.md
│   │   └── vector-search.md
│   └── experiments/               # 학습용 실험
│       ├── exp00_understand_embeddings/
│       ├── exp01_implement_bm25/
│       └── exp02_visualize_attention/
├── implementation/                # 직접 구현한 코드
│   ├── 01_from_scratch/           # 라이브러리 없이 순수 구현
│   │   ├── bm25.py
│   │   ├── vector_search.py
│   │   └── reranker.py
│   ├── 02_with_libraries/         # 라이브러리 활용 버전
│   │   └── optimized_retriever.py
│   └── 03_production/             # 프로덕션 버전
│       └── rag_system.py
├── src/                           # 최종 시스템
│   ├── parsers/
│   ├── retrieval/
│   ├── generation/
│   └── api/
├── monitoring/                    # 모니터링 설정
│   ├── dashboards/
│   └── alerts/
├── docs/                          # 문서
│   ├── what-i-learned.md          # 학습 일지
│   ├── debugging-stories.md       # 삽질 기록
│   └── optimization-guide.md      # 최적화 가이드
└── README.md
```

---

## Week 1: RAG 기초 이론 및 첫 구현

### Day 1-2: RAG의 작동 원리 이해

#### 📚 학습 목표
- RAG가 왜 필요한지, LLM의 한계가 무엇인지 이해
- Retrieval과 Generation이 어떻게 결합되는지 구조 파악

#### 📖 필독 자료
- [ ] **논문 읽기**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2020)
  - 읽으면서 정리할 것:
    ```markdown
    ## learning/papers/rag-foundation.md

    ### 핵심 아이디어
    - 문제: LLM은 학습 데이터에 없는 최신 정보나 사적 문서를 알 수 없음
    - 해결: 외부 문서를 검색(Retrieve)하여 프롬프트에 추가(Augment)

    ### 아키텍처
    [직접 그린 다이어그램 첨부]

    Query → Retriever → Top-K Documents → LLM(Query + Docs) → Answer

    ### 핵심 수식
    P(y|x) = Σ P(z|x) * P(y|x,z)
    - z: 검색된 문서
    - P(z|x): 검색 모델이 문서 z를 찾을 확률
    - P(y|x,z): LLM이 x와 z로 y를 생성할 확률

    ### 내가 이해한 것
    - RAG는 "LLM에게 참고 자료를 주는 것"과 같음
    - 검색이 틀리면 생성도 틀림 (Garbage In, Garbage Out)

    ### 궁금한 점
    - Top-K를 몇으로 설정해야 최적인가? → 실험 필요
    - 검색된 문서가 서로 모순되면? → 실험 필요
    ```

- [ ] **블로그 읽기**:
  - LangChain 공식 문서: "What is RAG?"
  - Pinecone: "Retrieval Augmented Generation: The Complete Guide"

#### 💻 실습 1: 가장 단순한 RAG 구현 (50줄 이하)

```python
# learning/experiments/exp00_minimal_rag/minimal_rag.py

"""
목표: 라이브러리 최소화하고 RAG의 핵심만 구현
- 문서를 벡터로 변환
- 쿼리와 유사한 문서 찾기
- LLM에 문서 + 쿼리 전달
"""

import numpy as np
from openai import OpenAI

client = OpenAI()

# 1. 문서 준비 (간단한 예제)
documents = [
    "파리는 프랑스의 수도입니다.",
    "도쿄는 일본의 수도입니다.",
    "서울은 한국의 수도입니다.",
]

# 2. 임베딩 함수 (OpenAI API 사용)
def embed(text: str) -> np.ndarray:
    """텍스트를 벡터로 변환"""
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=text
    )
    return np.array(response.data[0].embedding)

# 3. 문서 임베딩 (사전 계산)
doc_embeddings = [embed(doc) for doc in documents]
print(f"임베딩 차원: {len(doc_embeddings[0])}")

# 4. 검색 함수 (코사인 유사도)
def retrieve(query: str, top_k: int = 2) -> list:
    """쿼리와 가장 유사한 문서 반환"""
    query_embedding = embed(query)

    # 코사인 유사도 계산
    similarities = []
    for doc_emb in doc_embeddings:
        # 코사인 유사도 = dot product / (norm1 * norm2)
        similarity = np.dot(query_embedding, doc_emb) / (
            np.linalg.norm(query_embedding) * np.linalg.norm(doc_emb)
        )
        similarities.append(similarity)

    # 상위 k개 인덱스
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    return [documents[i] for i in top_indices]

# 5. RAG 함수
def rag(query: str) -> str:
    """Retrieval + Generation"""
    # 검색
    retrieved_docs = retrieve(query, top_k=2)
    print(f"검색된 문서: {retrieved_docs}")

    # 프롬프트 구성
    context = "\n".join(retrieved_docs)
    prompt = f"""
다음 문서를 참고하여 질문에 답하세요.

문서:
{context}

질문: {query}

답변:
"""

    # 생성
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content

# 6. 테스트
if __name__ == "__main__":
    question = "일본의 수도는 어디인가요?"
    answer = rag(question)
    print(f"\n질문: {question}")
    print(f"답변: {answer}")
```

#### ✅ 체크포인트: 스스로 질문하기
- [ ] 코사인 유사도가 정확히 무엇을 측정하는가?
  - 답변을 `learning/concepts/cosine-similarity.md`에 작성
  - 직접 그림을 그려서 설명할 수 있는가?

- [ ] Top-K를 1, 2, 5로 바꾸면 답변이 어떻게 달라지는가?
  - 실험 결과를 `learning/experiments/exp00_minimal_rag/top_k_experiment.md`에 기록

- [ ] 검색된 문서에 답이 없으면 LLM이 환각(hallucination)을 일으키는가?
  - 테스트 케이스 작성: "프랑스의 대통령은?" (문서에 없는 정보)

---

### Day 3-4: Embedding의 원리 이해

#### 📚 학습 목표
- 임베딩이 어떻게 "의미"를 벡터로 변환하는지 이해
- 임베딩 모델의 종류와 차이점 파악

#### 📖 필독 자료
- [ ] **논문**: "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks" (Reimers et al., 2019)
  - 정리 포인트:
    ```markdown
    ## learning/papers/sentence-bert.md

    ### 왜 BERT를 그대로 쓰면 안 되나?
    - BERT는 문장 쌍을 입력받아야 유사도 계산 가능
    - 10,000개 문서에서 검색하려면 10,000번 BERT 실행 필요 (너무 느림)

    ### Sentence-BERT의 해결책
    - 각 문장을 독립적으로 임베딩 (한 번만 계산)
    - 임베딩 간 코사인 유사도로 비교 (빠름)

    ### 학습 방법
    - Siamese Network: 같은 모델을 두 번 사용
    - Contrastive Loss: 유사한 문장은 가깝게, 다른 문장은 멀게

    ### 직접 구현해볼 부분
    - Mean pooling (BERT 출력의 평균)
    - Cosine similarity
    ```

#### 💻 실습 2: 임베딩 직접 만들어보기

```python
# learning/experiments/exp01_understand_embeddings/simple_embedding.py

"""
목표: 임베딩의 원리를 이해하기 위해 가장 단순한 버전 구현
- Bag of Words (BoW)
- TF-IDF
- (선택) Word2Vec의 아이디어
"""

import numpy as np
from collections import Counter
from typing import List

class SimpleEmbedding:
    """가장 단순한 임베딩: Bag of Words"""

    def __init__(self):
        self.vocab = {}  # 단어 → 인덱스

    def fit(self, documents: List[str]):
        """문서들로부터 단어 사전 구축"""
        all_words = set()
        for doc in documents:
            words = doc.lower().split()
            all_words.update(words)

        # 단어에 인덱스 부여
        self.vocab = {word: idx for idx, word in enumerate(sorted(all_words))}
        print(f"단어 사전 크기: {len(self.vocab)}")

    def embed(self, text: str) -> np.ndarray:
        """텍스트를 벡터로 변환 (단어 빈도)"""
        words = text.lower().split()
        vector = np.zeros(len(self.vocab))

        for word in words:
            if word in self.vocab:
                idx = self.vocab[word]
                vector[idx] += 1

        return vector

# 테스트
documents = [
    "cat sits on mat",
    "dog sits on mat",
    "cat and dog are friends"
]

embedder = SimpleEmbedding()
embedder.fit(documents)

# 임베딩 생성
v1 = embedder.embed("cat sits on mat")
v2 = embedder.embed("dog sits on mat")
v3 = embedder.embed("cat eats fish")

print(f"\nv1 (cat sits on mat): {v1}")
print(f"v2 (dog sits on mat): {v2}")
print(f"v3 (cat eats fish): {v3}")

# 유사도 계산
def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

print(f"\nv1 vs v2 유사도: {cosine_similarity(v1, v2):.3f}")
print(f"v1 vs v3 유사도: {cosine_similarity(v1, v3):.3f}")
```

#### 📊 실습 3: 임베딩 시각화

```python
# learning/experiments/exp01_understand_embeddings/visualize_embeddings.py

"""
목표: 임베딩 공간을 2D로 시각화하여 직관 얻기
"""

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer

# 1. 실제 임베딩 모델 로드
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. 다양한 문장 준비
sentences = [
    # 동물 그룹
    "고양이가 쥐를 잡았다",
    "개가 공을 물었다",
    "새가 하늘을 날았다",

    # 음식 그룹
    "피자는 맛있다",
    "치킨은 바삭하다",
    "햄버거를 먹었다",

    # 날씨 그룹
    "오늘 날씨가 좋다",
    "비가 많이 온다",
    "눈이 내린다"
]

# 3. 임베딩 생성
embeddings = model.encode(sentences)
print(f"임베딩 차원: {embeddings.shape}")

# 4. PCA로 2D 축소
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings)

# 5. 시각화
plt.figure(figsize=(10, 8))
colors = ['red']*3 + ['blue']*3 + ['green']*3

for i, (x, y) in enumerate(embeddings_2d):
    plt.scatter(x, y, c=colors[i], s=100)
    plt.annotate(sentences[i], (x, y), fontsize=9,
                 xytext=(5, 5), textcoords='offset points')

plt.title('문장 임베딩 시각화 (2D PCA)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('learning/experiments/exp01_understand_embeddings/embedding_visualization.png', dpi=150)
plt.show()
```

#### ✅ 체크포인트
- [ ] "cat"과 "dog"의 임베딩이 왜 가까운가? → `learning/concepts/semantic-similarity.md`에 정리
- [ ] BoW의 한계는? (단어 순서 무시) → TF-IDF와 비교
- [ ] 임베딩 차원이 높을수록 좋은가? → curse of dimensionality 조사

---

### Day 5-7: 벡터 검색 엔진 직접 구현

#### 📚 학습 목표
- FAISS가 어떻게 빠른 검색을 하는지 원리 이해
- 직접 구현해보며 인덱싱, 검색 알고리즘 학습

#### 📖 필독 자료
- [ ] **논문**: "Billion-scale similarity search with GPUs" (Johnson et al., 2017) - FAISS 논문
  - 읽으면서 정리:
    ```markdown
    ## learning/papers/faiss-architecture.md

    ### 문제: Brute Force는 느리다
    - 1M개 문서에서 검색 시 1M번 거리 계산 필요
    - O(n) 복잡도 → 실시간 불가

    ### 해결책 1: Product Quantization (PQ)
    - 벡터를 여러 sub-vector로 분할
    - 각 sub-vector를 codebook으로 압축
    - 메모리 절약 + 빠른 거리 계산

    ### 해결책 2: IVF (Inverted File Index)
    - 벡터를 클러스터로 그룹화
    - 가장 가까운 클러스터만 검색
    - O(sqrt(n)) 복잡도

    ### 내가 구현해볼 것
    - Brute Force 검색
    - K-means 기반 간단한 IVF
    ```

#### 💻 실습 4: 벡터 검색 처음부터 구현

```python
# implementation/01_from_scratch/vector_search.py

"""
목표: FAISS 없이 벡터 검색 직접 구현
- Brute Force
- K-means 기반 IVF (Inverted File Index)
"""

import numpy as np
import time
from typing import List, Tuple

class BruteForceSearch:
    """무차별 대입 검색 (기준선)"""

    def __init__(self):
        self.vectors = None

    def add(self, vectors: np.ndarray):
        """벡터 추가"""
        self.vectors = vectors
        print(f"인덱스에 {len(vectors)}개 벡터 추가")

    def search(self, query: np.ndarray, k: int = 5) -> Tuple[List[int], List[float]]:
        """쿼리와 가장 가까운 k개 벡터 검색"""
        # 모든 벡터와 거리 계산
        distances = np.linalg.norm(self.vectors - query, axis=1)

        # 상위 k개 인덱스
        top_k_indices = np.argsort(distances)[:k]
        top_k_distances = distances[top_k_indices]

        return top_k_indices.tolist(), top_k_distances.tolist()


class SimpleIVF:
    """K-means 기반 간단한 IVF 구현"""

    def __init__(self, n_clusters: int = 100):
        self.n_clusters = n_clusters
        self.centroids = None
        self.cluster_assignments = None
        self.vectors = None

    def add(self, vectors: np.ndarray):
        """벡터 추가 및 클러스터링"""
        print(f"IVF 인덱스 구축 중... (클러스터: {self.n_clusters})")

        self.vectors = vectors

        # K-means 클러스터링
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        self.cluster_assignments = kmeans.fit_predict(vectors)
        self.centroids = kmeans.cluster_centers_

        print(f"클러스터링 완료")

    def search(self, query: np.ndarray, k: int = 5, n_probe: int = 5) -> Tuple[List[int], List[float]]:
        """
        쿼리와 가장 가까운 k개 벡터 검색

        Args:
            n_probe: 검색할 클러스터 개수 (정확도 vs 속도 트레이드오프)
        """
        # 1. 쿼리와 가장 가까운 n_probe개 클러스터 찾기
        centroid_distances = np.linalg.norm(self.centroids - query, axis=1)
        closest_clusters = np.argsort(centroid_distances)[:n_probe]

        # 2. 해당 클러스터의 벡터들만 검색
        candidate_indices = []
        for cluster_id in closest_clusters:
            indices = np.where(self.cluster_assignments == cluster_id)[0]
            candidate_indices.extend(indices)

        # 3. 후보 벡터들과 거리 계산
        candidate_vectors = self.vectors[candidate_indices]
        distances = np.linalg.norm(candidate_vectors - query, axis=1)

        # 4. 상위 k개
        top_k_in_candidates = np.argsort(distances)[:k]
        top_k_indices = [candidate_indices[i] for i in top_k_in_candidates]
        top_k_distances = distances[top_k_in_candidates]

        return top_k_indices, top_k_distances.tolist()


# 벤치마크
if __name__ == "__main__":
    print("=== 벡터 검색 벤치마크 ===\n")

    # 테스트 데이터 생성
    n_vectors = 100000
    dim = 384
    n_queries = 100

    print(f"데이터셋: {n_vectors}개 벡터, 차원: {dim}")

    vectors = np.random.randn(n_vectors, dim).astype('float32')
    queries = np.random.randn(n_queries, dim).astype('float32')

    # 1. Brute Force
    print("\n[1] Brute Force 검색")
    bf = BruteForceSearch()
    bf.add(vectors)

    start = time.time()
    for query in queries:
        indices, distances = bf.search(query, k=5)
    bf_time = time.time() - start
    print(f"검색 시간: {bf_time:.3f}초 ({bf_time/n_queries*1000:.1f}ms per query)")

    # 2. IVF
    print("\n[2] IVF 검색 (n_probe=5)")
    ivf = SimpleIVF(n_clusters=100)
    ivf.add(vectors)

    start = time.time()
    for query in queries:
        indices, distances = ivf.search(query, k=5, n_probe=5)
    ivf_time = time.time() - start
    print(f"검색 시간: {ivf_time:.3f}초 ({ivf_time/n_queries*1000:.1f}ms per query)")

    # 3. 속도 비교
    speedup = bf_time / ivf_time
    print(f"\n속도 향상: {speedup:.1f}배")

    # 4. 정확도 검증 (첫 쿼리로 테스트)
    bf_indices, _ = bf.search(queries[0], k=5)
    ivf_indices, _ = ivf.search(queries[0], k=5, n_probe=5)

    # Top-5 중 몇 개가 일치하는가?
    overlap = len(set(bf_indices) & set(ivf_indices))
    print(f"\nTop-5 일치도: {overlap}/5")
```

#### ✅ 체크포인트
- [ ] n_probe를 1, 5, 20으로 바꾸면 속도와 정확도가 어떻게 변하는가?
  - 그래프로 그려서 `learning/experiments/exp02_vector_search/accuracy_vs_speed.png`에 저장

- [ ] 100,000개가 아니라 1,000,000개 벡터에서는 어떻게 되는가?
  - 스케일링 특성 분석

- [ ] FAISS 라이브러리를 써보고 내 구현과 비교
  ```python
  import faiss
  index = faiss.IndexIVFFlat(...)
  # 내 구현과 속도, 정확도 비교
  ```

---

## Week 2: 문서 파싱 및 청킹 전략

### Day 8-10: PDF 파싱의 어려움 이해

#### 📚 학습 목표
- PDF가 왜 파싱하기 어려운지 이해 (구조 vs 텍스트)
- 테이블, 이미지, 스캔 문서의 문제점 파악

#### 📖 필독 자료
- [ ] **논문**: "LayoutLM: Pre-training of Text and Layout for Document Understanding" (Xu et al., 2020)
- [ ] **기술 문서**: "Marker: Fast and Accurate PDF to Markdown Converter" (GitHub 문서)

#### 💻 실습 5: PDF 파싱 방법 비교

```python
# learning/experiments/exp03_pdf_parsing/compare_parsers.py

"""
목표: 여러 파싱 방법의 장단점을 직접 경험
- pypdf (단순 텍스트 추출)
- pdfplumber (레이아웃 고려)
- Marker (구조적 변환)
"""

import pypdf
import pdfplumber
from marker.convert import convert_single_pdf
from marker.models import load_all_models

def parse_with_pypdf(pdf_path: str) -> str:
    """pypdf로 텍스트 추출"""
    reader = pypdf.PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def parse_with_pdfplumber(pdf_path: str) -> str:
    """pdfplumber로 텍스트 + 테이블 추출"""
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            # 텍스트
            text += page.extract_text() or ""

            # 테이블
            tables = page.extract_tables()
            for table in tables:
                text += "\n[TABLE]\n"
                for row in table:
                    text += " | ".join(str(cell) for cell in row) + "\n"

    return text

def parse_with_marker(pdf_path: str) -> str:
    """Marker로 Markdown 변환"""
    models = load_all_models()
    markdown, metadata = convert_single_pdf(pdf_path, models)
    return markdown

# 테스트: 테이블이 포함된 PDF
pdf_path = "test_documents/financial_report.pdf"

print("=== pypdf 결과 ===")
pypdf_result = parse_with_pypdf(pdf_path)
print(pypdf_result[:500])

print("\n=== pdfplumber 결과 ===")
pdfplumber_result = parse_with_pdfplumber(pdf_path)
print(pdfplumber_result[:500])

print("\n=== Marker 결과 ===")
marker_result = parse_with_marker(pdf_path)
print(marker_result[:500])

# 비교 분석
print("\n=== 비교 ===")
print(f"pypdf 길이: {len(pypdf_result)}")
print(f"pdfplumber 길이: {len(pdfplumber_result)}")
print(f"Marker 길이: {len(marker_result)}")

# 테이블 보존 확인
if "| " in pypdf_result:
    print("pypdf: 테이블 구조 보존됨")
else:
    print("pypdf: 테이블 구조 손실")
```

#### 📝 과제: 파싱 실패 케이스 수집

```markdown
## learning/experiments/exp03_pdf_parsing/failure_cases.md

### 케이스 1: 복잡한 테이블
- 문서: financial_report.pdf, 5페이지
- pypdf 결과: "Q1100Q2150Q3200" (구분자 없음)
- pdfplumber 결과: "Q1 | 100\nQ2 | 150\nQ3 | 200" (구조 보존)
- 결론: pypdf는 테이블에 부적합

### 케이스 2: 스캔된 PDF
- 문서: scanned_contract.pdf
- pypdf 결과: "" (빈 문자열)
- OCR 필요
- 해결: Marker + DeepSeek OCR

### 케이스 3: 다단 레이아웃
- 문서: newspaper.pdf
- pypdf 결과: 왼쪽 단과 오른쪽 단이 섞임
- pdfplumber: 순서 보존
```

---

### Day 11-14: Chunking 전략 실험

#### 📚 학습 목표
- Chunk 크기와 overlap이 검색 정확도에 미치는 영향 이해
- Semantic Chunking vs Fixed-size Chunking 비교

#### 📖 필독 자료
- [ ] LangChain 문서: "Text Splitters"
- [ ] 논문: "Lost in the Middle: How Language Models Use Long Contexts" (Liu et al., 2023)

#### 💻 실습 6: Chunking 전략 직접 구현

```python
# implementation/01_from_scratch/chunking.py

"""
목표: 다양한 청킹 전략 구현 및 비교
"""

from typing import List
import re

class FixedSizeChunker:
    """고정 크기 청킹"""

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> List[str]:
        """텍스트를 고정 크기로 분할"""
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)

            # Overlap 적용
            start = end - self.overlap

        return chunks


class SentenceChunker:
    """문장 단위 청킹"""

    def __init__(self, max_sentences: int = 5):
        self.max_sentences = max_sentences

    def chunk(self, text: str) -> List[str]:
        """문장을 분리하고 max_sentences개씩 묶기"""
        # 간단한 문장 분리 (실제로는 nltk, spacy 사용)
        sentences = re.split(r'[.!?]\s+', text)

        chunks = []
        for i in range(0, len(sentences), self.max_sentences):
            chunk = ". ".join(sentences[i:i+self.max_sentences])
            chunks.append(chunk)

        return chunks


class SemanticChunker:
    """의미 기반 청킹 (임베딩 유사도 사용)"""

    def __init__(self, similarity_threshold: float = 0.8):
        self.threshold = similarity_threshold
        # 임베딩 모델 (실제 구현)
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def chunk(self, text: str) -> List[str]:
        """의미적으로 유사한 문장들을 묶기"""
        # 문장 분리
        sentences = re.split(r'[.!?]\s+', text)

        # 각 문장 임베딩
        embeddings = self.model.encode(sentences)

        # 유사도 기반으로 그룹화
        chunks = []
        current_chunk = [sentences[0]]

        for i in range(1, len(sentences)):
            # 이전 문장과 유사도 계산
            prev_emb = embeddings[i-1]
            curr_emb = embeddings[i]

            similarity = np.dot(prev_emb, curr_emb) / (
                np.linalg.norm(prev_emb) * np.linalg.norm(curr_emb)
            )

            if similarity > self.threshold:
                # 같은 청크에 추가
                current_chunk.append(sentences[i])
            else:
                # 새 청크 시작
                chunks.append(". ".join(current_chunk))
                current_chunk = [sentences[i]]

        # 마지막 청크
        chunks.append(". ".join(current_chunk))

        return chunks


# 실험: 어떤 청킹이 가장 좋은가?
if __name__ == "__main__":
    # 테스트 텍스트 (주제 변화가 있는 긴 문서)
    text = """
    인공지능은 현대 기술의 핵심입니다.
    머신러닝과 딥러닝은 AI의 주요 분야입니다.
    신경망은 인간의 뇌를 모방합니다.

    요리는 예술과 과학의 결합입니다.
    좋은 재료가 맛있는 음식의 비결입니다.
    조리 시간과 온도 조절이 중요합니다.
    """

    # 1. Fixed Size
    fixed = FixedSizeChunker(chunk_size=100, overlap=20)
    fixed_chunks = fixed.chunk(text)
    print(f"Fixed Size 청크 수: {len(fixed_chunks)}")

    # 2. Sentence
    sentence = SentenceChunker(max_sentences=3)
    sentence_chunks = sentence.chunk(text)
    print(f"Sentence 청크 수: {len(sentence_chunks)}")

    # 3. Semantic
    semantic = SemanticChunker(similarity_threshold=0.7)
    semantic_chunks = semantic.chunk(text)
    print(f"Semantic 청크 수: {len(semantic_chunks)}")
    print("\nSemantic 청크:")
    for i, chunk in enumerate(semantic_chunks):
        print(f"[{i}] {chunk[:100]}...")
```

#### 📊 실습 7: 청킹 전략 평가 실험

```python
# learning/experiments/exp04_chunking_strategies/evaluate.py

"""
목표: 청킹 전략이 검색 정확도에 미치는 영향 측정
"""

def evaluate_chunking_strategy(chunker, documents, questions):
    """
    특정 청킹 전략의 성능 평가

    Returns:
        {
            "context_recall": float,
            "avg_chunk_size": float,
            "num_chunks": int
        }
    """
    # 1. 문서를 청크로 분할
    all_chunks = []
    for doc in documents:
        chunks = chunker.chunk(doc)
        all_chunks.extend(chunks)

    # 2. 임베딩 및 인덱스 구축
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    chunk_embeddings = model.encode(all_chunks)

    # 3. 각 질문에 대해 검색
    correct = 0
    for q in questions:
        query_emb = model.encode([q['question']])[0]

        # 코사인 유사도
        similarities = [
            np.dot(query_emb, chunk_emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(chunk_emb)
            )
            for chunk_emb in chunk_embeddings
        ]

        # Top-5 검색
        top_5_indices = np.argsort(similarities)[-5:][::-1]
        retrieved_chunks = [all_chunks[i] for i in top_5_indices]

        # 정답이 검색된 청크에 포함되어 있는가?
        if any(q['answer'] in chunk for chunk in retrieved_chunks):
            correct += 1

    context_recall = correct / len(questions)
    avg_chunk_size = np.mean([len(chunk) for chunk in all_chunks])

    return {
        "context_recall": context_recall,
        "avg_chunk_size": avg_chunk_size,
        "num_chunks": len(all_chunks)
    }

# 실험 실행
strategies = {
    "Fixed-500": FixedSizeChunker(500, 50),
    "Fixed-1000": FixedSizeChunker(1000, 100),
    "Sentence-3": SentenceChunker(3),
    "Sentence-5": SentenceChunker(5),
    "Semantic-0.7": SemanticChunker(0.7),
    "Semantic-0.8": SemanticChunker(0.8)
}

results = {}
for name, chunker in strategies.items():
    print(f"평가 중: {name}")
    result = evaluate_chunking_strategy(chunker, documents, questions)
    results[name] = result

# 결과 시각화
import matplotlib.pyplot as plt

names = list(results.keys())
recalls = [r['context_recall'] for r in results.values()]
chunk_sizes = [r['avg_chunk_size'] for r in results.values()]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.bar(names, recalls)
ax1.set_ylabel('Context Recall')
ax1.set_title('청킹 전략별 검색 정확도')
ax1.tick_params(axis='x', rotation=45)

ax2.bar(names, chunk_sizes)
ax2.set_ylabel('평균 청크 크기 (문자)')
ax2.set_title('청킹 전략별 평균 청크 크기')
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('learning/experiments/exp04_chunking_strategies/results.png')
```

#### ✅ 체크포인트
- [ ] Chunk가 너무 작으면 무슨 문제가 있는가? (컨텍스트 부족)
- [ ] Overlap이 왜 필요한가? (경계에 걸친 정보 보존)
- [ ] Semantic Chunking의 장단점은? (정확하지만 느림)

---

## Week 3-4: Retrieval 방법론 심화

### Day 15-18: BM25 (Sparse Retrieval) 이해 및 구현

#### 📚 학습 목표
- BM25 알고리즘의 수학적 원리 이해
- TF-IDF와의 차이점 파악

#### 📖 필독 자료
- [ ] **논문**: "The Probabilistic Relevance Framework: BM25 and Beyond" (Robertson & Zaragoza, 2009)
  - 정리 포인트:
    ```markdown
    ## learning/papers/bm25.md

    ### BM25 수식
    score(D, Q) = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) / (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))

    - qi: 쿼리의 i번째 단어
    - f(qi, D): 문서 D에서 qi의 빈도
    - |D|: 문서 길이
    - avgdl: 평균 문서 길이
    - k1, b: 하이퍼파라미터

    ### TF-IDF와의 차이
    - TF-IDF: 선형 증가 (단어 빈도가 높을수록 계속 증가)
    - BM25: 포화 (일정 빈도 이상에서는 증가폭 감소)
    - 예: "좋다"가 10번 나온 것과 100번 나온 것의 차이를 완화

    ### 파라미터 의미
    - k1 (default 1.5): TF 포화 속도 조절
    - b (default 0.75): 문서 길이 정규화 강도
    ```

#### 💻 실습 8: BM25 처음부터 구현

```python
# implementation/01_from_scratch/bm25.py

"""
목표: BM25를 밑바닥부터 구현하여 원리 이해
"""

import math
import numpy as np
from collections import Counter
from typing import List, Dict

class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Args:
            k1: TF 포화 파라미터 (높을수록 빈도에 민감)
            b: 문서 길이 정규화 강도 (0=없음, 1=완전)
        """
        self.k1 = k1
        self.b = b

        self.documents = []
        self.doc_lengths = []
        self.avgdl = 0
        self.doc_freqs = Counter()  # 각 단어가 몇 개 문서에 등장하는가
        self.idf = {}

    def fit(self, documents: List[str]):
        """문서로부터 통계 계산"""
        self.documents = documents
        N = len(documents)

        # 1. 문서 길이 저장
        for doc in documents:
            words = doc.lower().split()
            self.doc_lengths.append(len(words))

        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths)

        # 2. 각 단어의 document frequency 계산
        for doc in documents:
            words = set(doc.lower().split())
            for word in words:
                self.doc_freqs[word] += 1

        # 3. IDF 계산
        for word, df in self.doc_freqs.items():
            # IDF = log((N - df + 0.5) / (df + 0.5) + 1)
            self.idf[word] = math.log((N - df + 0.5) / (df + 0.5) + 1)

        print(f"BM25 인덱스 구축 완료: {N}개 문서, {len(self.idf)}개 단어")

    def score(self, query: str, doc_id: int) -> float:
        """특정 문서에 대한 BM25 스코어 계산"""
        query_words = query.lower().split()
        doc_words = self.documents[doc_id].lower().split()
        doc_length = self.doc_lengths[doc_id]

        # 단어 빈도 계산
        word_freqs = Counter(doc_words)

        score = 0.0
        for word in query_words:
            if word not in self.idf:
                continue

            # TF (term frequency in document)
            tf = word_freqs[word]

            # BM25 공식
            idf = self.idf[word]
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (
                1 - self.b + self.b * (doc_length / self.avgdl)
            )

            score += idf * (numerator / denominator)

        return score

    def search(self, query: str, top_k: int = 5) -> List[int]:
        """쿼리와 가장 관련 있는 문서 반환"""
        scores = []
        for doc_id in range(len(self.documents)):
            score = self.score(query, doc_id)
            scores.append((doc_id, score))

        # 스코어 기준 정렬
        scores.sort(key=lambda x: x[1], reverse=True)

        return [doc_id for doc_id, _ in scores[:top_k]]


# 테스트
if __name__ == "__main__":
    documents = [
        "The cat sat on the mat",
        "The dog sat on the log",
        "Cats and dogs are enemies",
        "The mat was comfortable"
    ]

    bm25 = BM25(k1=1.5, b=0.75)
    bm25.fit(documents)

    # 검색
    query = "cat mat"
    top_docs = bm25.search(query, top_k=3)

    print(f"Query: {query}")
    for rank, doc_id in enumerate(top_docs, 1):
        score = bm25.score(query, doc_id)
        print(f"{rank}. [Score: {score:.3f}] {documents[doc_id]}")
```

#### 📊 실습 9: BM25 파라미터 튜닝 실험

```python
# learning/experiments/exp05_bm25_tuning/parameter_sweep.py

"""
목표: k1과 b 파라미터가 검색 성능에 미치는 영향 분석
"""

import numpy as np
import matplotlib.pyplot as plt
from implementation.from_scratch.bm25 import BM25

def evaluate_bm25(k1, b, documents, queries):
    """특정 파라미터로 BM25 평가"""
    bm25 = BM25(k1=k1, b=b)
    bm25.fit(documents)

    # MRR (Mean Reciprocal Rank) 계산
    reciprocal_ranks = []
    for query, relevant_doc_id in queries:
        top_docs = bm25.search(query, top_k=10)

        # 정답 문서의 순위
        if relevant_doc_id in top_docs:
            rank = top_docs.index(relevant_doc_id) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)

    mrr = np.mean(reciprocal_ranks)
    return mrr

# 파라미터 그리드 서치
k1_values = [0.5, 1.0, 1.5, 2.0, 2.5]
b_values = [0.0, 0.25, 0.5, 0.75, 1.0]

results = np.zeros((len(k1_values), len(b_values)))

for i, k1 in enumerate(k1_values):
    for j, b in enumerate(b_values):
        mrr = evaluate_bm25(k1, b, documents, queries)
        results[i, j] = mrr
        print(f"k1={k1}, b={b}: MRR={mrr:.3f}")

# 히트맵으로 시각화
plt.figure(figsize=(8, 6))
plt.imshow(results, cmap='viridis', aspect='auto')
plt.colorbar(label='MRR')
plt.xticks(range(len(b_values)), b_values)
plt.yticks(range(len(k1_values)), k1_values)
plt.xlabel('b (문서 길이 정규화)')
plt.ylabel('k1 (TF 포화)')
plt.title('BM25 파라미터 튜닝')

# 각 셀에 값 표시
for i in range(len(k1_values)):
    for j in range(len(b_values)):
        plt.text(j, i, f'{results[i,j]:.3f}',
                ha='center', va='center', color='white')

plt.tight_layout()
plt.savefig('learning/experiments/exp05_bm25_tuning/parameter_heatmap.png')
```

#### ✅ 체크포인트
- [ ] k1=0일 때 BM25는 무엇과 같은가? (IDF만 사용)
- [ ] b=0일 때 BM25는 무엇과 같은가? (문서 길이 무시)
- [ ] "좋다 좋다 좋다" (3번) vs "좋다"(1번)의 스코어 차이는? → 포화 효과 확인

---

### Day 19-21: Dense + Sparse Hybrid 검색 구현

#### 📚 학습 목표
- Dense와 Sparse 검색의 상호 보완성 이해
- Reciprocal Rank Fusion (RRF) 알고리즘 학습

#### 📖 필독 자료
- [ ] **논문**: "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods" (Cormack et al., 2009)

#### 💻 실습 10: Hybrid Retriever 구현

```python
# implementation/02_with_libraries/hybrid_retriever.py

"""
목표: Dense(FAISS) + Sparse(BM25)를 RRF로 결합
"""

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from implementation.from_scratch.bm25 import BM25

class HybridRetriever:
    def __init__(self, alpha: float = 0.5):
        """
        Args:
            alpha: Dense vs Sparse 가중치 (0=Sparse만, 1=Dense만)
        """
        self.alpha = alpha

        # Dense retriever
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.faiss_index = None

        # Sparse retriever
        self.bm25 = BM25()

        self.documents = []

    def fit(self, documents: List[str]):
        """문서 인덱싱"""
        self.documents = documents

        # 1. Dense: FAISS 인덱스 구축
        embeddings = self.embedding_model.encode(documents)
        dimension = embeddings.shape[1]

        self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner Product (코사인 유사도)
        # L2 정규화 (코사인 유사도를 위해)
        faiss.normalize_L2(embeddings)
        self.faiss_index.add(embeddings)

        # 2. Sparse: BM25 인덱스 구축
        self.bm25.fit(documents)

        print(f"Hybrid 인덱스 구축 완료: {len(documents)}개 문서")

    def search(self, query: str, top_k: int = 5) -> List[int]:
        """Hybrid 검색 (RRF)"""
        # 1. Dense 검색
        query_emb = self.embedding_model.encode([query])
        faiss.normalize_L2(query_emb)

        _, dense_indices = self.faiss_index.search(query_emb, k=top_k * 2)
        dense_indices = dense_indices[0].tolist()

        # 2. Sparse 검색
        sparse_indices = self.bm25.search(query, top_k=top_k * 2)

        # 3. Reciprocal Rank Fusion
        rrf_scores = {}
        k = 60  # RRF 상수

        for rank, doc_id in enumerate(dense_indices, 1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + self.alpha / (k + rank)

        for rank, doc_id in enumerate(sparse_indices, 1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (1 - self.alpha) / (k + rank)

        # 4. 스코어 기준 정렬
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        return [doc_id for doc_id, _ in ranked[:top_k]]


# 실험: Dense vs Sparse vs Hybrid 비교
if __name__ == "__main__":
    documents = [
        "Machine learning is a subset of artificial intelligence",
        "Deep learning uses neural networks with many layers",
        "Natural language processing helps computers understand text",
        "Computer vision enables machines to interpret images",
        "Reinforcement learning trains agents through rewards"
    ]

    queries = [
        "neural networks",  # Dense에 유리 (의미적 유사성)
        "subset of AI",     # Sparse에 유리 (정확한 단어 매칭)
    ]

    # 1. Dense only
    dense = HybridRetriever(alpha=1.0)
    dense.fit(documents)

    # 2. Sparse only
    sparse = HybridRetriever(alpha=0.0)
    sparse.fit(documents)

    # 3. Hybrid
    hybrid = HybridRetriever(alpha=0.5)
    hybrid.fit(documents)

    for query in queries:
        print(f"\nQuery: {query}")
        print("Dense:", [documents[i] for i in dense.search(query, top_k=2)])
        print("Sparse:", [documents[i] for i in sparse.search(query, top_k=2)])
        print("Hybrid:", [documents[i] for i in hybrid.search(query, top_k=2)])
```

#### ✅ 체크포인트
- [ ] 어떤 종류의 질문에 Dense가 유리한가? (의미적 유사성)
- [ ] 어떤 종류의 질문에 Sparse가 유리한가? (정확한 단어, 전문 용어)
- [ ] alpha 값을 어떻게 정해야 하는가? → 검증 세트로 튜닝

---

## Week 5-6: LLM Serving 및 최적화

### Day 22-25: vLLM 아키텍처 이해

#### 📚 학습 목표
- PagedAttention이 어떻게 메모리를 절약하는지 이해
- Continuous Batching이 처리량을 향상시키는 원리 파악

#### 📖 필독 자료
- [ ] **논문**: "Efficient Memory Management for Large Language Model Serving with PagedAttention" (Kwon et al., 2023)
  - 읽으면서 정리:
    ```markdown
    ## learning/papers/vllm-paged-attention.md

    ### 문제: KV Cache 메모리 낭비
    - Transformer는 과거 토큰의 Key, Value를 캐시
    - 고정 크기 할당 → 내부 단편화 (실제 사용 < 할당)
    - 예: 최대 2048 토큰 할당, 실제 100 토큰 생성 → 95% 낭비

    ### 해결: PagedAttention
    - OS의 가상 메모리처럼 KV Cache를 페이지 단위로 관리
    - 필요할 때만 페이지 할당 → 메모리 효율 향상
    - 2-4배 처리량 증가

    ### Continuous Batching
    - 기존: 배치 내 가장 긴 시퀀스가 끝날 때까지 대기
    - vLLM: 완료된 시퀀스는 즉시 제거, 새 요청 추가
    - → GPU 유휴 시간 감소

    ### 직접 실험해볼 것
    - vLLM vs HuggingFace Transformers 처리량 비교
    - 배치 크기에 따른 레이턴시 변화
    ```

#### 💻 실습 11: vLLM 기본 사용법

```python
# learning/experiments/exp06_vllm_basics/basic_usage.py

"""
목표: vLLM의 기본 사용법 익히기
"""

from vllm import LLM, SamplingParams

# 1. 모델 로드
llm = LLM(
    model="google/gemma-2-2b-it",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.8,
    max_model_len=2048
)

# 2. 샘플링 파라미터 설정
sampling_params = SamplingParams(
    temperature=0.1,  # 낮을수록 deterministic
    top_p=0.9,
    max_tokens=100
)

# 3. 단일 생성
prompts = ["What is machine learning?"]
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Generated: {output.outputs[0].text}")
    print(f"Tokens: {len(output.outputs[0].token_ids)}")

# 4. 배치 생성 (vLLM의 강점)
batch_prompts = [
    "Explain neural networks",
    "What is deep learning?",
    "Describe transformers"
]

import time
start = time.time()
batch_outputs = llm.generate(batch_prompts, sampling_params)
batch_time = time.time() - start

print(f"\n배치 생성 시간: {batch_time:.2f}초")
print(f"평균 레이턴시: {batch_time / len(batch_prompts):.2f}초")
```

#### 💻 실습 12: vLLM Embedded vs Server 비교

```python
# learning/experiments/exp07_vllm_serving/compare_architectures.py

"""
목표: Embedded와 Server 모드의 레이턴시 차이 측정
"""

import time
import requests
from vllm import LLM, SamplingParams

# 1. Embedded 모드 (FastAPI 앱 내에서 직접 로드)
class EmbeddedVLLM:
    def __init__(self):
        self.llm = LLM(model="google/gemma-2-2b-it")
        self.sampling_params = SamplingParams(temperature=0, max_tokens=50)

    def generate(self, prompt: str) -> str:
        outputs = self.llm.generate([prompt], self.sampling_params)
        return outputs[0].outputs[0].text

# 2. Server 모드 (별도 프로세스, HTTP 통신)
class ServerVLLM:
    def __init__(self, server_url: str = "http://localhost:8000"):
        self.server_url = server_url

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.server_url}/v1/completions",
            json={
                "model": "google/gemma-2-2b-it",
                "prompt": prompt,
                "max_tokens": 50,
                "temperature": 0
            }
        )
        return response.json()["choices"][0]["text"]

# 벤치마크
prompts = [f"Question {i}: What is AI?" for i in range(10)]

print("=== Embedded 모드 ===")
embedded = EmbeddedVLLM()
embedded_times = []

for prompt in prompts:
    start = time.time()
    _ = embedded.generate(prompt)
    latency = time.time() - start
    embedded_times.append(latency)

print(f"평균 레이턴시: {np.mean(embedded_times)*1000:.1f}ms")
print(f"P95 레이턴시: {np.percentile(embedded_times, 95)*1000:.1f}ms")

# Server 모드는 별도 터미널에서 vLLM 서버를 먼저 실행해야 함:
# python -m vllm.entrypoints.openai.api_server --model google/gemma-2-2b-it

print("\n=== Server 모드 ===")
server = ServerVLLM()
server_times = []

for prompt in prompts:
    start = time.time()
    _ = server.generate(prompt)
    latency = time.time() - start
    server_times.append(latency)

print(f"평균 레이턴시: {np.mean(server_times)*1000:.1f}ms")
print(f"P95 레이턴시: {np.percentile(server_times, 95)*1000:.1f}ms")

# 차이 분석
print(f"\n=== 비교 ===")
print(f"Server 오버헤드: {(np.mean(server_times) - np.mean(embedded_times))*1000:.1f}ms")
```

#### ✅ 체크포인트
- [ ] vLLM이 HuggingFace Transformers보다 빠른 이유는? (PagedAttention, Continuous Batching)
- [ ] `gpu_memory_utilization`을 1.0으로 하면 왜 OOM이 발생하는가?
- [ ] Embedded 모드의 장단점은? (지연시간 vs 확장성)

---

### Day 26-28: GPU 프로파일링 및 최적화

#### 📚 학습 목표
- GPU 메트릭 (사용률, 메모리, 전력)의 의미 이해
- 병목 지점을 정확히 찾아내는 방법 학습

#### 📖 필독 자료
- [ ] NVIDIA 문서: "DCGM (Data Center GPU Manager) User Guide"
- [ ] 블로그: "Understanding GPU Utilization"

#### 💻 실습 13: GPU 메트릭 수집 및 분석

```bash
# learning/experiments/exp08_gpu_profiling/collect_metrics.sh

#!/bin/bash

# 1. nvidia-smi로 기본 모니터링
nvidia-smi dmon -s pucvmet -i 0 -o T -f gpu_metrics.csv &
MONITOR_PID=$!

# 2. 부하 생성 (vLLM 서버에 요청)
python generate_load.py

# 3. 모니터링 종료
kill $MONITOR_PID

# 4. 분석
python analyze_metrics.py
```

```python
# learning/experiments/exp08_gpu_profiling/analyze_metrics.py

"""
목표: GPU 메트릭을 보고 병목을 찾아내는 방법 학습
"""

import pandas as pd
import matplotlib.pyplot as plt

# 1. 메트릭 로드
df = pd.read_csv('gpu_metrics.csv', skiprows=1)

# 컬럼 이름 정리
df.columns = df.columns.str.strip()

# 2. 시계열 시각화
fig, axes = plt.subplots(4, 1, figsize=(12, 10))

# GPU 사용률
axes[0].plot(df['pwr'], label='GPU Utilization')
axes[0].set_ylabel('GPU Util (%)')
axes[0].set_ylim(0, 100)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 메모리 사용량
axes[1].plot(df['fb'], label='GPU Memory', color='orange')
axes[1].set_ylabel('Memory (MB)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# 전력 소모
axes[2].plot(df['pwr'], label='Power', color='red')
axes[2].set_ylabel('Power (W)')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

# 온도
axes[3].plot(df['temp'], label='Temperature', color='green')
axes[3].set_ylabel('Temperature (C)')
axes[3].set_xlabel('Time')
axes[3].legend()
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gpu_metrics_timeline.png', dpi=150)

# 3. 병목 분석
print("\n=== GPU 병목 분석 ===")

# GPU 사용률이 100%인 시간
high_util_pct = (df['sm'] == 100).sum() / len(df) * 100
print(f"GPU 100% 사용 시간: {high_util_pct:.1f}%")

if high_util_pct > 80:
    print("→ GPU가 병목입니다. 배치 크기 감소 또는 모델 양자화 고려")
elif high_util_pct < 50:
    print("→ GPU가 충분히 활용되지 않습니다. 배치 크기 증가 고려")

# 메모리 사용률
max_memory = df['fb'].max()
print(f"\n최대 메모리 사용: {max_memory}MB")

if max_memory > 20000:  # 24GB GPU 기준
    print("→ 메모리 부족 위험. gpu_memory_utilization 감소 필요")
```

#### 💻 실습 14: 레이턴시 프로파일링

```python
# learning/experiments/exp09_latency_profiling/profile_pipeline.py

"""
목표: RAG 파이프라인의 각 단계별 시간 측정
"""

import time
from contextlib import contextmanager

@contextmanager
def timer(name: str):
    """시간 측정 헬퍼"""
    start = time.time()
    yield
    elapsed = (time.time() - start) * 1000
    print(f"{name}: {elapsed:.1f}ms")

# RAG 파이프라인 각 단계 프로파일링
def profile_rag_pipeline(query: str):
    """각 단계의 시간 측정"""

    with timer("1. Query Embedding"):
        query_emb = embedding_model.encode([query])

    with timer("2. Vector Search"):
        indices = faiss_index.search(query_emb, k=5)

    with timer("3. BM25 Search"):
        bm25_indices = bm25.search(query, top_k=5)

    with timer("4. RRF Fusion"):
        final_indices = rrf_fusion(indices[0], bm25_indices)

    with timer("5. Reranking"):
        reranked = reranker.rerank(query, retrieved_docs)

    with timer("6. Prompt Construction"):
        prompt = format_prompt(query, reranked)

    with timer("7. LLM Generation"):
        answer = llm.generate([prompt], sampling_params)

    return answer

# 10개 쿼리로 프로파일링
queries = [...]  # 실제 질문들

print("=== RAG 파이프라인 프로파일링 ===\n")
for i, query in enumerate(queries, 1):
    print(f"Query {i}: {query[:50]}...")
    profile_rag_pipeline(query)
    print()

# 병목 지점 시각화
stages = ["Embedding", "Vector Search", "BM25", "Fusion", "Rerank", "Prompt", "LLM"]
times = [12, 50, 80, 5, 150, 2, 280]  # 실제 측정값

plt.figure(figsize=(10, 6))
plt.barh(stages, times)
plt.xlabel('Time (ms)')
plt.title('RAG Pipeline Latency Breakdown')
plt.grid(True, alpha=0.3, axis='x')

for i, (stage, time_ms) in enumerate(zip(stages, times)):
    plt.text(time_ms + 10, i, f'{time_ms}ms', va='center')

plt.tight_layout()
plt.savefig('latency_breakdown.png')
```

#### ✅ 체크포인트
- [ ] GPU 사용률이 낮은데 레이턴시가 높다면? → CPU 병목 (전처리)
- [ ] GPU 메모리가 부족할 때 어떤 증상이 나타나는가? → OOM, 스왑
- [ ] Reranker가 병목이라면 어떻게 최적화하는가? → 배치 처리, 경량 모델

---

## Week 7-8: 모니터링 및 프로덕션 배포

### Day 29-32: Prometheus + Grafana 구축

#### 📚 학습 목표
- Prometheus의 메트릭 수집 원리 이해
- Grafana 대시보드로 실시간 모니터링

#### 📖 필독 자료
- [ ] Prometheus 공식 문서: "Introduction"
- [ ] Grafana 튜토리얼: "Getting Started"

#### 💻 실습 15: FastAPI 메트릭 수집

```python
# src/api/main.py (메트릭 추가)

"""
목표: FastAPI 앱에 Prometheus 메트릭 추가
"""

from fastapi import FastAPI
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app
import time

app = FastAPI()

# 메트릭 정의
REQUEST_COUNT = Counter(
    'rag_requests_total',
    'Total number of RAG requests',
    ['method', 'endpoint', 'status']
)

REQUEST_LATENCY = Histogram(
    'rag_request_duration_seconds',
    'RAG request latency',
    ['endpoint'],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

GPU_MEMORY = Gauge(
    'rag_gpu_memory_used_bytes',
    'GPU memory used by vLLM'
)

@app.post("/chat")
async def chat(question: str):
    start_time = time.time()

    try:
        # RAG 파이프라인 실행
        answer = rag_pipeline(question)

        REQUEST_COUNT.labels(method='POST', endpoint='/chat', status='success').inc()
        return {"answer": answer}

    except Exception as e:
        REQUEST_COUNT.labels(method='POST', endpoint='/chat', status='error').inc()
        raise

    finally:
        latency = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint='/chat').observe(latency)

# Prometheus 메트릭 엔드포인트
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# GPU 메모리 주기적 업데이트
@app.on_event("startup")
async def start_gpu_monitoring():
    import asyncio

    async def update_gpu_metrics():
        while True:
            # nvidia-smi로 메모리 사용량 확인
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True
            )
            memory_mb = float(result.stdout.strip())
            GPU_MEMORY.set(memory_mb * 1024 * 1024)  # MB → bytes

            await asyncio.sleep(5)  # 5초마다 업데이트

    asyncio.create_task(update_gpu_metrics())
```

#### 💻 실습 16: Grafana 대시보드 구축

```yaml
# monitoring/prometheus.yml

global:
  scrape_interval: 15s

scrape_configs:
  # FastAPI 메트릭
  - job_name: 'rag-api'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'

  # GPU 메트릭 (DCGM Exporter)
  - job_name: 'dcgm'
    static_configs:
      - targets: ['localhost:9400']
```

```json
// monitoring/grafana/dashboards/rag-system.json

{
  "title": "RAG System Dashboard",
  "panels": [
    {
      "title": "Request Rate",
      "targets": [{
        "expr": "rate(rag_requests_total[1m])"
      }]
    },
    {
      "title": "P95 Latency",
      "targets": [{
        "expr": "histogram_quantile(0.95, rate(rag_request_duration_seconds_bucket[5m]))"
      }]
    },
    {
      "title": "GPU Utilization",
      "targets": [{
        "expr": "DCGM_FI_DEV_GPU_UTIL"
      }]
    },
    {
      "title": "GPU Memory",
      "targets": [{
        "expr": "rag_gpu_memory_used_bytes / (24 * 1024^3) * 100"
      }]
    }
  ]
}
```

#### ✅ 체크포인트
- [ ] Prometheus의 Pull vs Push 모델 차이는?
- [ ] Histogram과 Counter의 차이는?
- [ ] 알람은 어떻게 설정하는가? (Alertmanager)

---

### Day 33-35: 부하 테스트 및 최적화

#### 💻 실습 17: Locust 부하 테스트

```python
# monitoring/load_test/locustfile.py

"""
목표: 시스템의 한계치와 병목 지점 파악
"""

from locust import HttpUser, task, between
import random

class RAGUser(HttpUser):
    wait_time = between(1, 3)

    questions = [
        "RAG란 무엇인가?",
        "vLLM의 장점은?",
        # ... 더 많은 질문
    ]

    @task
    def chat(self):
        question = random.choice(self.questions)

        with self.client.post(
            "/chat",
            json={"question": question},
            catch_response=True
        ) as response:
            if response.elapsed.total_seconds() > 5:
                response.failure("레이턴시 > 5초")

# 실행:
# locust -f locustfile.py --host http://localhost:8000 --users 50 --spawn-rate 5
```

#### 📊 실습 18: 병목 재현 및 해결

```markdown
## docs/debugging-stories.md

### 문제 1: RPS 20에서 레이턴시 급증

#### 현상
- RPS 15까지: P95 레이턴시 300ms
- RPS 20: P95 레이턴시 3000ms

#### 디버깅 과정
1. Grafana 대시보드 확인
   - GPU 사용률 100% 도달
   - GPU 메모리 안정적

2. vLLM 로그 확인
   ```
   WARNING: Request queue length: 45
   ```
   → GPU가 포화되어 요청이 큐에 대기

3. 원인: `max_num_seqs` 부족

#### 해결
- `max_num_seqs` 256 → 512로 증가
- 결과: RPS 28까지 P95 < 500ms 유지

#### 교훈
- GPU 사용률 100% = 병목
- 큐 길이 모니터링 필요
```

---

## Week 8: 종합 및 실전 적용

### Day 36-40: 실전 프로젝트

#### 🎯 최종 프로젝트: 실제 문서로 RAG 시스템 구축

```markdown
## 프로젝트 시나리오

회사에서 "계약서 검토 시스템"을 만들어 달라는 요청이 왔다.

### 요구사항
1. 50개의 계약서 PDF에서 정보 추출
2. "계약 종료일은?", "위약금은 얼마?" 같은 질문에 답변
3. 응답 시간 < 1초
4. 틀린 답변 < 5%

### 제약사항
- GPU: RTX 4090 1대
- 예산: OpenAI API 사용 불가
- 기간: 1주일
```

#### 📋 작업 계획

```markdown
## Day 1: 데이터 분석 및 파싱 전략
- [ ] 50개 계약서 샘플링 (10개)
- [ ] 문서 특성 파악:
  - 스캔 PDF 비율: ?
  - 테이블 포함 비율: ?
  - 평균 페이지 수: ?
- [ ] 파싱 방법 결정 (Marker + OCR)
- [ ] 파싱 품질 검증 (수동 체크)

## Day 2: 평가 데이터셋 구축
- [ ] 20개 질문-답변 쌍 작성
  - Factoid: 10개
  - Numerical: 5개
  - Reasoning: 5개
- [ ] Ground truth 검증 (다른 사람에게 확인)

## Day 3-4: RAG 파이프라인 구현
- [ ] 문서 파싱 및 청킹
- [ ] Hybrid retrieval 구현 (FAISS + BM25)
- [ ] vLLM embedded 서빙
- [ ] 베이스라인 평가 (정확도, 레이턴시)

## Day 5: 최적화
- [ ] 청킹 전략 조정
- [ ] Retrieval top-k 튜닝
- [ ] Prompt 개선
- [ ] 재평가

## Day 6: 모니터링 구축
- [ ] Grafana 대시보드
- [ ] 부하 테스트
- [ ] 병목 최적화

## Day 7: 문서화 및 발표 준비
- [ ] README 작성
- [ ] 시연 준비
- [ ] 한계점 정리
```

#### ✅ 최종 체크리스트

```markdown
## 기술 역량
- [ ] RAG의 각 컴포넌트를 밑바닥부터 구현할 수 있는가?
- [ ] BM25, FAISS의 내부 동작을 설명할 수 있는가?
- [ ] vLLM의 PagedAttention 원리를 이해하고 있는가?
- [ ] GPU 메트릭을 보고 병목을 찾아낼 수 있는가?

## 실무 역량
- [ ] 새로운 문서 유형에 빠르게 적응할 수 있는가?
- [ ] 검색 정확도 문제를 체계적으로 디버깅할 수 있는가?
- [ ] 레이턴시 목표를 달성하기 위해 최적화할 수 있는가?
- [ ] 시스템을 모니터링하고 문제를 조기에 발견할 수 있는가?

## 문서화 및 커뮤니케이션
- [ ] 학습 과정을 정리하여 다른 사람에게 설명할 수 있는가?
- [ ] 실패 사례와 교훈을 문서화했는가?
- [ ] 기술적 트레이드오프를 명확히 설명할 수 있는가?
```

---

## 학습 자료 모음

### 필독 논문 (우선순위순)
1. RAG (Lewis et al., 2020) - 기초
2. Sentence-BERT (Reimers et al., 2019) - 임베딩
3. BM25 (Robertson & Zaragoza, 2009) - Sparse retrieval
4. vLLM (Kwon et al., 2023) - LLM serving
5. LayoutLM (Xu et al., 2020) - 문서 파싱

### 유용한 블로그
- Pinecone: RAG 시리즈
- LangChain 공식 문서
- Hugging Face: Transformers 튜토리얼

### 실습 도구
- Google Colab (GPU 무료)
- Weights & Biases (실험 추적)
- GitHub Copilot (코딩 도우미)

---

## 8주 후 당신의 모습

### 기술 인터뷰에서
```
면접관: "RAG 시스템에서 검색 정확도를 어떻게 향상시킬 수 있나요?"

당신: "제 경험상 세 가지 접근이 효과적이었습니다.

첫째, 청킹 전략입니다. 고정 크기(512토큰)보다 Semantic Chunking을
사용했을 때 Context Recall이 0.65에서 0.82로 향상되었습니다.
단, 청킹 시간이 5배 증가하는 트레이드오프가 있었습니다.

둘째, Hybrid Retrieval입니다. Dense(FAISS)만 사용했을 때보다
BM25를 RRF로 결합하니 전문 용어 검색이 크게 개선되었습니다.
특히 "계약 종료일"처럼 정확한 단어 매칭이 필요한 경우에 효과적이었습니다.

셋째, Reranking입니다. BGE-ReRanker를 추가하니 Multihop 질문의
정확도가 10% 향상되었습니다. 단, 레이턴시가 150ms 증가했고,
이는 배치 처리로 50ms까지 줄일 수 있었습니다.

실제로 제가 구현한 시스템에서는..."
```

### 실무에서
- 새로운 문서 유형(의료 기록, 법률 문서)에 2일 안에 적응
- 레이턴시 문제를 Grafana 보고 5분 만에 원인 파악
- 팀원에게 "왜 이 방법을 선택했는지" 데이터로 설명

### GitHub 프로필
```
PaperGlass/
├── 20+ 실험 노트북 (학습 과정)
├── 5+ 직접 구현한 알고리즘 (BM25, IVF, RRF...)
├── 1개의 Production-ready 시스템
└── 상세한 문서 (한계점과 교훈 포함)

Stars: 100+ (커뮤니티 인정)
```

---

**이제 시작하세요!**

Day 1부터 차근차근 따라가면, 8주 후에는 "진짜 RAG 개발자"가 되어 있을 것입니다.

**기억하세요**:
- 논문을 읽되, 반드시 코드로 구현하세요
- 실패를 두려워하지 말고, 기록하세요
- 측정하고, 비교하고, 이해하세요
- 완벽함보다 꾸준함이 중요합니다

**Happy Learning! 🚀**
