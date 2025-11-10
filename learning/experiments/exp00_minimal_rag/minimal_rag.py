"""
목표 : 라이브러리 최소화하고 RAG의 핵심만 구현
- 문서를 벡터로 변환
- 쿼리와 유사한 문서 찾기
- LLM에 문서 + 쿼리 전달
"""


import numpy as np
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

"""
질문: load_dotenv()는 왜 필요할까요? 
.env 파일에서 환경변수를 읽어오기 위해.
API 키를 코드에 직접 쓰면 보안 위험!
"""


documents = [
    "파리는 프랑스의 수도입니다",
    "도쿄는 일본의 수도입니다",
    "서울은 한국의 수도입니다"
]

#임베딩 함수
def embed(text: str) -> np.ndarray:
    """텍스트를 임베딩 모델을 사용하여 벡터로 변환"""
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=text
    )
    return np.array(response.data[0].embedding)


"""
문서 임베딩
"""
print("문서 임베딩...")
doc_embeddings = [embed(doc)]