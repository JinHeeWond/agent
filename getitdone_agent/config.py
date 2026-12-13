"""설정값. 모든 값은 환경변수(.env)로 덮어쓸 수 있다."""

import os

from dotenv import load_dotenv

load_dotenv()

# === 모델 ===
# gemini-1.5-flash는 2025-09에 서비스 종료되어, 최신 Flash를 가리키는 별칭을 기본값으로 둔다.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

# === 컨텍스트 윈도우/서머리 예산 ===
CONTEXT_BUDGET_TOKENS = 8000   # 프롬프트에 실을 '최근 대화' 토큰 예산
SUMMARIZE_AT_TOKENS = 12000    # 이 이상 커지면 오래된 구간을 요약해 memory_summary에 축약
SUMMARY_MAX_TOKENS = 600       # 러닝 서머리 길이 목표(LLM에 요청)

# === 입출력 언어 ===
RESEARCH_LANG_MODE = os.getenv("RESEARCH_LANG_MODE", "both")  # "en" | "ko" | "both"
OUTPUT_LANG = os.getenv("OUTPUT_LANG", "en")                  # "en" | "ko"

# === 루프 상한 ===
MAX_CLARIFICATIONS = 2    # 명확화 질문 최대 횟수
MAX_REFLECTIONS = 2       # 리플렉션 최대 횟수
MAX_ROUTER_LOOPS = 20     # 한 턴 안에서 router가 호출될 수 있는 최대 횟수 (무한 루프 안전망)

# === 검색 ===
SEARCH_MAX_RESULTS = 3    # Tavily 호출당 결과 수
MERGED_TOP_K = 8          # 병합·중복 제거 후 생성 단계에 넘길 결과 수
TITLE_DUP_THRESHOLD = 0.9 # 제목 유사도가 이 이상이면 중복으로 본다
