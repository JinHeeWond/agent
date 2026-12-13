"""LLM·검색 클라이언트. 처음 쓰일 때 만들어서, API 키 없이도 모듈을 import하고 테스트할 수 있게 한다."""

import os
from functools import lru_cache

from . import config


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name}가 설정되지 않았습니다. .env 또는 환경변수를 확인하세요.")
    return value


@lru_cache(maxsize=1)
def get_model():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, google_api_key=_require("GOOGLE_API_KEY"))


@lru_cache(maxsize=1)
def get_json_model():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        response_mime_type="application/json",
        google_api_key=_require("GOOGLE_API_KEY"),
    )


@lru_cache(maxsize=1)
def get_tavily():
    from tavily import TavilyClient

    return TavilyClient(api_key=_require("TAVILY_API_KEY"))
