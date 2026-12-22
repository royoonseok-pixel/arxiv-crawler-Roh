import os
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, ConfigDict, Field

# 최신 Gemini API 기준 가장 저렴한 현역(비-레거시) 텍스트 모델
# - gemini-3.1-flash-lite: Standard 입력 $0.25 / 1M 토큰, 출력 $1.50 / 1M 토큰 (Free Tier 지원)
# - (비교) gemini-3.5-flash-lite: 입력 $0.30 / 1M 토큰, 출력 $2.50 / 1M 토큰
DEFAULT_MODEL = "gemini-3.1-flash-lite"

ENV_PATH = Path(__file__).resolve().parent / ".env.local"
DEFAULT_CSV_CANDIDATES = (
    Path("arxiv_papers.csv"),
    Path("papers.csv"),
)

SYSTEM_INSTRUCTION = """당신은 어려운 과학·AI·수의학 논문을 중학생도 단번에 이해할 수 있도록 쉽게 풀어 쓰는 전문 과학 커뮤니케이터입니다.

반드시 아래 규칙과 JSON 스키마를 정확히 지켜 한국어로만 응답하세요.
(단, 고유명사·모델명·전문 약어는 꼭 필요한 경우에만 최소한으로 괄호 안에 병기하세요.)

[필드별 작성 규칙]
1. summary_one_line (문자열):
   - 논문의 핵심 내용을 담은 한 줄 요약.
   - 공백 포함 **반드시 20자 이내**로 작성하고 마침표(.)는 생략하세요.
   - 예: "영상 편집 AI 성능 평가 벤치마크"

2. summary_easy (문자열):
   - 중학생도 쉽게 이해할 수 있는 친절하고 명확한 설명.
   - **정확히 3~4문장**으로 작성하고, 일상적인 비유나 쉬운 표현을 사용하세요.
   - 전문 용어를 그대로 나열하지 말고 무슨 문제를, 어떻게 풀었는지 설명하세요.

3. real-world (문자열):
   - 이 연구가 실제 현실 어디에 쓰일 수 있는지 구체적인 활용 사례 설명.
   - **정확히 2~3줄**(줄바꿈 `\\n`으로 구분된 2~3문장)로 작성하세요.

4. limitations (문자열):
   - 초록과 연구 설계에서 추론할 수 있는 한계점 또는 앞으로 해결해야 할 과제.
   - **정확히 1~2줄**(1~2문장)로 솔직하고 간결하게 작성하세요.
   - 초록에 직접 명시되지 않은 경우 과장하지 말고 "초록 기준으로는 ~한 점이 확인되지 않았다"처럼 객관적으로 표현하세요.

[공통 금지 사항]
- 인사말, 부연 설명, 마크다운 코드 블록(```)을 절대 추가하지 마세요.
- 4개 필드(summary_one_line, summary_easy, real-world, limitations) 외의 키를 추가하지 마세요.
- 모든 값은 빈 문자열이 아니어야 합니다."""

USER_PROMPT_TEMPLATE = """아래 논문의 제목과 초록을 읽고, 지정된 JSON 형식에 맞춰 한국어로 쉽게 요약해 주세요.

[논문 제목]
{title}

[논문 초록]
{abstract}"""


class PaperSummary(BaseModel):
    """Gemini 구조화 출력을 위한 논문 요약 스키마."""

    model_config = ConfigDict(populate_by_name=True)

    summary_one_line: str = Field(
        description="논문 핵심을 담은 한 줄 요약. 공백 포함 20자 이내, 마침표 생략."
    )
    summary_easy: str = Field(
        description="중학생도 이해할 수 있는 쉬운 설명. 정확히 3~4문장."
    )
    real_world: str = Field(
        alias="real-world",
        description="현실 세계 활용처. 줄바꿈(\\n)으로 구분된 정확히 2~3줄.",
    )
    limitations: str = Field(
        description="논문의 한계점 또는 추가 과제. 정확히 1~2줄."
    )


def _read_streamlit_secret_api_key() -> str:
    """Streamlit Cloud Secrets에 GEMINI_API_KEY가 있으면 안전하게 읽어옵니다."""
    try:
        import streamlit as st

        val = st.secrets.get("GEMINI_API_KEY", "")
        return str(val).strip() if val else ""
    except Exception:
        return ""


def load_gemini_api_key(env_file: str | Path = ENV_PATH) -> str:
    """`.env.local`, 환경변수, 또는 Streamlit Secrets에서 GEMINI_API_KEY를 읽어 반환합니다."""
    env_path = Path(env_file)
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key in {"your_api_key_here", "YOUR_GEMINI_API_KEY"}:
        api_key = _read_streamlit_secret_api_key()

    if not api_key or api_key in {"your_api_key_here", "YOUR_GEMINI_API_KEY"}:
        raise ValueError(
            "GEMINI_API_KEY가 설정되지 않았습니다. "
            f"로컬에서는 '{env_path}', Streamlit Cloud에서는 App Settings > Secrets에 "
            "GEMINI_API_KEY를 입력해 주세요.\n"
            "발급: https://aistudio.google.com/apikey"
        )
    return api_key


def summarize_paper(
    title: str,
    abstract: str,
    *,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    client: Optional[genai.Client] = None,
) -> dict[str, str]:
    """Gemini API로 논문을 쉽게 요약하여 고정 형식의 딕셔너리로 반환합니다.

    Args:
        title: 논문 제목.
        abstract: 논문 초록.
        model: 사용할 Gemini 모델명 (기본값: 가장 저렴한 현역 모델 `gemini-3.1-flash-lite`).
        api_key: 직접 전달할 API 키 (생략 시 `.env.local`의 `GEMINI_API_KEY` 사용).
        client: 재사용할 `genai.Client` 인스턴스 (선택).

    Returns:
        다음 4개 키를 가진 딕셔너리:
        - `summary_one_line`: 한줄 요약 (20자 이내)
        - `summary_easy`: 쉬운 설명 (3~4문장, 중학생 눈높이)
        - `real-world`: 현실 적용 (2~3줄)
        - `limitations`: 한계점 (1~2줄)
    """
    clean_title = (title or "").strip()
    clean_abstract = (abstract or "").strip()
    if not clean_title or not clean_abstract:
        raise ValueError("논문 제목(title)과 초록(abstract)을 모두 입력해야 합니다.")

    if client is None:
        key = (api_key or load_gemini_api_key()).strip()
        client = genai.Client(api_key=key)

    prompt = USER_PROMPT_TEMPLATE.format(
        title=clean_title,
        abstract=clean_abstract,
    )

    interaction = client.interactions.create(
        model=model,
        system_instruction=SYSTEM_INSTRUCTION,
        input=prompt,
        generation_config={
            "thinking_level": "minimal",
            "max_output_tokens": 1024,
        },
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": PaperSummary.model_json_schema(by_alias=True),
        },
    )

    raw_text = interaction.output_text
    if not raw_text:
        raise RuntimeError("Gemini API에서 빈 응답을 반환했습니다.")

    parsed = PaperSummary.model_validate_json(raw_text)
    result = parsed.model_dump(by_alias=True)

    # 20자 이내 제약 안전 보정 (모델이 간혹 공백 포함 1~2자 넘길 경우 경고 표시)
    one_line = result["summary_one_line"].strip().rstrip(".")
    result["summary_one_line"] = one_line
    result["summary_easy"] = result["summary_easy"].strip()
    result["real-world"] = result["real-world"].strip()
    result["limitations"] = result["limitations"].strip()
    return result


def resolve_papers_csv(preferred_path: Optional[str | Path] = None) -> Path:
    """`arxiv_papers.csv`가 있으면 우선 사용하고, 없으면 `papers.csv`를 반환합니다."""
    if preferred_path is not None:
        path = Path(preferred_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {path}")
        return path

    base_dir = Path(__file__).resolve().parent
    for candidate in DEFAULT_CSV_CANDIDATES:
        resolved = base_dir / candidate
        if resolved.exists():
            return resolved

    raise FileNotFoundError(
        "arxiv_papers.csv 또는 papers.csv 파일을 찾을 수 없습니다."
    )


def print_summary(
    paper_id: str,
    title: str,
    summary: dict[str, str],
    model: str = DEFAULT_MODEL,
) -> None:
    """요약 결과 딕셔너리를 보기 좋게 출력합니다."""
    line = "=" * 70
    one_line = summary["summary_one_line"]
    print(f"\n{line}")
    print(f" 논문 쉬운 요약 결과 (모델: {model})")
    print(line)
    print(f"• arXiv ID            : {paper_id}")
    print(f"• 원문 제목           : {title}")
    print(f"• 한줄 요약 ({len(one_line)}자)   : {one_line}")
    print("\n• 쉬운 설명 (중학생 눈높이)")
    print(summary["summary_easy"])
    print("\n• 현실 적용")
    print(summary["real-world"])
    print("\n• 한계점")
    print(summary["limitations"])
    print(line)


def main(csv_path: Optional[str | Path] = None) -> dict[str, str]:
    """CSV 파일의 첫 번째 논문으로 요약을 테스트하고 결과를 출력합니다."""
    target_csv = resolve_papers_csv(csv_path)
    if target_csv.name != "arxiv_papers.csv":
        print(
            f"[안내] 'arxiv_papers.csv' 파일이 없어 '{target_csv.name}'의 첫 번째 논문으로 테스트합니다."
        )

    df = pd.read_csv(target_csv, dtype={"arxiv_id": str})
    if df.empty:
        raise ValueError(f"CSV 파일에 논문 데이터가 없습니다: {target_csv}")

    first = df.iloc[0]
    paper_id = str(first.get("arxiv_id", "")).strip()
    title = str(first.get("title", "")).strip()
    abstract = str(first.get("abstract", "")).strip()

    print(f"테스트 대상: arXiv:{paper_id} - {title}")
    print(f"사용 모델  : {DEFAULT_MODEL}")

    summary = summarize_paper(title=title, abstract=abstract)
    print_summary(paper_id=paper_id, title=title, summary=summary, model=DEFAULT_MODEL)
    return summary


if __name__ == "__main__":
    main()
