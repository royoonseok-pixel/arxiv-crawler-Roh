import time
from pathlib import Path

import pandas as pd
from google import genai

from summarize_paper import (
    DEFAULT_MODEL,
    load_gemini_api_key,
    summarize_paper,
)

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "papers.csv"
OUTPUT_CSV = BASE_DIR / "papers_with_summary.csv"
SUMMARY_COLUMNS = [
    "summary_one_line",
    "summary_easy",
    "real_world",
    "limitations",
]
DEFAULT_DELAY_SECONDS = 2.0
MAX_RETRIES = 3


def _format_duration(seconds: float) -> str:
    """초 단위 시간을 한국어 '분 초' 문자열로 변환합니다."""
    total_sec = max(0, int(round(seconds)))
    minutes, secs = divmod(total_sec, 60)
    if minutes > 0:
        return f"{minutes}분 {secs}초"
    return f"{secs}초"


def _is_filled(value: object) -> bool:
    """결측치가 아니고 공백을 제외한 텍스트가 존재하는지 확인합니다."""
    if value is None or pd.isna(value):
        return False
    return bool(str(value).strip())


def _summarize_with_retry(
    title: str,
    abstract: str,
    client: genai.Client,
    model: str = DEFAULT_MODEL,
    max_retries: int = MAX_RETRIES,
) -> dict[str, str]:
    """API 일시 오류나 제한(429 등)에 대비해 재시도하며 논문 요약을 생성합니다."""
    for attempt in range(1, max_retries + 1):
        try:
            return summarize_paper(
                title=title,
                abstract=abstract,
                model=model,
                client=client,
            )
        except Exception as exc:
            if attempt >= max_retries:
                raise
            wait_sec = 4.0 * attempt
            print(
                f"    [재시도 {attempt}/{max_retries - 1}] 오류 발생: {exc} "
                f"-> {wait_sec:g}초 후 다시 시도합니다..."
            )
            time.sleep(wait_sec)
    raise RuntimeError("요약 재시도 횟수를 초과했습니다.")


def process_all_papers(
    input_csv: str | Path = INPUT_CSV,
    output_csv: str | Path = OUTPUT_CSV,
    model: str = DEFAULT_MODEL,
    delay: float = DEFAULT_DELAY_SECONDS,
    resume: bool = True,
) -> pd.DataFrame:
    """papers.csv의 모든 논문에 Gemini 한국어 쉬운 요약을 추가해 CSV로 저장합니다."""
    input_path = Path(input_csv)
    output_path = Path(output_csv)

    if not input_path.exists():
        raise FileNotFoundError(f"입력 CSV 파일을 찾을 수 없습니다: {input_path}")

    # 1. papers.csv 읽기
    df = pd.read_csv(input_path, dtype={"arxiv_id": str})
    df["arxiv_id"] = df["arxiv_id"].astype(str).str.strip()

    for col in SUMMARY_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        else:
            df[col] = df[col].fillna("").astype(str)

    # 기존 출력 파일에 이미 요약된 논문이 있으면 재사용 (resume=True)
    reused_count = 0
    if resume and output_path.exists() and output_path.stat().st_size > 0:
        prev_df = pd.read_csv(output_path, dtype={"arxiv_id": str})
        if "arxiv_id" in prev_df.columns and all(c in prev_df.columns for c in SUMMARY_COLUMNS):
            prev_df["arxiv_id"] = prev_df["arxiv_id"].astype(str).str.strip()
            prev_map = {
                row["arxiv_id"]: {col: str(row[col]) for col in SUMMARY_COLUMNS}
                for _, row in prev_df.iterrows()
                if all(_is_filled(row[col]) for col in SUMMARY_COLUMNS)
            }
            for idx, row in df.iterrows():
                aid = row["arxiv_id"]
                if aid in prev_map and not all(_is_filled(row[col]) for col in SUMMARY_COLUMNS):
                    for col in SUMMARY_COLUMNS:
                        df.at[idx, col] = prev_map[aid][col]
                    reused_count += 1

    target_indices = [
        idx
        for idx, row in df.iterrows()
        if not all(_is_filled(row[col]) for col in SUMMARY_COLUMNS)
    ]
    total_papers = len(df)
    total_targets = len(target_indices)

    print(f"입력 파일: {input_path.name} (총 {total_papers}편)")
    if reused_count > 0:
        print(f"기존 '{output_path.name}'에서 요약 완료된 {reused_count}편을 불러왔습니다.")
    print(f"요약 생성 대상: {total_targets}편 (모델: {model}, 요청 간 대기: {delay:g}초)")

    if total_targets == 0:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"\n모든 논문이 이미 요약되어 있습니다 -> {output_path.resolve()}")
        return df

    # 2. 각 논문마다 Gemini로 요약 생성
    api_key = load_gemini_api_key()
    client = genai.Client(api_key=api_key)

    success_count = 0
    error_count = 0
    start_time = time.monotonic()
    est_call_overhead = 1.5

    for step, idx in enumerate(target_indices, start=1):
        row = df.loc[idx]
        arxiv_id = str(row["arxiv_id"]).strip()
        topic = str(row.get("topic", "")).strip()
        title = str(row.get("title", "")).strip()
        abstract = str(row.get("abstract", "")).strip()

        remaining_incl_current = total_targets - step + 1
        if step == 1:
            eta_sec = remaining_incl_current * (delay + est_call_overhead)
        else:
            avg_step = (time.monotonic() - start_time) / (step - 1)
            eta_sec = remaining_incl_current * avg_step

        topic_label = f"({topic}) " if topic else ""
        print(
            f"[{step}/{total_targets}] {topic_label}arXiv:{arxiv_id} | "
            f"남은 시간: 약 {_format_duration(eta_sec)} | 요약 중..."
        )

        # 3. 새 컬럼 추가 (summary_one_line, summary_easy, real_world, limitations)
        try:
            summary = _summarize_with_retry(
                title=title,
                abstract=abstract,
                client=client,
                model=model,
            )
            df.at[idx, "summary_one_line"] = summary["summary_one_line"]
            df.at[idx, "summary_easy"] = summary["summary_easy"]
            df.at[idx, "real_world"] = summary["real-world"]
            df.at[idx, "limitations"] = summary["limitations"]
            success_count += 1
            print(f"  -> 완료: {summary['summary_one_line']}")
        except Exception as exc:
            error_count += 1
            print(f"  -> [오류] arXiv:{arxiv_id} 요약 실패: {exc}")

        # 중간 저장 (실행 중단 시에도 완료분 보존)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

        # 4. 2초 대기 (API 제한 고려)
        if step < total_targets and delay > 0:
            time.sleep(delay)

    # 6. papers_with_summary.csv 최종 저장
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    elapsed = time.monotonic() - start_time
    print(
        f"\n작업 완료! 소요 시간: {_format_duration(elapsed)} | "
        f"신규 성공: {success_count}편, 실패: {error_count}편, "
        f"기존 재사용: {reused_count}편 | 총 {len(df)}편"
    )
    print(f"저장 경로: {output_path.resolve()}")
    return df


if __name__ == "__main__":
    process_all_papers()
