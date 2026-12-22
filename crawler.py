from collections import Counter
import logging
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag

DEFAULT_URL = "https://arxiv.org/list/cs.AI/recent"
ARXIV_SEARCH_URL = "https://arxiv.org/search/"
ARXIV_ABS_BASE_URL = "https://arxiv.org/abs"
ARXIV_PDF_BASE_URL = "https://arxiv.org/pdf"
ARXIV_ID_PATTERN = re.compile(r"arXiv:(\d{4}\.\d{4,5})")
DEFAULT_DELAY_SECONDS = 15.0
DEFAULT_LOG_FILE = "crawler.log"

HEADERS = {
    "User-Agent": "Educational Crawler (contact: test@email.com)",
}

PAPER_COLUMNS = [
    "topic",
    "arxiv_id",
    "title",
    "authors",
    "abstract",
    "submitted_date",
    "categories",
    "pdf_url",
    "url",
]

AUTHOR_SUFFIXES = {"jr.", "sr.", "ii", "iii", "iv"}

STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "these", "those",
    "into", "through", "over", "under", "between", "within", "without",
    "about", "across", "among", "during", "before", "after", "above", "below",
    "are", "was", "were", "been", "being", "have", "has", "had", "having",
    "does", "did", "will", "would", "could", "should", "may", "might", "must",
    "can", "cannot", "also", "such", "more", "most", "other", "some", "only",
    "than", "then", "both", "each", "which", "where", "when", "while", "whose",
    "whom", "what", "who", "how", "why", "their", "there", "they", "them",
    "ours", "our", "its", "his", "her", "your", "not", "nor", "but", "yet",
    "via", "using", "used", "use", "uses", "based", "show", "shows", "shown",
    "paper", "study", "studies", "propose", "proposed", "present", "presents",
    "approach", "approaches", "method", "methods", "result", "results",
    "however", "therefore", "thus", "hence", "moreover", "furthermore",
    "first", "second", "third", "one", "two", "three", "four", "five",
    "new", "novel", "well", "high", "low", "large", "small", "many", "much",
    "into", "onto", "upon", "out", "off", "per", "all", "any", "every",
    "existing", "different", "various", "several", "specific", "general",
    "provide", "provides", "including", "include", "includes", "across",
    "towards", "toward", "against", "whether", "either", "neither", "even",
    "still", "often", "here", "work", "works", "enable", "enables", "allow",
    "allows", "achieve", "achieves", "demonstrate", "demonstrates", "evaluate",
    "evaluated", "address", "addresses", "introduce", "introduces", "remain",
    "remains", "despite", "although", "though", "because", "since", "due",
}


class PaperParsingError(ValueError):
    """논문 HTML 페이지에서 필수 정보를 파싱하지 못했을 때 발생하는 예외."""


def get_crawler_logger(log_file: str | Path = DEFAULT_LOG_FILE) -> logging.Logger:
    """논문 크롤링 시각과 결과를 파일에 기록하는 로거를 설정해 반환합니다."""
    log_path = Path(log_file).resolve()
    logger_name = f"arxiv_crawler.{log_path}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def _normalize_arxiv_id(raw_value: str) -> str:
    """URL, 'arXiv:2301.00001', '2301.00001' 형태를 모두 순수 arXiv ID로 정규화합니다."""
    value = str(raw_value).strip()
    if "arxiv.org/" in value:
        value = urlparse(value).path.rstrip("/").split("/")[-1]
    return value.removeprefix("arXiv:").removeprefix("arxiv:").strip()


def _format_duration(seconds: float) -> str:
    """초 단위 시간을 읽기 쉬운 한국어 시간 문자열로 변환합니다."""
    total_sec = max(0, int(round(seconds)))
    minutes, secs = divmod(total_sec, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours}시간 {minutes}분 {secs}초"
    if minutes > 0:
        return f"{minutes}분 {secs}초"
    return f"{secs}초"


def _extract_ids_from_elements(
    elements: list,
    include_prefix: bool = False,
    max_results: int | None = None,
) -> list[str]:
    """HTML 요소들의 텍스트에서 'arXiv:2301.00001' 패턴을 찾아 ID 리스트를 반환합니다."""
    arxiv_ids: list[str] = []
    seen: set[str] = set()

    for elem in elements:
        text = elem.get_text(" ", strip=True)
        match = ARXIV_ID_PATTERN.search(text)
        if match:
            arxiv_id = match.group(0) if include_prefix else match.group(1)
            if arxiv_id not in seen:
                seen.add(arxiv_id)
                arxiv_ids.append(arxiv_id)
                if max_results is not None and len(arxiv_ids) >= max_results:
                    break

    return arxiv_ids


def get_arxiv_ids(
    url: str = DEFAULT_URL,
    include_prefix: bool = False,
    max_results: int | None = None,
) -> list[str]:
    """arXiv 카테고리 목록 페이지(<dt> 태그)에서 최신 논문 arXiv ID 리스트를 수집합니다."""
    response = requests.get(url, headers=HEADERS, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "lxml")
    elements = soup.find_all("dt") or soup.select("li.arxiv-result p.list-title")
    return _extract_ids_from_elements(
        elements,
        include_prefix=include_prefix,
        max_results=max_results,
    )


def get_veterinary_arxiv_ids(
    query: str = "veterinary",
    max_results: int = 50,
    include_prefix: bool = False,
) -> list[str]:
    """arXiv 검색 페이지에서 수의학(기본 키워드: 'veterinary') 관련 최신 논문 arXiv ID를 수집합니다."""
    valid_sizes = (25, 50, 100, 200)
    page_size = next((s for s in valid_sizes if s >= max_results), 200)

    params = {
        "query": query,
        "searchtype": "all",
        "order": "-announced_date_first",
        "size": page_size,
    }
    response = requests.get(
        ARXIV_SEARCH_URL,
        params=params,
        headers=HEADERS,
        timeout=15,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "lxml")
    elements = soup.select("li.arxiv-result p.list-title")
    return _extract_ids_from_elements(
        elements,
        include_prefix=include_prefix,
        max_results=max_results,
    )


def get_all_arxiv_ids(
    max_results_per_topic: int | None = None,
    include_prefix: bool = False,
) -> dict[str, list[str]]:
    """AI(cs.AI)와 수의학(veterinary) 최신 논문의 arXiv ID를 분야별로 수집해 반환합니다."""
    vet_limit = max_results_per_topic if max_results_per_topic is not None else 50
    return {
        "AI": get_arxiv_ids(
            DEFAULT_URL,
            include_prefix=include_prefix,
            max_results=max_results_per_topic,
        ),
        "수의학": get_veterinary_arxiv_ids(
            query="veterinary",
            max_results=vet_limit,
            include_prefix=include_prefix,
        ),
    }


def _clean_element_text(element: Tag | None, prefix_to_strip: str = "") -> str:
    """descriptor 태그('Title:', 'Abstract:')를 제거하고 공백을 정리한 텍스트를 반환합니다."""
    if element is None:
        return ""
    for desc in element.select("span.descriptor"):
        desc.decompose()
    text = re.sub(r"\s+", " ", element.get_text(" ", strip=True)).strip()
    if prefix_to_strip and text.startswith(prefix_to_strip):
        text = text[len(prefix_to_strip) :].strip()
    return text


def parse_paper_html(html: str, arxiv_id: str) -> dict[str, str]:
    """논문 상세 페이지 HTML 문자열에서 핵심 7개 정보를 파싱해 반환합니다."""
    try:
        soup = BeautifulSoup(html, "lxml")

        title_tag = soup.select_one("h1.title")
        abstract_tag = soup.select_one("blockquote.abstract")
        if title_tag is None or abstract_tag is None:
            raise PaperParsingError(
                f"필수 태그(h1.title 또는 blockquote.abstract) 누락 (arXiv:{arxiv_id})"
            )

        title = _clean_element_text(title_tag, "Title:")
        abstract = _clean_element_text(abstract_tag, "Abstract:")
        if not title or not abstract:
            raise PaperParsingError(
                f"논문 제목 또는 초록 텍스트가 비어 있음 (arXiv:{arxiv_id})"
            )

        authors = ", ".join(
            a.get_text(" ", strip=True) for a in soup.select("div.authors a")
        )

        dateline_tag = soup.select_one("div.dateline")
        if dateline_tag is not None:
            submitted_date = (
                re.sub(r"\s+", " ", dateline_tag.get_text(" ", strip=True))
                .strip("[]")
                .strip()
                .removeprefix("Submitted on ")
                .strip()
            )
        else:
            submitted_date = ""

        category_tag = soup.select_one("span.primary-subject")
        categories = (
            re.sub(r"\s+", " ", category_tag.get_text(" ", strip=True)).strip()
            if category_tag is not None
            else ""
        )
    except PaperParsingError:
        raise
    except Exception as exc:
        raise PaperParsingError(
            f"HTML 파싱 중 예외 발생 (arXiv:{arxiv_id}): {exc}"
        ) from exc

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "authors": authors,
        "abstract": abstract,
        "submitted_date": submitted_date,
        "categories": categories,
        "pdf_url": f"{ARXIV_PDF_BASE_URL}/{arxiv_id}",
    }


def extract_paper_info(
    url: str,
    session: requests.Session | None = None,
) -> dict[str, str]:
    """논문 상세 페이지 URL에서 핵심 7개 정보를 추출해 딕셔너리로 반환합니다."""
    arxiv_id = _normalize_arxiv_id(url)
    client = session or requests
    response = client.get(url, headers=HEADERS, timeout=15)
    response.raise_for_status()
    return parse_paper_html(response.text, arxiv_id=arxiv_id)


def crawl_paper_detail(
    arxiv_id: str,
    topic: str = "",
    session: requests.Session | None = None,
) -> dict[str, str]:
    """단일 arXiv ID로 상세 페이지를 크롤링하고 분야(topic)와 상세 URL을 함께 반환합니다."""
    clean_id = _normalize_arxiv_id(arxiv_id)
    abs_url = f"{ARXIV_ABS_BASE_URL}/{clean_id}"
    info = extract_paper_info(abs_url, session=session)
    return {
        "topic": topic,
        **info,
        "url": abs_url,
    }


def crawl_multiple_papers(
    arxiv_ids: dict[str, list[str]] | list[str],
    delay: float = DEFAULT_DELAY_SECONDS,
    log_file: str | Path = DEFAULT_LOG_FILE,
) -> list[dict[str, str]]:
    """여러 논문을 안전하게 크롤링합니다 (요청 전 15초 대기, 진행률/남은 시간 표시, 오류 처리, 로그 기록).

    Args:
        arxiv_ids: 분야별 ID 딕셔너리({'AI': [...], '수의학': [...]}) 또는 arXiv ID/URL 리스트.
        delay: 각 HTTP 요청 전에 대기할 시간(초). 기본값은 15초.
        log_file: 크롤링 이력을 기록할 로그 파일 경로.

    Returns:
        성공적으로 크롤링된 논문 정보 딕셔너리 리스트.
    """
    logger = get_crawler_logger(log_file)

    if isinstance(arxiv_ids, list):
        topic_id_map = {"미분류": arxiv_ids}
    else:
        topic_id_map = arxiv_ids

    candidate_topics: dict[str, str] = {}
    for topic, id_list in topic_id_map.items():
        for raw_id in id_list:
            clean_id = _normalize_arxiv_id(raw_id)
            if not clean_id:
                continue
            if clean_id in candidate_topics:
                prev_topics = [t for t in candidate_topics[clean_id].split(", ") if t]
                if topic and topic not in prev_topics:
                    candidate_topics[clean_id] = ", ".join([*prev_topics, topic])
            else:
                candidate_topics[clean_id] = topic

    tasks = list(candidate_topics.items())
    total = len(tasks)
    if total == 0:
        print("새로 크롤링할 논문이 없습니다.")
        return []

    logger.info(
        "다중 논문 크롤링 시작: 대상 %d편, 요청 전 대기 %.1f초",
        total,
        delay,
    )

    results: list[dict[str, str]] = []
    error_counts = {"http": 0, "network": 0, "parsing": 0}
    start_time = time.monotonic()
    est_request_overhead = 0.8

    with requests.Session() as session:
        for idx, (clean_id, topic) in enumerate(tasks, start=1):
            remaining_including_current = total - idx + 1
            if idx == 1:
                eta_before = remaining_including_current * (delay + est_request_overhead)
            else:
                avg_step = (time.monotonic() - start_time) / (idx - 1)
                eta_before = remaining_including_current * avg_step

            topic_label = f"({topic}) " if topic else ""
            if delay > 0:
                print(
                    f"[{idx}/{total}] {topic_label}arXiv:{clean_id} | "
                    f"남은 시간: 약 {_format_duration(eta_before)} | "
                    f"요청 전 {delay:g}초 대기 중..."
                )
                time.sleep(delay)
            else:
                print(
                    f"[{idx}/{total}] {topic_label}arXiv:{clean_id} | "
                    f"남은 시간: 약 {_format_duration(eta_before)} | 요청 중..."
                )

            try:
                paper = crawl_paper_detail(clean_id, topic=topic, session=session)
                results.append(paper)

                avg_done = (time.monotonic() - start_time) / idx
                eta_after = (total - idx) * avg_done
                print(
                    f"  -> 완료 [{idx}/{total}]: {paper['title'][:65]} "
                    f"(남은 시간: {_format_duration(eta_after)})"
                )
                logger.info(
                    "크롤링 성공 (%d/%d) | topic=%s | arxiv_id=%s | title=%s",
                    idx,
                    total,
                    topic or "미분류",
                    clean_id,
                    paper["title"],
                )
            except requests.exceptions.HTTPError as exc:
                error_counts["http"] += 1
                status_code = (
                    exc.response.status_code if exc.response is not None else "Unknown"
                )
                print(
                    f"  -> [HTTP 오류] arXiv:{clean_id} (상태 코드: {status_code}) - {exc}"
                )
                logger.error(
                    "HTTP 오류 (%d/%d) | topic=%s | arxiv_id=%s | status=%s | detail=%s",
                    idx,
                    total,
                    topic or "미분류",
                    clean_id,
                    status_code,
                    exc,
                )
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.RequestException,
            ) as exc:
                error_counts["network"] += 1
                print(f"  -> [네트워크 에러] arXiv:{clean_id} - {exc}")
                logger.error(
                    "네트워크 에러 (%d/%d) | topic=%s | arxiv_id=%s | detail=%s",
                    idx,
                    total,
                    topic or "미분류",
                    clean_id,
                    exc,
                )
            except (PaperParsingError, AttributeError, ValueError, TypeError) as exc:
                error_counts["parsing"] += 1
                print(f"  -> [파싱 오류] arXiv:{clean_id} - {exc}")
                logger.error(
                    "파싱 오류 (%d/%d) | topic=%s | arxiv_id=%s | detail=%s",
                    idx,
                    total,
                    topic or "미분류",
                    clean_id,
                    exc,
                )

    total_errors = sum(error_counts.values())
    logger.info(
        "다중 논문 크롤링 종료: 성공 %d편, 실패 %d편 (HTTP=%d, 네트워크=%d, 파싱=%d)",
        len(results),
        total_errors,
        error_counts["http"],
        error_counts["network"],
        error_counts["parsing"],
    )
    if total_errors > 0:
        print(
            f"\n오류 요약: 총 {total_errors}건 실패 "
            f"(HTTP 오류 {error_counts['http']}건, "
            f"네트워크 에러 {error_counts['network']}건, "
            f"파싱 오류 {error_counts['parsing']}건)"
        )

    return results


def load_existing_papers(csv_path: str | Path = "papers.csv") -> pd.DataFrame:
    """기존 CSV 파일이 있으면 읽어서 컬럼 스키마를 맞춰 반환하고, 없으면 빈 DataFrame을 반환합니다."""
    path = Path(csv_path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=PAPER_COLUMNS)

    try:
        df = pd.read_csv(path, dtype={"arxiv_id": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=PAPER_COLUMNS)

    df = df.rename(
        columns={
            "published_date": "submitted_date",
            "subjects": "categories",
        }
    )
    for col in PAPER_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df = df[PAPER_COLUMNS].copy()
    df["arxiv_id"] = df["arxiv_id"].astype(str).map(_normalize_arxiv_id)
    return df


def _count_authors(authors_str: str) -> int:
    """쉼표로 구분된 저자 문자열에서 실제 저자 수를 계산합니다."""
    if not authors_str or pd.isna(authors_str):
        return 0
    parts = [p.strip() for p in str(authors_str).split(",")]
    return sum(1 for p in parts if p and p.lower() not in AUTHOR_SUFFIXES)


def _extract_keywords(texts: pd.Series, top_n: int = 10) -> list[tuple[str, int]]:
    """제목·초록 텍스트 시리즈에서 불용어를 제외한 최빈 키워드를 추출합니다."""
    token_pattern = re.compile(r"\b(?:ai|ml|rl|qa|cv|dl|llm|llms|[a-z]{3,})\b")
    counter: Counter[str] = Counter()
    for text in texts.dropna():
        tokens = token_pattern.findall(str(text).lower())
        counter.update(tok for tok in tokens if tok not in STOPWORDS)
    return counter.most_common(top_n)


def compute_paper_statistics(
    df: pd.DataFrame,
    top_n_keywords: int = 10,
) -> dict[str, object]:
    """논문 DataFrame에서 총 논문 수, 평균 저자 수, 최빈 키워드 통계를 계산합니다."""
    if df.empty:
        return {
            "total_papers": 0,
            "topic_counts": {},
            "avg_authors": 0.0,
            "min_authors": 0,
            "max_authors": 0,
            "topic_avg_authors": {},
            "top_keywords": [],
            "topic_top_keywords": {},
        }

    author_counts = df["authors"].map(_count_authors)
    combined_text = df["title"].fillna("") + " " + df["abstract"].fillna("")

    topic_counts = df["topic"].value_counts().to_dict()
    topic_avg_authors: dict[str, float] = {}
    topic_top_keywords: dict[str, list[tuple[str, int]]] = {}

    for topic, group in df.groupby("topic", sort=False):
        group_authors = group["authors"].map(_count_authors)
        topic_avg_authors[str(topic)] = float(group_authors.mean())
        group_text = group["title"].fillna("") + " " + group["abstract"].fillna("")
        topic_top_keywords[str(topic)] = _extract_keywords(group_text, top_n=5)

    return {
        "total_papers": int(len(df)),
        "topic_counts": topic_counts,
        "avg_authors": float(author_counts.mean()),
        "min_authors": int(author_counts.min()),
        "max_authors": int(author_counts.max()),
        "topic_avg_authors": topic_avg_authors,
        "top_keywords": _extract_keywords(combined_text, top_n=top_n_keywords),
        "topic_top_keywords": topic_top_keywords,
    }


def print_paper_statistics(
    df: pd.DataFrame,
    header: str = "논문 데이터 통계 요약",
    top_n_keywords: int = 10,
) -> dict[str, object]:
    """총 논문 수, 저자 수 평균, 가장 많이 나온 키워드를 보기 좋게 출력합니다."""
    stats = compute_paper_statistics(df, top_n_keywords=top_n_keywords)
    line = "=" * 68
    print(f"\n{line}")
    print(f" {header}")
    print(line)

    topic_breakdown = ", ".join(
        f"{topic}: {cnt}편" for topic, cnt in stats["topic_counts"].items()
    )
    print(
        f"1. 총 논문 수       : {stats['total_papers']}편"
        + (f" ({topic_breakdown})" if topic_breakdown else "")
    )

    topic_author_str = ", ".join(
        f"{topic} 평균 {avg:.1f}명"
        for topic, avg in stats["topic_avg_authors"].items()
    )
    print(
        f"2. 저자 수 평균     : {stats['avg_authors']:.2f}명 "
        f"(최소 {stats['min_authors']}명 ~ 최대 {stats['max_authors']}명"
        + (f" | {topic_author_str}" if topic_author_str else "")
        + ")"
    )

    top_kw: list[tuple[str, int]] = stats["top_keywords"]  # type: ignore[assignment]
    if top_kw:
        best_word, best_cnt = top_kw[0]
        print(f"3. 최다 등장 키워드 : '{best_word}' ({best_cnt}회)")
        top_list_str = ", ".join(f"{w}({c})" for w, c in top_kw)
        print(f"   - 전체 상위 {len(top_kw)}개 : {top_list_str}")
        for topic, kw_list in stats["topic_top_keywords"].items():  # type: ignore[union-attr]
            kw_str = ", ".join(f"{w}({c})" for w, c in kw_list)
            print(f"   - [{topic}] 상위 5개: {kw_str}")
    else:
        print("3. 최다 등장 키워드 : 없음")

    print(line)
    return stats


def main(
    arxiv_ids: dict[str, list[str]] | list[str] | None = None,
    max_results_per_topic: int | None = 10,
    output_csv: str | Path = "papers.csv",
    delay: float = DEFAULT_DELAY_SECONDS,
    log_file: str | Path = DEFAULT_LOG_FILE,
    show_stats: bool = True,
) -> pd.DataFrame:
    """기존 CSV와 비교해 새로운 arXiv 논문만 안전하게 크롤링한 뒤 추가 저장합니다."""
    output_path = Path(output_csv)
    logger = get_crawler_logger(log_file)

    # 1. papers.csv 파일이 있으면 읽기 & 2. 이미 저장된 arxiv_id 확인
    existing_df = load_existing_papers(output_path)
    existing_ids: set[str] = set(existing_df["arxiv_id"].dropna())
    if output_path.exists() and not existing_df.empty:
        print(f"기존 '{output_path}' 로드 완료: 이미 저장된 논문 {len(existing_ids)}개")
    else:
        print(f"기존 '{output_path}' 파일이 없어 새로 저장을 시작합니다.")

    # 크롤링 후보 ID 준비
    if arxiv_ids is None:
        print("분야별 최신 arXiv ID를 수집하는 중...")
        try:
            topic_id_map = get_all_arxiv_ids(
                max_results_per_topic=max_results_per_topic
            )
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "Unknown"
            logger.error("목록 수집 HTTP 오류 (status=%s): %s", status, exc)
            print(f"[HTTP 오류] 목록 페이지 수집 실패 (상태 코드: {status}): {exc}")
            return existing_df
        except requests.exceptions.RequestException as exc:
            logger.error("목록 수집 네트워크 에러: %s", exc)
            print(f"[네트워크 에러] 목록 페이지 수집 실패: {exc}")
            return existing_df
    elif isinstance(arxiv_ids, list):
        topic_id_map = {"미분류": arxiv_ids}
    else:
        topic_id_map = arxiv_ids

    candidate_topics: dict[str, str] = {}
    for topic, id_list in topic_id_map.items():
        for raw_id in id_list:
            clean_id = _normalize_arxiv_id(raw_id)
            if not clean_id:
                continue
            if clean_id in candidate_topics:
                prev_topics = [t for t in candidate_topics[clean_id].split(", ") if t]
                if topic and topic not in prev_topics:
                    candidate_topics[clean_id] = ", ".join([*prev_topics, topic])
            else:
                candidate_topics[clean_id] = topic

    total_candidates = len(candidate_topics)
    skipped_count = sum(1 for cid in candidate_topics if cid in existing_ids)
    new_topic_map: dict[str, list[str]] = {}
    for cid, topic in candidate_topics.items():
        if cid not in existing_ids:
            new_topic_map.setdefault(topic, []).append(cid)

    new_target_count = total_candidates - skipped_count
    print(
        f"{total_candidates}개 중 {skipped_count}개는 이미 있어서 건너뜀 "
        f"(새로운 논문 {new_target_count}개 크롤링 예정)"
    )
    logger.info(
        "중복 확인 완료 | 전체 후보=%d편 | 중복 건너뜀=%d편 | 신규 대상=%d편",
        total_candidates,
        skipped_count,
        new_target_count,
    )

    # 3. 새로운 논문만 안전하게 다중 크롤링
    new_records = (
        crawl_multiple_papers(new_topic_map, delay=delay, log_file=log_file)
        if new_target_count > 0
        else []
    )

    # 4. 기존 데이터에 추가해서 저장
    new_df = pd.DataFrame(new_records, columns=PAPER_COLUMNS)
    if existing_df.empty:
        combined_df = new_df
    elif new_df.empty:
        combined_df = existing_df
    else:
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)

    combined_df = combined_df.drop_duplicates(subset=["arxiv_id"], keep="first")
    combined_df["arxiv_id"] = combined_df["arxiv_id"].astype(str)
    combined_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    logger.info(
        "CSV 저장 완료 | 신규 저장=%d편 | 누적 총=%d편 | path=%s",
        len(new_records),
        len(combined_df),
        output_path.resolve(),
    )
    print(
        f"\n크롤링 결과: {total_candidates}개 중 {skipped_count}개는 이미 있어서 건너뜀, "
        f"{len(new_records)}개 새로 추가 저장 완료 "
        f"(총 {len(combined_df)}개 -> {output_path.resolve()})"
    )
    print(f"로그 파일 기록 완료: {Path(log_file).resolve()}")

    if show_stats:
        latest_ids = set(candidate_topics.keys())
        latest_df = combined_df[combined_df["arxiv_id"].isin(latest_ids)]
        if not latest_df.empty and len(latest_df) != len(combined_df):
            print_paper_statistics(
                latest_df,
                header=f"이번 조회 최신 논문 통계 ({len(latest_df)}편)",
            )
        print_paper_statistics(
            combined_df,
            header=f"CSV 전체 저장 논문 통계 ({output_path.name}, 총 {len(combined_df)}편)",
        )

    return combined_df


if __name__ == "__main__":
    main(max_results_per_topic=10)
