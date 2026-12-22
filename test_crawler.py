import re
import textwrap
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Educational Crawler (contact: test@email.com)",
}

AI_SAMPLE_URL = "https://arxiv.org/abs/2301.00001"
ARXIV_SEARCH_URL = "https://arxiv.org/search/"
OUTPUT_CSV = Path("paper.csv")


def get_first_veterinary_paper_url() -> str:
    """arXiv에서 수의학('veterinary') 최신 첫 번째 논문의 상세 페이지 URL을 가져옵니다."""
    params = {
        "query": "veterinary",
        "searchtype": "all",
        "order": "-announced_date_first",
        "size": 25,
    }
    response = requests.get(
        ARXIV_SEARCH_URL,
        params=params,
        headers=HEADERS,
        timeout=15,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "lxml")
    first_item = soup.select_one("li.arxiv-result p.list-title")
    if first_item is None:
        raise ValueError("수의학 검색 결과에서 논문을 찾을 수 없습니다.")

    match = re.search(r"arXiv:(\d{4}\.\d{4,5})", first_item.get_text(" ", strip=True))
    if match is None:
        raise ValueError("수의학 첫 논문의 arXiv ID를 추출할 수 없습니다.")

    arxiv_id = match.group(1)
    return f"https://arxiv.org/abs/{arxiv_id}"


def extract_paper_info(url: str) -> dict[str, str]:
    """arXiv 논문 상세 페이지 URL에서 논문의 모든 주요 정보를 추출해 딕셔너리로 반환합니다."""
    arxiv_id = urlparse(url).path.rstrip("/").split("/")[-1]

    response = requests.get(url, headers=HEADERS, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "lxml")

    # 1. title (h1.title)
    title_tag = soup.select_one("h1.title")
    if title_tag is not None:
        for desc in title_tag.select("span.descriptor"):
            desc.decompose()
        title = re.sub(r"\s+", " ", title_tag.get_text(" ", strip=True)).strip()
        title = title.removeprefix("Title:").strip()
    else:
        title = ""

    # 2. authors (div.authors 안의 모든 a 태그)
    author_tags = soup.select("div.authors a")
    authors = ", ".join(a.get_text(" ", strip=True) for a in author_tags)

    # 3. abstract (blockquote.abstract)
    abstract_tag = soup.select_one("blockquote.abstract")
    if abstract_tag is not None:
        for desc in abstract_tag.select("span.descriptor"):
            desc.decompose()
        abstract = re.sub(r"\s+", " ", abstract_tag.get_text(" ", strip=True)).strip()
        abstract = abstract.removeprefix("Abstract:").strip()
    else:
        abstract = ""

    # 4. submitted_date (div.dateline)
    dateline_tag = soup.select_one("div.dateline")
    if dateline_tag is not None:
        submitted_date = (
            re.sub(r"\s+", " ", dateline_tag.get_text(" ", strip=True))
            .strip("[]")
            .strip()
        )
        submitted_date = submitted_date.removeprefix("Submitted on ").strip()
    else:
        submitted_date = ""

    # 5. categories (span.primary-subject)
    category_tag = soup.select_one("span.primary-subject")
    categories = (
        re.sub(r"\s+", " ", category_tag.get_text(" ", strip=True)).strip()
        if category_tag is not None
        else ""
    )

    # 6. pdf_url (arxiv_id로 생성)
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "authors": authors,
        "abstract": abstract,
        "submitted_date": submitted_date,
        "categories": categories,
        "pdf_url": pdf_url,
    }


def pretty_print_paper(paper: dict[str, str], label: str = "") -> None:
    """추출한 논문 정보 딕셔너리를 보기 좋게 출력합니다."""
    line = "=" * 72
    header = f" [{label}] 논문 상세 정보" if label else " 논문 상세 정보"
    wrapped_abstract = textwrap.fill(
        paper["abstract"],
        width=68,
        initial_indent="  ",
        subsequent_indent="  ",
    )

    print(line)
    print(header)
    print(line)
    print(f"• arXiv ID       : {paper['arxiv_id']}")
    print(f"• 제목 (Title)   : {paper['title']}")
    print(f"• 저자 (Authors) : {paper['authors']}")
    print(f"• 제출일         : {paper['submitted_date']}")
    print(f"• 카테고리       : {paper['categories']}")
    print(f"• PDF URL        : {paper['pdf_url']}")
    print("• 초록 (Abstract):")
    print(wrapped_abstract)
    print(f"{line}\n")


def save_papers_to_csv(
    papers: list[dict[str, str]],
    output_path: str | Path = OUTPUT_CSV,
) -> pd.DataFrame:
    """논문 딕셔너리 리스트를 DataFrame으로 변환하여 CSV 파일로 저장합니다."""
    df = pd.DataFrame(papers)
    df["arxiv_id"] = df["arxiv_id"].astype(str)
    csv_path = Path(output_path)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"CSV 저장 완료 ({len(df)}편): {csv_path.resolve()}")
    return df


def main() -> pd.DataFrame:
    targets = [
        ("AI 샘플 논문", AI_SAMPLE_URL),
        ("수의학 첫 번째 논문", get_first_veterinary_paper_url()),
    ]

    extracted_papers: list[dict[str, str]] = []
    for label, url in targets:
        paper_info = extract_paper_info(url)
        pretty_print_paper(paper_info, label=label)
        extracted_papers.append(paper_info)

    return save_papers_to_csv(extracted_papers, OUTPUT_CSV)


if __name__ == "__main__":
    main()
