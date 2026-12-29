#!/usr/bin/env python3
"""Update resorts.json using official resort HTML (+ detail subpages) + Gemini + Open-Meteo."""

from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, NavigableString
from google import genai
from google.genai import types

JST = timezone(timedelta(hours=9))
ROOT_DIR = Path(__file__).resolve().parent.parent
RESORTS_JSON_PATH = ROOT_DIR / "resorts.json"
COORDS_CACHE_PATH = ROOT_DIR / "scripts" / "coords_cache.json"

UNCONFIRMED = "未発表／公式要確認"
VALID_STATUSES = {"full", "partial", "prep"}
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
BATCH_SIZE = 8
HTTP_TIMEOUT = 15
SUBPAGE_TIMEOUT = 10
WEATHER_TIMEOUT = 8
WEATHER_BATCH_SIZE = 25
WEATHER_MAX_WORKERS = 5
WEATHER_PAST_DAYS = 2
WEATHER_FORECAST_DAYS = 5
MAX_HTML_CHARS = 8000
MAX_DETAIL_LINKS = 2
MAX_WORKERS = 6

# Prefecture bounding boxes to prevent wrong-region geocoding matches
PREF_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "新潟": (36.70, 38.55, 137.60, 139.95),
    "群馬": (35.95, 37.10, 138.35, 139.70),
    "長野": (35.15, 37.05, 137.30, 138.75),
    "山梨": (35.15, 35.98, 138.15, 139.15),
    "栃木": (36.20, 37.16, 139.30, 140.30),
    "福島": (36.75, 37.98, 139.15, 141.05),
    "静岡": (34.55, 35.65, 137.45, 139.20),
    "山形": (37.70, 39.25, 139.50, 140.65),
    "岩手": (38.70, 40.45, 140.60, 142.10),
    "宮城": (37.75, 39.00, 140.25, 141.70),
    "秋田": (38.85, 40.55, 139.65, 141.05),
}

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ja,en-US;q=0.7,en;q=0.3",
}

RELEVANT_KEYWORDS = (
    "積雪",
    "滑走",
    "コース",
    "リフト",
    "ゴンドラ",
    "クワッド",
    "ロープウェイ",
    "ゲレンデ",
    "営業",
    "オープン",
    "運行",
    "運休",
    "休止",
    "延期",
    "見合わせ",
    "cm",
    "距離",
    "コース幅",
    "幅",
    "ブッシュ",
    "規制",
    "コンディション",
    "雪質",
    "圧雪",
    "新雪",
    "パウダー",
    "全面",
    "一部",
    "クローズ",
    "open",
    "close",
    "ナイター",
)

DETAIL_TEXT_HIGH = (
    "本日の営業",
    "本日のゲレンデ",
    "ゲレンデ状況",
    "ゲレンデ情報",
    "運行状況",
    "リフト運行",
    "リフト・コース",
    "コース・リフト",
    "コース状況",
    "滑走状況",
    "営業状況",
    "積雪情報",
    "ライブ情報",
    "コンディション",
    "lift",
    "condition",
    "status",
)

DETAIL_TEXT_MID = (
    "ゲレンデガイド",
    "コース案内",
    "コースガイド",
    "リフト情報",
    "リフト案内",
    "ゲレンデ",
    "コース情報",
    "gelande",
    "slope",
    "course",
)

DETAIL_HREF_HIGH = (
    "gelande",
    "gerende",
    "condition",
    "status",
    "lift",
    "course",
    "slope",
    "live",
    "today",
    "operation",
    "snowinfo",
    "snow-info",
    "ski-info",
)

DETAIL_LINK_EXCLUDE = (
    ".pdf",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".zip",
    "mailto:",
    "tel:",
    "javascript:",
    "login",
    "cart",
    "shop",
    "ticket",
    "price",
    "fee",
    "access",
    "hotel",
    "stay",
    "lodging",
    "rental",
    "school",
    "lesson",
    "restaurant",
    "food",
    "gourmet",
    "faq",
    "contact",
    "inquiry",
    "privacy",
    "policy",
    "recruit",
    "company",
    "event",
    "blog",
    "instagram.com",
    "twitter.com",
    "x.com",
    "facebook.com",
    "youtube.com",
    "line.me",
)

OPEN_EVIDENCE_RE = re.compile(
    r"(滑走可|滑走可能|営業中|運行中|運行開始|運行予定|オープン中|エリア拡大|"
    r"オープンしました|営業を開始|営業再開|シーズンオープン|コース.*オープン|リフト.*運行)"
)

TRUE_PREP_EVIDENCE_RE = re.compile(
    r"(オープン延期|営業開始を延期|営業開始延期|プレオープン.*延期|"
    r"営業休止|今季.*休止|シーズン.*休止|オープン前|オープン予定|"
    r"今シーズンの営業は終了|積雪不足.*休止|積雪不足.*延期|"
    r"積雪.*不足.*延期|全コースクローズ|滑走可能コースなし|営業開始を.*延期)"
)

STALE_COURSE_TEXT_RE = re.compile(
    r"(^0\s*/|延期|準備中|滑走不可|休止|観光営業のみ|^\d+$)"
)


def parse_int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(minimum, val)
    except ValueError:
        print(f"[WARN] Invalid integer for {name}; using default {default}.")
        return default


def now_jst_str() -> str:
    return datetime.now(JST).strftime("%Y年%m月%d日 %H:%M")


def today_jst_str() -> str:
    return datetime.now(JST).strftime("%Y年%m月%d日")


def sanitize_error(err: Exception, secret: str = "") -> str:
    msg = f"{type(err).__name__}: {err}"
    if secret:
        msg = msg.replace(secret, "***")
    msg = re.sub(r"(key=)[^&\s]+", r"\1***", msg, flags=re.IGNORECASE)
    return msg[:300]


def normalize_host(netloc: str) -> str:
    host = netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    return host


def normalize_url_key(url: str) -> str:
    p = urlparse(url)
    path = p.path.rstrip("/") or "/"
    q = f"?{p.query}" if p.query else ""
    return f"{normalize_host(p.netloc)}{path}{q}"


def fetch_raw_html(url: str, timeout: int = HTTP_TIMEOUT) -> tuple[bool, str, str]:
    """Fetch HTML and return (ok, final_url, html_text)."""
    if not url or not url.startswith(("http://", "https://")):
        return False, url, ""
    try:
        resp = requests.get(
            url,
            headers=HTTP_HEADERS,
            timeout=timeout,
            allow_redirects=True,
        )
        if resp.status_code >= 400:
            return False, resp.url or url, ""

        content_type = resp.headers.get("Content-Type", "").lower()
        if (
            content_type
            and "html" not in content_type
            and "text" not in content_type
            and "xml" not in content_type
        ):
            return False, resp.url or url, ""

        if not resp.encoding or resp.encoding.lower() in ("iso-8859-1", "latin-1"):
            resp.encoding = resp.apparent_encoding or "utf-8"

        html = resp.text
        if not html or len(html) < 50:
            return False, resp.url or url, ""
        return True, resp.url or url, html
    except Exception:
        return False, url, ""


def extract_readable_text(html: str, max_chars: int) -> str:
    """Extract clean readable text while preserving table rows and keyword context lines."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "template"]):
        tag.decompose()

    # Keep table cells on a single pipe-separated line so lift/course names stay paired with status
    for tr in list(soup.find_all("tr")):
        if tr.find("table"):
            continue
        cells = [
            re.sub(r"[ \t\u3000\r\n]+", " ", cell.get_text(" ", strip=True)).strip()
            for cell in tr.find_all(["th", "td"], recursive=False)
        ]
        cells = [c for c in cells if c]
        if cells:
            tr.replace_with(NavigableString("\n" + " | ".join(cells) + "\n"))

    raw_text = soup.get_text(separator="\n")
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in raw_text.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return ""

    head_budget = min(1800, max_chars // 2)
    head_indices: set[int] = set()
    head_chunks: list[str] = []
    head_len = 0
    for idx, ln in enumerate(lines):
        if head_len + len(ln) + 1 > head_budget:
            break
        head_chunks.append(ln)
        head_indices.add(idx)
        head_len += len(ln) + 1

    # Mark keyword hit lines + adjacent context (-1, +1, +2) to keep card/dl label-value pairs intact
    wanted_indices: set[int] = set()
    for idx, ln in enumerate(lines):
        low = ln.lower()
        if any(kw in ln or kw in low for kw in RELEVANT_KEYWORDS):
            for near in range(max(0, idx - 1), min(len(lines), idx + 3)):
                if near not in head_indices:
                    wanted_indices.add(near)

    keyword_chunks: list[str] = []
    seen_lines = set(head_chunks)
    kw_len = 0
    remaining_budget = max_chars - head_len
    for idx in sorted(wanted_indices):
        ln = lines[idx]
        if ln in seen_lines:
            continue
        if kw_len + len(ln) + 1 > remaining_budget:
            break
        keyword_chunks.append(ln)
        seen_lines.add(ln)
        kw_len += len(ln) + 1

    combined = "\n".join(head_chunks + keyword_chunks).strip()
    if len(combined) > max_chars:
        combined = combined[:max_chars]
    return combined


def discover_detail_links(base_url: str, html: str, limit: int = MAX_DETAIL_LINKS) -> list[str]:
    """Find up to `limit` same-site links likely pointing to live slope/lift/course status pages."""
    soup = BeautifulSoup(html, "html.parser")
    base_host = normalize_host(urlparse(base_url).netloc)
    base_key = normalize_url_key(base_url)

    scored: dict[str, tuple[int, str]] = {}
    for a in soup.find_all("a", href=True):
        href = str(a.get("href", "")).strip()
        if not href or href.startswith("#"):
            continue
        full_url = urljoin(base_url, href)
        parsed = urlparse(full_url)
        if parsed.scheme not in ("http", "https"):
            continue
        if normalize_host(parsed.netloc) != base_host:
            continue

        # Strip fragment
        clean_url = parsed._replace(fragment="").geturl()
        url_key = normalize_url_key(clean_url)
        if url_key == base_key:
            continue

        low_url = clean_url.lower()
        if any(ex in low_url for ex in DETAIL_LINK_EXCLUDE):
            continue

        link_text = re.sub(r"[ \t\u3000\r\n]+", " ", a.get_text(" ", strip=True)).strip()
        low_text = link_text.lower()
        path_and_query = (parsed.path + "?" + parsed.query).lower()

        score = 0
        if any(kw in link_text or kw in low_text for kw in DETAIL_TEXT_HIGH):
            score += 6
        elif any(kw in link_text or kw in low_text for kw in DETAIL_TEXT_MID):
            score += 3

        if any(tok in path_and_query for tok in DETAIL_HREF_HIGH):
            score += 4

        # Prefer concise status-page paths over deep archive/date paths
        if re.search(r"/20\d{2}/\d{2}/\d{2}", path_and_query):
            score -= 3
        if len(link_text) > 40:
            score -= 1

        if score >= 5:
            prev = scored.get(url_key)
            if prev is None or score > prev[0]:
                scored[url_key] = (score, clean_url)

    ranked = sorted(scored.values(), key=lambda x: (-x[0], len(x[1])))
    return [url for _, url in ranked[:limit]]


def fetch_official_text(url: str) -> tuple[bool, str]:
    """Fetch official resort URL + up to 2 same-site detail subpages and extract readable text."""
    ok, final_url, main_html = fetch_raw_html(url, timeout=HTTP_TIMEOUT)
    if not ok or not main_html:
        return False, ""

    detail_links = discover_detail_links(final_url, main_html, limit=MAX_DETAIL_LINKS)
    detail_sections: list[tuple[str, str]] = []
    for sub_url in detail_links:
        sub_ok, sub_final, sub_html = fetch_raw_html(sub_url, timeout=SUBPAGE_TIMEOUT)
        if sub_ok and sub_html:
            sub_text = extract_readable_text(sub_html, max_chars=2600)
            if len(sub_text) >= 40:
                detail_sections.append((sub_final, sub_text))

    if detail_sections:
        main_budget = max(2600, MAX_HTML_CHARS - sum(len(t) + 60 for _, t in detail_sections))
        main_text = extract_readable_text(main_html, max_chars=min(4200, main_budget))
        parts = [f"[MAIN PAGE: {final_url}]\n{main_text}"]
        for sub_url, sub_text in detail_sections:
            parts.append(f"[DETAIL PAGE: {sub_url}]\n{sub_text}")
        combined = "\n\n".join(parts).strip()
    else:
        combined = extract_readable_text(main_html, max_chars=MAX_HTML_CHARS)

    if len(combined) > MAX_HTML_CHARS:
        combined = combined[:MAX_HTML_CHARS]
    return (len(combined) >= 30), combined


def extract_json_from_text(text: str) -> Any:
    """Parse JSON from Gemini output, tolerating markdown code fences."""
    if not text:
        return None
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for start_ch, end_ch in (("[", "]"), ("{", "}")):
        start = cleaned.find(start_ch)
        end = cleaned.rfind(end_ch)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def build_batch_prompt(batch_items: list[tuple[dict[str, Any], str]]) -> str:
    now_str = now_jst_str()
    payload_blocks: list[str] = []
    for resort, html_text in batch_items:
        meta = {
            "id": resort["id"],
            "name": resort["name"],
            "pref": resort.get("pref", ""),
            "totalCourses": resort.get("totalCourses"),
            "totalLifts": resort.get("totalLifts"),
            "previousStatus": resort.get("status"),
            "previousSnowDepth": resort.get("snowDepth"),
            "previousCourses": resort.get("courses"),
            "previousLifts": resort.get("lifts"),
        }
        payload_blocks.append(
            f"=== RESORT: {json.dumps(meta, ensure_ascii=False)} ===\n{html_text}"
        )

    joined_blocks = "\n\n".join(payload_blocks)
    return f"""あなたは日本のスキー場公式ゲレンデ情報の厳密なデータ抽出アシスタントです。
現在時刻（日本時間）は {now_str} です。

以下の各スキー場の公式サイトHTML抽出テキスト（トップページ＋ゲレンデ状況/リフト運行の詳細ページ）から、確認できる最新情報のみをJSON配列で抽出してください。

【絶対ルール】
1. HTML本文に明記されていない項目は推測で埋めず、必ず null を返してください。
2. `status` は以下の3値のみ許可します（判断できない場合は null）:
   - "full": 全面滑走可（全コース滑走可、または「全面滑走可」と明記）
   - "partial": 一部滑走可（1コース以上滑走可だが全面ではない、またはシーズン営業中で一部エリア開放）
   - "prep": **シーズンオープン前の準備中・積雪不足によるオープン延期・積雪不足による営業休止・今シーズン営業休止/終了** のみ。
   ★超重要（営業時間外・一時運休の誤判定防止）★:
   - すでに今シーズンオープン済み・営業中のスキー場が、早朝・夕方・夜間などの**営業時間外**や強風・整備のためリアルタイム表示で一時的に「運休中」「準備中」「営業時間外」「リフト0本」「コース0/16」と表示されているだけのケースは、絶対に "prep" にしないでください！
   - その場合は本文から通常営業のコース数・リフト数が読み取れれば "partial"（または "full"）とし、読み取れなければ status・openCourses・openLifts を null（前回値維持）にしてください。
3. `snowCm` は積雪量の数値（cm、整数、0〜1000。山頂と山麓がある場合は代表値または山頂側）。不明・未発表なら -1、テキストから読み取れない場合は null。
4. `snowDepth` は表示用文字列（例: "約60cm", "120cm", "山頂155cm / 山麓65cm", "{UNCONFIRMED}"）。読み取れない場合は null。
5. `openCourses` は滑走可能コース数の整数（0以上、totalCourses以下）。表や一覧から「○ / 滑走可 / OPEN / 営業中」のコース本数を数えても構いません。営業中（partial/full）なのに本数が分からない場合は 0 ではなく必ず null にしてください。
6. `courses` は表示用文字列（例: "5 / 12コース", "一部 / 20コース", "0 / 16コース（オープン延期中）"）。openCourses と矛盾する文字列（例: openCourses=4 なのに "0 / 16コース"）や数字のみ（例: "14"）は絶対に返さないでください。
7. `openLifts` は運行中のリフト・ゴンドラ・ロープウェイ合計基数の整数（0以上、totalLifts以下）。表や一覧から「運行中 / ○ / OPEN / 営業中 / 運行予定」の基数を数えても構いません。営業時間外で全基運休表示のときは 0 にせず null にしてください。
8. `totalLifts` はスキー場の総リフト・ゴンドラ基数の整数（本文から読み取れる場合のみ、不明は null）。
9. `lifts` はリフト運行の表示用文字列（例: "5 / 7基", "4基運行", "全リフト運行"）。読み取れない場合は null。
10. `distance` は滑走可能距離の文字列、`distanceM` は距離のメートル整数（不明は -1）。読み取れない場合は null。
11. `courseWidth` はコース幅の文字列。読み取れない場合は null。
12. `slopeNote` は滑走範囲・運行リフト・雪質・注意点（ブッシュ、小石、雪薄、規制、オープン予定日など）を160文字以内の日本語で要約。最新状況が本文に見当たらない場合は null。
13. `foundInfo` は本文から現在の営業状況・積雪・コース・リフトのいずれかを確認できた場合 true、メニュー等しかなく最新状況が取れなかった場合 false。

【出力形式】
入力された全スキー場分のオブジェクトを含むJSON配列のみを返してください（説明文不要）。
各要素のキー:
"id", "foundInfo", "status", "snowDepth", "snowCm", "courses", "openCourses", "lifts", "openLifts", "totalLifts", "distance", "distanceM", "courseWidth", "slopeNote"

{joined_blocks}
"""


def build_grounding_prompt(resort: dict[str, Any]) -> str:
    now_str = now_jst_str()
    return f"""日本のスキー場の最新の公式営業状況をGoogle検索で確認し、JSONオブジェクト1件のみで返してください。
現在時刻（日本時間）は {now_str} です。

対象スキー場:
- id: {resort["id"]}
- 名称: {resort["name"]}
- 都道府県・エリア: {resort.get("pref", "")} {resort.get("subArea", "")}
- 全コース数目安: {resort.get("totalCourses")}
- 公式サイトURL: {resort.get("officialUrl", "")}

【絶対ルール】
1. 確認できなかった項目は推測せず必ず null にしてください。
2. `status` は "full" / "partial" / "prep" / null のいずれか。
   ※すでに今シーズンオープン済みで営業時間外や強風で一時運休しているだけのケースは "prep" にせず "partial" または null にしてください。"prep" はシーズンオープン前・積雪不足によるオープン延期/休止・今季営業休止のみです。
3. `snowCm` は整数（0〜1000、未発表は -1、不明は null）。
4. `openCourses` は整数（営業中なのに本数不明なら 0 ではなく null）。`courses` は "5 / 12コース" のように openCourses と整合する文字列にしてください。
5. `openLifts` は運行中のリフト・ゴンドラ基数の整数（不明は null）、`totalLifts` は総リフト基数の整数（不明は null）、`lifts` は "4 / 6基" 等の表示文字列（不明は null）。
6. `distanceM` はメートル整数（未発表は -1、不明は null）。
7. `slopeNote` は確認できた滑走状況・運行リフト・雪質・オープン予定・路面注意を160文字以内の日本語で記載（不明は null）。
8. `foundInfo` は最新情報が確認できた場合 true、確認できなかった場合 false。

【出力形式（JSONのみ、マークダウンや前置き不要）】
{{
  "id": "{resort["id"]}",
  "foundInfo": true,
  "status": null,
  "snowDepth": null,
  "snowCm": null,
  "courses": null,
  "openCourses": null,
  "lifts": null,
  "openLifts": null,
  "totalLifts": null,
  "distance": null,
  "distanceM": null,
  "courseWidth": null,
  "slopeNote": null
}}
"""


def is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def coerce_int(val: Any) -> int | None:
    if is_valid_int(val):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    return None


def extract_leading_course_count(courses_str: str) -> int | None:
    m = re.match(r"^\s*(\d+)\s*(?:/|コース|本)", courses_str)
    if m:
        return int(m.group(1))
    return None


def validate_and_apply_update(
    existing: dict[str, Any],
    extracted: dict[str, Any] | None,
    checked_at_str: str,
) -> tuple[dict[str, Any], bool, list[str]]:
    """
    Validate extracted fields strictly and merge into a copy of existing resort.
    Returns (updated_resort, succeeded, warnings).
    Protected fields are never overwritten.
    """
    updated = copy.deepcopy(existing)
    warnings: list[str] = []

    if not isinstance(extracted, dict):
        return updated, False, warnings

    if extracted.get("foundInfo") is False:
        return updated, False, warnings

    applied_core_fields = 0

    total_courses = existing.get("totalCourses")
    raw_status = extracted.get("status")
    raw_open = coerce_int(extracted.get("openCourses"))
    raw_open_lifts = coerce_int(extracted.get("openLifts"))
    raw_total_lifts = coerce_int(extracted.get("totalLifts"))
    raw_note_str = str(extracted.get("slopeNote") or "").strip()

    # 1. status (with guard against off-hours / temporary suspension misclassified as prep)
    if raw_status is not None:
        if isinstance(raw_status, str) and raw_status in VALID_STATUSES:
            resolved_status: str | None = raw_status
            if raw_status == "prep":
                has_positive_open = (raw_open is not None and raw_open > 0) or (
                    raw_open_lifts is not None and raw_open_lifts > 0
                )
                note_has_open = bool(raw_note_str and OPEN_EVIDENCE_RE.search(raw_note_str))
                note_has_true_prep = bool(raw_note_str and TRUE_PREP_EVIDENCE_RE.search(raw_note_str))
                existing_was_open = existing.get("status") in ("full", "partial")

                if has_positive_open:
                    resolved_status = "partial"
                    warnings.append(f"{existing['id']}: prep overridden to partial (open courses/lifts > 0)")
                elif note_has_open and not note_has_true_prep:
                    resolved_status = existing.get("status") if existing_was_open else "partial"
                    warnings.append(f"{existing['id']}: false prep blocked by open evidence in slopeNote")
                elif existing_was_open and not note_has_true_prep:
                    resolved_status = None
                    warnings.append(f"{existing['id']}: unverified downgrade to prep blocked (kept {existing.get('status')})")

            if resolved_status is not None:
                updated["status"] = resolved_status
                applied_core_fields += 1
        else:
            warnings.append(f"{existing['id']}: invalid status discarded")

    # 2. snowCm & snowDepth (keep consistent pair; never overwrite with mismatched pair)
    raw_snow_cm = extracted.get("snowCm")
    raw_snow_depth = extracted.get("snowDepth")
    snow_cm_valid = False
    if raw_snow_cm is not None:
        cm_val = coerce_int(raw_snow_cm)
        if cm_val is not None and -1 <= cm_val <= 1000:
            if cm_val >= 0:
                updated["snowCm"] = cm_val
                snow_cm_valid = True
                applied_core_fields += 1
                if isinstance(raw_snow_depth, str) and raw_snow_depth.strip():
                    updated["snowDepth"] = raw_snow_depth.strip()
                else:
                    updated["snowDepth"] = f"約{cm_val}cm"
            elif isinstance(raw_snow_depth, str) and raw_snow_depth.strip() == UNCONFIRMED:
                updated["snowCm"] = -1
                updated["snowDepth"] = UNCONFIRMED
                snow_cm_valid = True
        else:
            warnings.append(f"{existing['id']}: abnormal snowCm discarded")
    elif isinstance(raw_snow_depth, str) and raw_snow_depth.strip():
        depth_str = raw_snow_depth.strip()
        m_cm = re.search(r"(\d+)\s*cm", depth_str, flags=re.IGNORECASE)
        if m_cm:
            parsed_cm = int(m_cm.group(1))
            if 0 <= parsed_cm <= 1000:
                updated["snowDepth"] = depth_str
                updated["snowCm"] = parsed_cm
                snow_cm_valid = True
                applied_core_fields += 1
            else:
                warnings.append(f"{existing['id']}: abnormal parsed snowDepth discarded")
        elif depth_str == UNCONFIRMED and existing.get("snowDepth") == UNCONFIRMED:
            updated["snowDepth"] = UNCONFIRMED
            updated["snowCm"] = -1
            snow_cm_valid = True

    # 3. openCourses & courses
    raw_courses = extracted.get("courses")
    open_courses_valid = False
    if raw_open is not None:
        max_allowed = total_courses if (is_valid_int(total_courses) and total_courses > 0) else 300
        if 0 <= raw_open <= max_allowed:
            # Never apply openCourses=0 to an open (partial/full) resort
            if raw_open == 0 and updated.get("status") in ("partial", "full"):
                warnings.append(f"{existing['id']}: ignored openCourses=0 for open resort")
            else:
                updated["openCourses"] = raw_open
                open_courses_valid = True
                applied_core_fields += 1
                if "openCoursesMax" in updated:
                    del updated["openCoursesMax"]
        else:
            warnings.append(f"{existing['id']}: invalid openCourses discarded")

    if isinstance(raw_courses, str) and raw_courses.strip():
        cleaned_courses = raw_courses.strip()
        if not (updated.get("status") in ("partial", "full") and STALE_COURSE_TEXT_RE.search(cleaned_courses)):
            updated["courses"] = cleaned_courses
            if not open_courses_valid:
                applied_core_fields += 1

    # 4. totalLifts, openLifts, lifts (additive schema; backward compatible)
    lifts_valid = False
    raw_lifts = extracted.get("lifts")
    has_lift_evidence = (
        raw_open_lifts is not None
        or (isinstance(raw_lifts, str) and raw_lifts.strip() not in ("", UNCONFIRMED))
    )
    if raw_total_lifts is not None and has_lift_evidence:
        if 1 <= raw_total_lifts <= 100:
            updated["totalLifts"] = raw_total_lifts
        else:
            warnings.append(f"{existing['id']}: invalid totalLifts discarded")

    effective_total_lifts = updated.get("totalLifts")
    if raw_open_lifts is not None:
        max_lifts = (
            effective_total_lifts
            if (is_valid_int(effective_total_lifts) and effective_total_lifts > 0)
            else 100
        )
        if 0 <= raw_open_lifts <= max_lifts:
            if raw_open_lifts == 0 and updated.get("status") in ("partial", "full"):
                warnings.append(f"{existing['id']}: ignored openLifts=0 for open resort")
            else:
                updated["openLifts"] = raw_open_lifts
                lifts_valid = True
                applied_core_fields += 1
        else:
            warnings.append(f"{existing['id']}: invalid openLifts discarded")

    if isinstance(raw_lifts, str) and raw_lifts.strip():
        cleaned_lifts = raw_lifts.strip()
        is_zero_lifts_str = bool(re.match(r"^0\s*(?:/|基|本)", cleaned_lifts))
        if not (updated.get("status") in ("partial", "full") and is_zero_lifts_str):
            updated["lifts"] = cleaned_lifts
            if not lifts_valid and cleaned_lifts != UNCONFIRMED:
                lifts_valid = True
                applied_core_fields += 1

    # Sync lifts display string with openLifts/totalLifts if needed
    cur_open_lifts = updated.get("openLifts")
    if updated.get("status") in ("partial", "full") and cur_open_lifts == 0:
        updated["openLifts"] = None
        cur_open_lifts = None

    if is_valid_int(cur_open_lifts) and cur_open_lifts > 0:
        cur_lifts_str = str(updated.get("lifts") or "").strip()
        if (
            not cur_lifts_str
            or cur_lifts_str == UNCONFIRMED
            or re.match(r"^0\s*(?:/|基|本)", cur_lifts_str)
            or re.match(r"^\d+$", cur_lifts_str)
        ):
            if is_valid_int(effective_total_lifts) and effective_total_lifts > 0:
                updated["lifts"] = f"{cur_open_lifts} / {effective_total_lifts}基"
            else:
                updated["lifts"] = f"{cur_open_lifts}基運行"
    elif updated.get("status") == "prep":
        if is_valid_int(effective_total_lifts) and effective_total_lifts > 0:
            updated["openLifts"] = 0
            if not updated.get("lifts") or updated.get("lifts") == UNCONFIRMED:
                updated["lifts"] = f"0 / {effective_total_lifts}基"

    # 5. distanceM & distance
    raw_dist_m = extracted.get("distanceM")
    raw_dist = extracted.get("distance")
    if raw_dist_m is not None:
        dist_val = coerce_int(raw_dist_m)
        if dist_val is not None and -1 <= dist_val <= 30000:
            if dist_val > 0:
                updated["distanceM"] = dist_val
                if isinstance(raw_dist, str) and raw_dist.strip():
                    updated["distance"] = raw_dist.strip()
                else:
                    updated["distance"] = f"約{dist_val}m"
            elif dist_val == -1 and existing.get("distanceM", -1) == -1:
                updated["distanceM"] = -1
                if isinstance(raw_dist, str) and raw_dist.strip() == UNCONFIRMED:
                    updated["distance"] = UNCONFIRMED
        else:
            warnings.append(f"{existing['id']}: abnormal distanceM discarded")
    elif isinstance(raw_dist, str) and raw_dist.strip() and raw_dist.strip() != UNCONFIRMED:
        updated["distance"] = raw_dist.strip()

    # 6. courseWidth
    raw_width = extracted.get("courseWidth")
    if isinstance(raw_width, str) and raw_width.strip():
        if raw_width.strip() != UNCONFIRMED or existing.get("courseWidth") == UNCONFIRMED:
            updated["courseWidth"] = raw_width.strip()

    # 7. slopeNote
    if raw_note_str:
        updated["slopeNote"] = raw_note_str[:220]
        applied_core_fields += 1

    # 8. Strict cross-field consistency normalization
    cur_status = updated.get("status")
    cur_open = updated.get("openCourses")
    cur_courses_str_pre = str(updated.get("courses") or "").strip()
    cur_note_str = str(updated.get("slopeNote") or "").strip()

    # 8a-0. Rescue stale prep status if courses/slopeNote clearly prove open operation
    if cur_status == "prep":
        lead_c = extract_leading_course_count(cur_courses_str_pre)
        note_proves_open = bool(
            cur_note_str
            and OPEN_EVIDENCE_RE.search(cur_note_str)
            and not TRUE_PREP_EVIDENCE_RE.search(cur_note_str)
        )
        if (lead_c is not None and lead_c > 0) or note_proves_open:
            updated["status"] = "partial"
            cur_status = "partial"
            if (cur_open in (0, None)) and lead_c is not None and lead_c > 0:
                updated["openCourses"] = lead_c
                cur_open = lead_c
            warnings.append(f"{existing['id']}: rescued stale prep->partial from courses/slopeNote")

    # 8a. Never leave stale openCourses == 0 when resort is partial/full
    if cur_status in ("partial", "full") and cur_open == 0:
        updated["openCourses"] = None
        cur_open = None

    # 8b. Fix full vs openCourses < totalCourses contradiction
    if cur_status == "full" and is_valid_int(total_courses) and total_courses > 0:
        if is_valid_int(cur_open) and 0 < cur_open < total_courses:
            updated["status"] = "partial"
            cur_status = "partial"
            warnings.append(
                f"{existing['id']}: downgraded full->partial ({cur_open}/{total_courses} courses)"
            )
        elif cur_open is None:
            updated["openCourses"] = total_courses
            cur_open = total_courses

    # 8c. If status is prep and openCourses wasn't explicitly set, normalize to 0
    if cur_status == "prep":
        if cur_open not in (0, None):
            updated["openCourses"] = 0
            cur_open = 0

    # 8d. Keep courses display string synchronized with status & openCourses
    cur_courses_str = str(updated.get("courses") or "").strip()
    if cur_status in ("partial", "full"):
        if is_valid_int(cur_open) and cur_open > 0:
            leading_num = extract_leading_course_count(cur_courses_str)
            has_total = is_valid_int(total_courses) and total_courses > 0
            needs_sync = (
                not cur_courses_str
                or bool(STALE_COURSE_TEXT_RE.search(cur_courses_str))
                or (has_total and leading_num != cur_open)
                or (not has_total and leading_num is not None and leading_num != cur_open)
            )
            if needs_sync:
                if has_total:
                    updated["courses"] = f"{cur_open} / {total_courses}コース"
                else:
                    updated["courses"] = f"{cur_open}コース開放"
        else:
            # Open resort with unknown course count: wipe stale "0 / Nコース" or "オープン延期中"
            if not cur_courses_str or STALE_COURSE_TEXT_RE.search(cur_courses_str):
                if is_valid_int(total_courses) and total_courses > 0:
                    updated["courses"] = f"一部 / {total_courses}コース"
                else:
                    updated["courses"] = "一部滑走可"

    succeeded = applied_core_fields > 0 and (
        extracted.get("status") in VALID_STATUSES
        or snow_cm_valid
        or open_courses_valid
        or lifts_valid
        or bool(raw_note_str)
    )
    if succeeded:
        updated["checkedAt"] = checked_at_str

    return updated, succeeded, warnings


def normalize_existing_resort(resort: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Repair any pre-existing contradictions even when a resort keeps previous values."""
    fixed = copy.deepcopy(resort)
    fixes: list[str] = []
    status = fixed.get("status")
    total_courses = fixed.get("totalCourses")
    open_c = fixed.get("openCourses")
    courses_str = str(fixed.get("courses") or "").strip()
    note_str = str(fixed.get("slopeNote") or "").strip()

    if status == "prep":
        lead_c = extract_leading_course_count(courses_str)
        note_proves_open = bool(
            note_str
            and OPEN_EVIDENCE_RE.search(note_str)
            and not TRUE_PREP_EVIDENCE_RE.search(note_str)
        )
        if (lead_c is not None and lead_c > 0) or note_proves_open:
            fixed["status"] = "partial"
            status = "partial"
            if (open_c in (0, None)) and lead_c is not None and lead_c > 0:
                fixed["openCourses"] = lead_c
                open_c = lead_c
            fixes.append(f"{fixed['id']}: rescued stale prep->partial")

    if status in ("partial", "full") and open_c == 0:
        fixed["openCourses"] = None
        open_c = None
        fixes.append(f"{fixed['id']}: cleared stale openCourses=0")

    if status == "full" and is_valid_int(open_c) and is_valid_int(total_courses) and total_courses > 0:
        if 0 < open_c < total_courses:
            fixed["status"] = "partial"
            status = "partial"
            fixes.append(f"{fixed['id']}: normalized full->partial ({open_c}/{total_courses})")

    if status in ("partial", "full"):
        if is_valid_int(open_c) and open_c > 0:
            leading_num = extract_leading_course_count(courses_str)
            has_total = is_valid_int(total_courses) and total_courses > 0
            if (
                not courses_str
                or STALE_COURSE_TEXT_RE.search(courses_str)
                or (has_total and leading_num != open_c)
                or (not has_total and leading_num is not None and leading_num != open_c)
            ):
                fixed["courses"] = (
                    f"{open_c} / {total_courses}コース"
                    if has_total
                    else f"{open_c}コース開放"
                )
                fixes.append(f"{fixed['id']}: synced courses display string")
        elif not courses_str or STALE_COURSE_TEXT_RE.search(courses_str):
            fixed["courses"] = (
                f"一部 / {total_courses}コース"
                if (is_valid_int(total_courses) and total_courses > 0)
                else "一部滑走可"
            )
            fixes.append(f"{fixed['id']}: replaced stale 0-course string for open resort")

    return fixed, fixes


def needs_grounding_fallback(
    existing: dict[str, Any],
    extracted: dict[str, Any] | None,
) -> tuple[bool, int]:
    """Return (needs_fallback, priority_score). Higher priority is grounded first."""
    if not isinstance(extracted, dict):
        return True, 100
    if extracted.get("foundInfo") is False:
        return True, 90

    raw_status = extracted.get("status")
    has_status = raw_status in VALID_STATUSES
    if not has_status:
        return True, 85

    # Suspicious downgrade to prep or contradictory prep note -> verify via Google Search
    raw_note = str(extracted.get("slopeNote") or "")
    if raw_status == "prep" and (
        existing.get("status") in ("full", "partial")
        or (OPEN_EVIDENCE_RE.search(raw_note) and not TRUE_PREP_EVIDENCE_RE.search(raw_note))
    ):
        return True, 95

    raw_open = coerce_int(extracted.get("openCourses"))
    raw_open_lifts = coerce_int(extracted.get("openLifts"))
    has_snow = (
        is_valid_int(extracted.get("snowCm")) and 0 <= extracted["snowCm"] <= 1000
    ) or (
        isinstance(extracted.get("snowDepth"), str)
        and extracted["snowDepth"].strip() not in ("", UNCONFIRMED)
    )
    has_courses = raw_open is not None and raw_open > 0
    has_lifts = raw_open_lifts is not None and raw_open_lifts > 0

    if raw_status != "prep":
        if raw_open == 0:
            return True, 80
        if not has_courses and not has_lifts:
            return True, 70
        if not has_courses and not has_snow:
            return True, 65
        total_c = existing.get("totalCourses")
        if raw_open == 1 and is_valid_int(total_c) and total_c >= 20 and not has_lifts:
            return True, 62
        if not has_courses:
            return True, 50
        if not has_snow:
            return True, 40

    return False, 0


def call_gemini_batch(
    client: genai.Client,
    model: str,
    batch_items: list[tuple[dict[str, Any], str]],
    api_key: str,
) -> dict[str, dict[str, Any]]:
    prompt = build_batch_prompt(batch_items)
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        parsed = extract_json_from_text(response.text or "")
        if isinstance(parsed, dict) and isinstance(parsed.get("resorts"), list):
            parsed = parsed["resorts"]
        if not isinstance(parsed, list):
            print("[WARN] Gemini batch response was not a JSON list.")
            return {}
        out: dict[str, dict[str, Any]] = {}
        for item in parsed:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                out[item["id"]] = item
        return out
    except Exception as err:
        print(f"[ERROR] Gemini batch call failed: {sanitize_error(err, api_key)}")
        return {}


def call_gemini_grounding(
    client: genai.Client,
    model: str,
    resort: dict[str, Any],
    api_key: str,
) -> dict[str, Any] | None:
    prompt = build_grounding_prompt(resort)
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.0,
            ),
        )
        parsed = extract_json_from_text(response.text or "")
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            return parsed[0]
        if isinstance(parsed, dict):
            return parsed
        return None
    except Exception as err:
        print(
            f"[ERROR] Grounding call failed for {resort['id']}: "
            f"{sanitize_error(err, api_key)}"
        )
        return None


def load_coords_cache() -> dict[str, dict[str, Any]]:
    if not COORDS_CACHE_PATH.exists():
        return {}
    try:
        data = json.loads(COORDS_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_coords_cache(cache: dict[str, dict[str, Any]]) -> None:
    COORDS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    COORDS_CACHE_PATH.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def is_in_pref_bounds(pref: str, lat: float, lng: float) -> bool:
    """Validate latitude/longitude against prefecture bounding box."""
    bounds = PREF_BOUNDS.get(pref)
    if not bounds:
        return 30.0 <= lat <= 46.0 and 128.0 <= lng <= 146.0
    min_lat, max_lat, min_lng, max_lng = bounds
    return min_lat <= lat <= max_lat and min_lng <= lng <= max_lng


def geocode_resort(resort: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve uncached resort coordinates via a single Open-Meteo query with strict bounds check."""
    name = str(resort.get("name", "")).strip()
    pref = str(resort.get("pref", "")).strip()
    clean_name = re.sub(r"[（(].*?[）)]", "", name).strip()
    if not clean_name or len(clean_name) < 2:
        return None

    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": clean_name,
                "count": 5,
                "language": "ja",
                "format": "json",
                "countryCode": "JP",
            },
            headers=HTTP_HEADERS,
            timeout=WEATHER_TIMEOUT,
        )
        if resp.status_code != 200:
            return None
        results = resp.json().get("results") or []
        for cand in results:
            lat = cand.get("latitude")
            lng = cand.get("longitude")
            if not (isinstance(lat, (int, float)) and isinstance(lng, (int, float))):
                continue
            lat_f = float(lat)
            lng_f = float(lng)
            if not is_in_pref_bounds(pref, lat_f, lng_f):
                continue
            admin1 = str(cand.get("admin1", ""))
            if pref and admin1 and pref not in admin1:
                continue
            return {
                "lat": round(lat_f, 5),
                "lng": round(lng_f, 5),
                "matchedName": str(cand.get("name", clean_name)),
            }
    except Exception:
        return None
    return None


def parse_open_meteo_daily(
    forecast_item: dict[str, Any],
    updated_at: str,
    today_iso: str | None = None,
) -> dict[str, Any] | None:
    """Convert a single Open-Meteo 7-day forecast object (past 2d + today + next 4d) into our schema."""
    if not isinstance(forecast_item, dict):
        return None
    daily = forecast_item.get("daily") or {}
    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    t_max = daily.get("temperature_2m_max") or []
    t_min = daily.get("temperature_2m_min") or []
    snows = daily.get("snowfall_sum") or []

    if not dates:
        return None

    target_today = today_iso or datetime.now(JST).strftime("%Y-%m-%d")
    if target_today in dates:
        today_idx = dates.index(target_today)
    else:
        today_idx = min(WEATHER_PAST_DAYS, len(dates) - 1)

    daily_entries: list[dict[str, Any]] = []
    for idx, date_str in enumerate(dates):
        offset_days = idx - today_idx
        raw_snow = snows[idx] if idx < len(snows) else None
        snow_cm = round(float(raw_snow), 1) if isinstance(raw_snow, (int, float)) else None
        daily_entries.append({
            "date": date_str,
            "offsetDays": offset_days,
            "isPast": offset_days < 0,
            "weatherCode": int(codes[idx]) if idx < len(codes) and codes[idx] is not None else None,
            "tempMax": round(float(t_max[idx]), 1) if idx < len(t_max) and t_max[idx] is not None else None,
            "tempMin": round(float(t_min[idx]), 1) if idx < len(t_min) and t_min[idx] is not None else None,
            "snowfallCm": snow_cm,
        })

    def to_legacy_day(entry: dict[str, Any] | None) -> dict[str, Any] | None:
        if not entry:
            return None
        return {
            "date": entry["date"],
            "weatherCode": entry["weatherCode"],
            "tempMax": entry["tempMax"],
            "tempMin": entry["tempMin"],
            "snowfallCm": entry["snowfallCm"] if entry["snowfallCm"] is not None else 0.0,
        }

    today_entry = daily_entries[today_idx] if 0 <= today_idx < len(daily_entries) else None
    tomorrow_entry = daily_entries[today_idx + 1] if (today_idx + 1) < len(daily_entries) else None

    today_w = to_legacy_day(today_entry)
    tomorrow_w = to_legacy_day(tomorrow_entry)

    total_snow_2d = 0.0
    for entry in (today_entry, tomorrow_entry):
        if entry and isinstance(entry.get("snowfallCm"), (int, float)):
            total_snow_2d += float(entry["snowfallCm"])

    past_snow_values = [
        float(entry["snowfallCm"])
        for entry in daily_entries
        if entry["offsetDays"] in (-2, -1) and isinstance(entry.get("snowfallCm"), (int, float))
    ]
    past_snow_2d = round(sum(past_snow_values), 1) if past_snow_values else 0.0

    return {
        "updatedAt": updated_at,
        "today": today_w,
        "tomorrow": tomorrow_w,
        "snowfall2dCm": round(total_snow_2d, 1),
        "snowfallPast2dCm": past_snow_2d,
        "daily": daily_entries,
    }


def fetch_open_meteo_weather(
    lat: float,
    lng: float,
    updated_at: str,
    today_iso: str | None = None,
) -> dict[str, Any] | None:
    """Fetch past 2 days + today + next 4 days daily weather/snowfall for a single coordinate."""
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lng,
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,snowfall_sum",
                "timezone": "Asia/Tokyo",
                "past_days": WEATHER_PAST_DAYS,
                "forecast_days": WEATHER_FORECAST_DAYS,
            },
            headers=HTTP_HEADERS,
            timeout=WEATHER_TIMEOUT,
        )
        if resp.status_code != 200:
            return None
        return parse_open_meteo_daily(resp.json(), updated_at, today_iso=today_iso)
    except Exception:
        return None


def fetch_open_meteo_batch(
    coord_items: list[tuple[int, float, float]],
    updated_at: str,
    today_iso: str | None = None,
) -> dict[int, dict[str, Any]]:
    """Fetch 7-day daily forecasts for a batch of coordinates in one Open-Meteo request."""
    if not coord_items:
        return {}
    lats = ",".join(str(lat) for _, lat, _ in coord_items)
    lngs = ",".join(str(lng) for _, _, lng in coord_items)
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lats,
                "longitude": lngs,
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,snowfall_sum",
                "timezone": "Asia/Tokyo",
                "past_days": WEATHER_PAST_DAYS,
                "forecast_days": WEATHER_FORECAST_DAYS,
            },
            headers=HTTP_HEADERS,
            timeout=WEATHER_TIMEOUT,
        )
        if resp.status_code != 200:
            return {}
        payload = resp.json()
        items_list = payload if isinstance(payload, list) else [payload]
        if len(items_list) != len(coord_items):
            return {}
        out: dict[int, dict[str, Any]] = {}
        for (idx, _, _), raw_item in zip(coord_items, items_list):
            parsed = parse_open_meteo_daily(raw_item, updated_at, today_iso=today_iso)
            if parsed:
                out[idx] = parsed
        return out
    except Exception:
        return {}


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    test_limit = parse_int_env("TEST_LIMIT", default=0, minimum=0)
    max_grounding = parse_int_env("MAX_GROUNDING_FALLBACKS", default=30, minimum=0)
    skip_weather = os.environ.get("SKIP_WEATHER", "").strip() == "1"

    if not RESORTS_JSON_PATH.exists():
        print(f"[ERROR] resorts.json not found at {RESORTS_JSON_PATH}", file=sys.stderr)
        return 1

    data = json.loads(RESORTS_JSON_PATH.read_text(encoding="utf-8"))
    resorts: list[dict[str, Any]] = data.get("resorts") or []
    if not isinstance(resorts, list) or not resorts:
        print("[ERROR] resorts.json contains no resorts.", file=sys.stderr)
        return 1

    total_count = len(resorts)
    target_count = min(test_limit, total_count) if test_limit > 0 else total_count
    target_indices = list(range(target_count))

    print(
        f"[INFO] Starting update: target={target_count}/{total_count}, "
        f"model={model}, max_grounding={max_grounding}, skip_weather={skip_weather}"
    )

    client = genai.Client(api_key=api_key)

    # 1. Fetch official HTML pages (+ up to 2 detail subpages) in parallel
    html_results: dict[int, tuple[bool, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(fetch_official_text, str(resorts[idx].get("officialUrl", ""))): idx
            for idx in target_indices
        }
        for fut in concurrent.futures.as_completed(future_map):
            idx = future_map[fut]
            try:
                html_results[idx] = fut.result()
            except Exception:
                html_results[idx] = (False, "")

    html_ok_indices = [idx for idx in target_indices if html_results.get(idx, (False, ""))[0]]
    html_fail_indices = [idx for idx in target_indices if idx not in html_ok_indices]

    # 2. Batch extract via Gemini
    extracted_by_id: dict[str, dict[str, Any]] = {}
    batch_errors = 0

    for start in range(0, len(html_ok_indices), BATCH_SIZE):
        chunk_indices = html_ok_indices[start : start + BATCH_SIZE]
        batch_items = [(resorts[idx], html_results[idx][1]) for idx in chunk_indices]
        batch_out = call_gemini_batch(client, model, batch_items, api_key)
        if not batch_out:
            batch_errors += 1
        extracted_by_id.update(batch_out)
        if start + BATCH_SIZE < len(html_ok_indices):
            time.sleep(1.0)

    # 3. Determine fallback candidates (prioritized) & run Google Search grounding up to cap
    scored_fallbacks: list[tuple[int, int]] = []
    for idx in target_indices:
        resort = resorts[idx]
        resort_id = resort["id"]
        if idx in html_fail_indices:
            scored_fallbacks.append((110, idx))
        else:
            needs_fb, prio = needs_grounding_fallback(resort, extracted_by_id.get(resort_id))
            if needs_fb:
                scored_fallbacks.append((prio, idx))

    scored_fallbacks.sort(key=lambda item: (-item[0], item[1]))
    fallback_candidates = [idx for _, idx in scored_fallbacks]

    grounding_used = 0
    grounding_succeeded = 0
    grounding_errors = 0

    for idx in fallback_candidates:
        if grounding_used >= max_grounding:
            break
        grounding_used += 1
        resort = resorts[idx]
        grounded = call_gemini_grounding(client, model, resort, api_key)
        if isinstance(grounded, dict) and grounded.get("foundInfo") is not False:
            merged = dict(extracted_by_id.get(resort["id"]) or {})
            for k, v in grounded.items():
                if v is not None:
                    merged[k] = v
            merged["foundInfo"] = True
            extracted_by_id[resort["id"]] = merged
            grounding_succeeded += 1
        else:
            grounding_errors += 1
        time.sleep(0.8)

    # 4. Validate and apply updates strictly (+ repair any pre-existing contradictions)
    checked_at_str = now_jst_str()
    updated_count = 0
    kept_previous_count = 0
    lifts_populated_count = 0
    validation_warnings: list[str] = []

    for idx in target_indices:
        resort = resorts[idx]
        extracted = extracted_by_id.get(resort["id"])
        new_resort, ok, warns = validate_and_apply_update(resort, extracted, checked_at_str)
        validation_warnings.extend(warns)
        if not ok:
            new_resort, repair_warns = normalize_existing_resort(new_resort)
            validation_warnings.extend(repair_warns)
            kept_previous_count += 1
        else:
            updated_count += 1
        if new_resort.get("openLifts") is not None or (
            isinstance(new_resort.get("lifts"), str)
            and new_resort["lifts"].strip() not in ("", UNCONFIRMED)
        ):
            lifts_populated_count += 1
        resorts[idx] = new_resort

    # 5. Open-Meteo weather & snowfall forecast (batch + parallel fallback, fault-tolerant)
    weather_updated = 0
    coords_cache_dirty = False
    if not skip_weather:
        coords_cache = load_coords_cache()
        weather_time = now_jst_str()
        today_iso = datetime.now(JST).strftime("%Y-%m-%d")
        valid_coord_items: list[tuple[int, float, float]] = []

        for idx in target_indices:
            resort = resorts[idx]
            rid = resort["id"]
            pref = str(resort.get("pref", "")).strip()
            coord = coords_cache.get(rid)
            if (
                coord
                and isinstance(coord.get("lat"), (int, float))
                and isinstance(coord.get("lng"), (int, float))
            ):
                if is_in_pref_bounds(pref, float(coord["lat"]), float(coord["lng"])):
                    valid_coord_items.append((idx, float(coord["lat"]), float(coord["lng"])))
                    continue
            new_coord = geocode_resort(resort)
            if new_coord:
                coords_cache[rid] = new_coord
                coords_cache_dirty = True
                valid_coord_items.append((idx, float(new_coord["lat"]), float(new_coord["lng"])))

        if coords_cache_dirty:
            save_coords_cache(coords_cache)

        weather_by_idx: dict[int, dict[str, Any]] = {}
        fallback_items: list[tuple[int, float, float]] = []

        chunks = [
            valid_coord_items[i : i + WEATHER_BATCH_SIZE]
            for i in range(0, len(valid_coord_items), WEATHER_BATCH_SIZE)
        ]
        if chunks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=WEATHER_MAX_WORKERS) as executor:
                future_map = {
                    executor.submit(fetch_open_meteo_batch, chunk, weather_time, today_iso): chunk
                    for chunk in chunks
                }
                for fut in concurrent.futures.as_completed(future_map):
                    chunk = future_map[fut]
                    try:
                        batch_res = fut.result()
                    except Exception:
                        batch_res = {}
                    if batch_res:
                        weather_by_idx.update(batch_res)
                    else:
                        fallback_items.extend(chunk)

        if fallback_items:
            with concurrent.futures.ThreadPoolExecutor(max_workers=WEATHER_MAX_WORKERS) as executor:
                future_map = {
                    executor.submit(fetch_open_meteo_weather, lat, lng, weather_time, today_iso): idx
                    for idx, lat, lng in fallback_items
                }
                for fut in concurrent.futures.as_completed(future_map):
                    idx = future_map[fut]
                    try:
                        w_obj = fut.result()
                    except Exception:
                        w_obj = None
                    if w_obj:
                        weather_by_idx[idx] = w_obj

        for idx, weather_obj in weather_by_idx.items():
            resorts[idx]["weather"] = weather_obj
            weather_updated += 1

    # 6. Save updated resorts.json
    data["fetchedAt"] = now_jst_str()
    data["resorts"] = resorts
    RESORTS_JSON_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    total_errors = batch_errors + grounding_errors
    print("=== Update Summary ===")
    print(f"Target resorts          : {target_count} / {total_count}")
    print(f"HTML fetch succeeded    : {len(html_ok_indices)}")
    print(f"HTML fetch failed       : {len(html_fail_indices)}")
    print(f"Fallback candidates     : {len(fallback_candidates)}")
    print(f"Grounding fallbacks     : {grounding_succeeded} / {grounding_used} (cap={max_grounding})")
    print(f"Updated resorts         : {updated_count}")
    print(f"Kept previous values    : {kept_previous_count}")
    print(f"Lifts populated         : {lifts_populated_count}")
    print(f"Weather updated         : {weather_updated} (skipped={skip_weather})")
    print(f"Validation warnings     : {len(validation_warnings)}")
    print(f"API/Batch errors        : {total_errors}")
    print(f"fetchedAt               : {data['fetchedAt']}")
    if validation_warnings:
        for w in validation_warnings[:30]:
            print(f"  [WARN] {w}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
