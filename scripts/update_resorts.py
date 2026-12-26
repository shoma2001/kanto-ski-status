#!/usr/bin/env python3
"""Update resorts.json using official resort HTML + Gemini + Open-Meteo."""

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

import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

JST = timezone(timedelta(hours=9))
ROOT_DIR = Path(__file__).resolve().parent.parent
RESORTS_JSON_PATH = ROOT_DIR / "resorts.json"
COORDS_CACHE_PATH = ROOT_DIR / "scripts" / "coords_cache.json"

UNCONFIRMED = "未発表／公式要確認"
VALID_STATUSES = {"full", "partial", "prep"}
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
BATCH_SIZE = 12
HTTP_TIMEOUT = 15
WEATHER_TIMEOUT = 8
WEATHER_BATCH_SIZE = 25
WEATHER_MAX_WORKERS = 5
WEATHER_PAST_DAYS = 2
WEATHER_FORECAST_DAYS = 5
MAX_HTML_CHARS = 3500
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
        "Mozilla/5.0 (compatible; KantoSkiStatusBot/1.0; "
        "+https://shoma2001.github.io/kanto-ski-status/)"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ja,en-US;q=0.7,en;q=0.3",
}

RELEVANT_KEYWORDS = (
    "積雪",
    "滑走",
    "コース",
    "リフト",
    "ゲレンデ",
    "営業",
    "オープン",
    "運行",
    "休止",
    "延期",
    "cm",
    "距離",
    "コース幅",
    "幅",
    "ブッシュ",
    "規制",
    "コンディション",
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


def fetch_official_text(url: str) -> tuple[bool, str]:
    """Fetch official resort URL and extract trimmed readable text."""
    if not url or not url.startswith(("http://", "https://")):
        return False, ""
    try:
        resp = requests.get(
            url,
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT,
            allow_redirects=True,
        )
        if resp.status_code >= 400:
            return False, ""

        content_type = resp.headers.get("Content-Type", "").lower()
        if content_type and "html" not in content_type and "text" not in content_type and "xml" not in content_type:
            return False, ""

        if not resp.encoding or resp.encoding.lower() in ("iso-8859-1", "latin-1"):
            resp.encoding = resp.apparent_encoding or "utf-8"

        html = resp.text
        if not html or len(html) < 50:
            return False, ""

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg", "iframe", "template"]):
            tag.decompose()

        raw_text = soup.get_text(separator="\n")
        lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in raw_text.splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            return False, ""

        head_chunks: list[str] = []
        head_len = 0
        for ln in lines:
            if head_len + len(ln) + 1 > 1600:
                break
            head_chunks.append(ln)
            head_len += len(ln) + 1

        keyword_chunks: list[str] = []
        seen = set(head_chunks)
        kw_len = 0
        for ln in lines:
            if ln in seen:
                continue
            low = ln.lower()
            if any(kw in ln or kw in low for kw in RELEVANT_KEYWORDS):
                if kw_len + len(ln) + 1 > (MAX_HTML_CHARS - head_len):
                    break
                keyword_chunks.append(ln)
                seen.add(ln)
                kw_len += len(ln) + 1

        combined = "\n".join(head_chunks + keyword_chunks).strip()
        if len(combined) > MAX_HTML_CHARS:
            combined = combined[:MAX_HTML_CHARS]
        return (len(combined) >= 30), combined
    except Exception:
        return False, ""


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
    today = today_jst_str()
    payload_blocks: list[str] = []
    for resort, html_text in batch_items:
        meta = {
            "id": resort["id"],
            "name": resort["name"],
            "pref": resort.get("pref", ""),
            "totalCourses": resort.get("totalCourses"),
            "previousStatus": resort.get("status"),
            "previousSnowDepth": resort.get("snowDepth"),
            "previousCourses": resort.get("courses"),
        }
        payload_blocks.append(
            f"=== RESORT: {json.dumps(meta, ensure_ascii=False)} ===\n{html_text}"
        )

    joined_blocks = "\n\n".join(payload_blocks)
    return f"""あなたは日本のスキー場公式ゲレンデ情報の厳密なデータ抽出アシスタントです。
今日の日付（日本時間）は {today} です。

以下の各スキー場の公式サイトHTML抽出テキストから、確認できる最新情報のみをJSON配列で抽出してください。

【絶対ルール】
1. HTML本文に明記されていない項目は推測で埋めず、必ず null を返してください。
2. `status` は以下の3値のみ許可します（判断できない場合は null）:
   - "full": 全面滑走可（全コース滑走可）
   - "partial": 一部滑走可（1コース以上滑走可だが全面ではない）
   - "prep": 準備中・営業前・積雪不足で滑走不可・営業休止
3. `snowCm` は積雪量の数値（cm、整数、0〜1000）。不明・未発表なら -1、テキストから読み取れない場合は null。
4. `snowDepth` は表示用文字列（例: "約60cm", "120cm", "{UNCONFIRMED}"）。読み取れない場合は null。
5. `openCourses` は開放コース数の整数（0以上、totalCourses以下）。読み取れない場合は null。
6. `courses` は表示用文字列（例: "5 / 12コース", "0 / 16コース（オープン延期中）"）。読み取れない場合は null。
7. `distance` は滑走可能距離の文字列、`distanceM` は距離のメートル整数（不明は -1）。読み取れない場合は null。
8. `courseWidth` はコース幅の文字列。読み取れない場合は null。
9. `slopeNote` は滑走範囲・雪質・注意点（ブッシュ、小石、雪薄、規制、オープン予定日など）を150文字以内の日本語で要約。最新状況が本文に見当たらない場合は null。
10. `foundInfo` は本文から現在の営業状況・積雪・コースのいずれかを確認できた場合 true、トップメニュー等しかなく最新状況が取れなかった場合 false。

【出力形式】
入力された全スキー場分のオブジェクトを含むJSON配列のみを返してください（説明文不要）。
各要素のキー:
"id", "foundInfo", "status", "snowDepth", "snowCm", "courses", "openCourses", "distance", "distanceM", "courseWidth", "slopeNote"

{joined_blocks}
"""


def build_grounding_prompt(resort: dict[str, Any]) -> str:
    today = today_jst_str()
    return f"""日本のスキー場の最新の公式営業状況をGoogle検索で確認し、JSONオブジェクト1件のみで返してください。
今日の日付（日本時間）は {today} です。

対象スキー場:
- id: {resort["id"]}
- 名称: {resort["name"]}
- 都道府県・エリア: {resort.get("pref", "")} {resort.get("subArea", "")}
- 全コース数目安: {resort.get("totalCourses")}
- 公式サイトURL: {resort.get("officialUrl", "")}

【絶対ルール】
1. 確認できなかった項目は推測せず必ず null にしてください。
2. `status` は "full" / "partial" / "prep" / null のいずれか。
3. `snowCm` は整数（0〜1000、未発表は -1、不明は null）。
4. `openCourses` は整数（0以上、全コース数以下、不明は null）。
5. `distanceM` はメートル整数（未発表は -1、不明は null）。
6. `slopeNote` は確認できた滑走状況・オープン予定・路面注意を150文字以内の日本語で記載（不明は null）。
7. `foundInfo` は最新情報が確認できた場合 true、確認できなかった場合 false。

【出力形式（JSONのみ、マークダウンや前置き不要）】
{{
  "id": "{resort["id"]}",
  "foundInfo": true,
  "status": null,
  "snowDepth": null,
  "snowCm": null,
  "courses": null,
  "openCourses": null,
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

    # 1. status
    raw_status = extracted.get("status")
    if raw_status is not None:
        if isinstance(raw_status, str) and raw_status in VALID_STATUSES:
            updated["status"] = raw_status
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
    total_courses = existing.get("totalCourses")
    raw_open = extracted.get("openCourses")
    raw_courses = extracted.get("courses")
    open_courses_valid = False
    if raw_open is not None:
        open_val = coerce_int(raw_open)
        max_allowed = total_courses if (is_valid_int(total_courses) and total_courses > 0) else 300
        if open_val is not None and 0 <= open_val <= max_allowed:
            updated["openCourses"] = open_val
            open_courses_valid = True
            applied_core_fields += 1
            if "openCoursesMax" in updated:
                del updated["openCoursesMax"]
        else:
            warnings.append(f"{existing['id']}: invalid openCourses discarded")

    if isinstance(raw_courses, str) and raw_courses.strip():
        updated["courses"] = raw_courses.strip()
        if not open_courses_valid:
            applied_core_fields += 1

    # 4. distanceM & distance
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

    # 5. courseWidth
    raw_width = extracted.get("courseWidth")
    if isinstance(raw_width, str) and raw_width.strip():
        if raw_width.strip() != UNCONFIRMED or existing.get("courseWidth") == UNCONFIRMED:
            updated["courseWidth"] = raw_width.strip()

    # 6. slopeNote
    raw_note = extracted.get("slopeNote")
    if isinstance(raw_note, str) and raw_note.strip():
        updated["slopeNote"] = raw_note.strip()[:220]
        applied_core_fields += 1

    # Consistency check: if status became prep and openCourses wasn't explicitly > 0, keep safe
    if updated.get("status") == "prep" and raw_open is None and updated.get("openCourses") not in (0, None):
        if is_valid_int(existing.get("openCourses")) and existing.get("status") != "prep":
            updated["openCourses"] = 0

    succeeded = applied_core_fields > 0 and (
        extracted.get("status") in VALID_STATUSES
        or snow_cm_valid
        or open_courses_valid
        or bool(isinstance(raw_note, str) and raw_note.strip())
    )
    if succeeded:
        updated["checkedAt"] = checked_at_str

    return updated, succeeded, warnings


def needs_grounding_fallback(extracted: dict[str, Any] | None) -> bool:
    """Return True if HTML batch extraction missed key fields."""
    if not isinstance(extracted, dict):
        return True
    if extracted.get("foundInfo") is False:
        return True
    has_status = extracted.get("status") in VALID_STATUSES
    has_snow = (
        is_valid_int(extracted.get("snowCm")) and 0 <= extracted["snowCm"] <= 1000
    ) or (
        isinstance(extracted.get("snowDepth"), str)
        and extracted["snowDepth"].strip() not in ("", UNCONFIRMED)
    )
    has_courses = (
        is_valid_int(extracted.get("openCourses")) and extracted["openCourses"] >= 0
    ) or (
        isinstance(extracted.get("courses"), str)
        and extracted["courses"].strip() not in ("", UNCONFIRMED)
    )
    if not has_status:
        return True
    if extracted.get("status") != "prep" and not (has_snow or has_courses):
        return True
    return False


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
    max_grounding = parse_int_env("MAX_GROUNDING_FALLBACKS", default=15, minimum=0)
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

    # 1. Fetch official HTML pages in parallel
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

    # 2. Batch extract via Gemini (10-15 resorts per batch)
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

    # 3. Determine fallback candidates & run Google Search grounding up to cap
    fallback_candidates: list[int] = []
    for idx in target_indices:
        resort_id = resorts[idx]["id"]
        if idx in html_fail_indices:
            fallback_candidates.append(idx)
        elif needs_grounding_fallback(extracted_by_id.get(resort_id)):
            fallback_candidates.append(idx)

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

    # 4. Validate and apply updates strictly
    checked_at_str = now_jst_str()
    updated_count = 0
    kept_previous_count = 0
    validation_warnings: list[str] = []

    for idx in target_indices:
        resort = resorts[idx]
        extracted = extracted_by_id.get(resort["id"])
        new_resort, ok, warns = validate_and_apply_update(resort, extracted, checked_at_str)
        validation_warnings.extend(warns)
        resorts[idx] = new_resort
        if ok:
            updated_count += 1
        else:
            kept_previous_count += 1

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
            if coord and isinstance(coord.get("lat"), (int, float)) and isinstance(coord.get("lng"), (int, float)):
                if is_in_pref_bounds(pref, float(coord["lat"]), float(coord["lng"])):
                    valid_coord_items.append((idx, float(coord["lat"]), float(coord["lng"])))
                    continue
            # Uncached (or invalid cache): single fast bounded lookup, skip on miss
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

        # Lightweight parallel single-location fallback only if a batch chunk failed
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
    print(f"Grounding fallbacks     : {grounding_succeeded} / {grounding_used} (cap={max_grounding})")
    print(f"Updated resorts         : {updated_count}")
    print(f"Kept previous values    : {kept_previous_count}")
    print(f"Weather updated         : {weather_updated} (skipped={skip_weather})")
    print(f"Validation warnings     : {len(validation_warnings)}")
    print(f"API/Batch errors        : {total_errors}")
    print(f"fetchedAt               : {data['fetchedAt']}")
    if validation_warnings:
        for w in validation_warnings[:20]:
            print(f"  [WARN] {w}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
