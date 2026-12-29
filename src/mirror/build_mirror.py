#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


API_URL = "https://civitai.red/api/v1/models"
DEFAULT_PARAMS = {
    "types": "LORA",
    "baseModels": "ZImageTurbo",
    "sort": "Highest Rated",
    "limit": 100,
    "nsfw": "true",
}


def read_token(cli_token: str, token_file: str) -> str:
    if cli_token:
        return cli_token.strip()

    env_token = os.getenv("CIVITAI_TOKEN", "").strip()
    if env_token:
        return env_token

    if token_file:
        path = Path(token_file)
        if path.exists():
            return path.read_text(encoding="utf-8").strip()

    return ""


def build_headers(token: str) -> Dict[str, str]:
    headers = {
        "User-Agent": "civitai-mirror/1.0 (+github-actions)",
        "Accept": "application/json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_json(url: str, headers: Dict[str, str], timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def crawl_all(headers: Dict[str, str], pause_seconds: float, max_pages: int) -> Tuple[List[dict], dict]:
    all_items: List[dict] = []
    next_page_url = None
    page = 1
    pages_fetched = 0
    seen_urls = set()

    while True:
        if next_page_url:
            url = next_page_url
        else:
            params = dict(DEFAULT_PARAMS)
            params["page"] = page
            url = f"{API_URL}?{urllib.parse.urlencode(params)}"

        if url in seen_urls:
            print(f"Pagination loop detected at: {url}")
            break
        seen_urls.add(url)

        print(f"Fetching page {page}: {url}")
        data = fetch_json(url, headers=headers)
        pages_fetched += 1
        items = data.get("items", [])
        if not items:
            break

        all_items.extend(items)

        next_page_url = (data.get("metadata") or {}).get("nextPage")
        if not next_page_url:
            break

        if max_pages > 0 and pages_fetched >= max_pages:
            print(f"Reached max pages limit: {max_pages}")
            break

        page += 1
        if pause_seconds > 0:
            time.sleep(pause_seconds)

    crawl_meta = {
        "pages_fetched": pages_fetched,
        "models_fetched": len(all_items),
        "stopped_at": datetime.now(timezone.utc).isoformat(),
    }
    return all_items, crawl_meta


def _pick_thumbnail(version: dict) -> str:
    images = version.get("images") or []
    if not images:
        return ""
    raw = images[0].get("url") or ""
    # Civitai now returns original=true URLs; ask the CDN for a 450px
    # derivative instead of shipping full-size covers to old hardware.
    # Video covers need anim=false or the "thumbnail" is an mp4.
    if "original=true" in raw:
        params = "anim=false,width=450" if raw.split("?")[0].endswith(".mp4") else "width=450"
        return raw.replace("original=true", params)
    if "width=" in raw:
        return re.sub(r"width=\d+", "width=450", raw)
    return raw


def _pick_primary_file(version: dict) -> dict:
    files = version.get("files") or []
    for f in files:
        if f.get("primary"):
            return f
    return files[0] if files else {}


def _load_tag_aliases() -> dict:
    path = Path(__file__).with_name("tag_aliases.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {k: v for k, v in data.items() if not k.startswith("_")}


TAG_ALIASES = _load_tag_aliases()


def canonical_tags(tags: List[str]) -> List[str]:
    """Translation layer beside Civitai's tags, never instead of them.
    Alias map is curated/readable; null quarantines creator/spam/filler;
    tags over 35 chars are pasted prompts, not tags, and stay raw-only."""
    out: List[str] = []
    seen = set()
    for tag in tags or []:
        key = str(tag).strip().lower()
        if not key or len(key) > 35:
            continue
        canon = TAG_ALIASES.get(key, key)
        if not canon or canon in seen:
            continue
        seen.add(canon)
        out.append(canon)
    return out


def normalize_records(items: List[dict]) -> List[dict]:
    by_version_id: Dict[int, dict] = {}

    for item in items:
        model_id = item.get("id")
        versions = item.get("modelVersions") or []
        for version in versions:
            version_id = version.get("id")
            if not version_id:
                continue

            primary_file = _pick_primary_file(version)
            hashes = primary_file.get("hashes") or {}

            record = {
                "model_id": model_id,
                "version_id": version_id,
                "name": item.get("name") or "",
                "version_name": version.get("name") or "",
                "creator_username": (item.get("creator") or {}).get("username") or "Unknown",
                "type": item.get("type") or "",
                "base_model": version.get("baseModel") or "",
                "base_model_type": version.get("baseModelType") or "",
                "nsfw": bool(item.get("nsfw")),
                "nsfw_level": item.get("nsfwLevel"),
                "published_at": version.get("publishedAt") or "",
                "description": (version.get("description") or item.get("description") or ""),
                "trigger_words": version.get("trainedWords") or [],
                "tags": item.get("tags") or [],
                "tags_canonical": canonical_tags(item.get("tags") or []),
                "thumbnail_url": _pick_thumbnail(version),
                "download_url": version.get("downloadUrl") or primary_file.get("downloadUrl") or "",
                # Civitai still hands out a downloadUrl for generation-only
                # versions (usageControl="Generation"); the download endpoint
                # then 401s. The list endpoint does not expose usageControl,
                # so enrich_usage_control() fills these in where it matters.
                "usage_control": version.get("usageControl"),
                "availability": version.get("availability"),
                "paid_access": bool(version.get("paidAccess")),
                "downloadable": None,
                "stats": item.get("stats") or {},
                "file": {
                    "name": primary_file.get("name") or "",
                    "type": primary_file.get("type") or "",
                    "size_kb": primary_file.get("sizeKB"),
                    "hashes": hashes,
                    "virus_scan_result": primary_file.get("virusScanResult"),
                    "pickle_scan_result": primary_file.get("pickleScanResult"),
                },
                "source_url": f"https://civitai.com/models/{model_id}?modelVersionId={version_id}",
            }

            by_version_id[version_id] = record

    records = list(by_version_id.values())
    records.sort(key=lambda r: (int(r["version_id"]), int(r["model_id"])))
    return records


VERSION_API_URL = "https://civitai.red/api/v1/model-versions"


def enrich_usage_control(records: List[dict], headers: Dict[str, str],
                         pause_seconds: float = 0.1, max_checks: int = 400) -> dict:
    """Mark generation-only versions (download prohibited, endpoint 401s).

    Only the per-version endpoint exposes usageControl; checking all ~11k
    versions every run is wasteful. A generation-only version can never
    accumulate downloads, so zero-download versions are the suspects, plus
    paid-access ones. Versions with downloads are downloadable by evidence.
    A creator flipping Download->Generation after downloads would be missed
    until downloads stop mattering; acceptable, and stated in the manifest.
    """
    checked = generation_only = 0
    for rec in records:
        downloads = (rec.get("stats") or {}).get("downloadCount") or 0
        if downloads > 0 and not rec.get("paid_access"):
            rec["downloadable"] = True
            continue
        if checked >= max_checks:
            continue
        checked += 1
        try:
            data = fetch_json(f"{VERSION_API_URL}/{rec['version_id']}", headers=headers)
        except Exception as exc:  # leave unknown; never fail the mirror on this
            print(f"usageControl check failed for {rec['version_id']}: {exc}")
            continue
        rec["usage_control"] = data.get("usageControl")
        rec["downloadable"] = rec["usage_control"] != "Generation"
        if not rec["downloadable"]:
            generation_only += 1
        if pause_seconds > 0:
            time.sleep(pause_seconds)
    print(f"usageControl: checked {checked}, generation-only {generation_only}")
    return {"usage_control_checked": checked, "generation_only": generation_only}


def stable_json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def shard_records(records: List[dict], shard_count: int) -> Dict[int, List[dict]]:
    shards: Dict[int, List[dict]] = {i: [] for i in range(shard_count)}
    for rec in records:
        idx = int(rec["version_id"]) % shard_count
        shards[idx].append(rec)
    return shards


def write_output(records: List[dict], out_dir: Path, shard_count: int, crawl_meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    shards = shard_records(records, shard_count)
    width = max(2, len(str(shard_count - 1)))

    shard_manifest = []
    for idx in range(shard_count):
        shard_name = f"{idx:0{width}d}.json"
        shard_path = shards_dir / shard_name
        payload = shards[idx]
        data = stable_json_bytes(payload)
        shard_path.write_bytes(data)
        shard_manifest.append(
            {
                "id": idx,
                "path": f"shards/{shard_name}",
                "count": len(payload),
                "bytes": len(data),
                "sha256": sha256_hex(data),
            }
        )

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records),
        "shard_count": shard_count,
        "crawl": crawl_meta,
        "shards": shard_manifest,
    }

    manifest_data = stable_json_bytes(manifest)
    (out_dir / "manifest.json").write_bytes(manifest_data)

    # Helpful for debugging and local inspection.
    (out_dir / "all.json").write_bytes(stable_json_bytes(records))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Civitai LoRA mirror JSON shards")
    parser.add_argument("--out-dir", default="site/data", help="Output directory")
    parser.add_argument("--shards", type=int, default=64, help="Number of deterministic shards")
    parser.add_argument("--pause", type=float, default=0.5, help="Pause between page requests")
    parser.add_argument("--max-pages", type=int, default=0, help="Optional page cap for test runs (0 = unlimited)")
    parser.add_argument("--token", default="", help="Civitai API token")
    parser.add_argument("--token-file", default="", help="Optional path to token file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.shards <= 0:
        raise ValueError("--shards must be > 0")

    token = read_token(args.token, args.token_file)
    headers = build_headers(token)

    items, crawl_meta = crawl_all(headers=headers, pause_seconds=args.pause, max_pages=args.max_pages)
    records = normalize_records(items)
    crawl_meta.update(enrich_usage_control(records, headers))

    write_output(records=records, out_dir=Path(args.out_dir), shard_count=args.shards, crawl_meta=crawl_meta)
    print(f"Mirror build complete. records={len(records)} shards={args.shards} out={args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
