#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

try:
    from .civitai import Civitai
except ImportError:
    from civitai import Civitai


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
            gallery = Civitai.gallery(version, limit=6, width=450)
            thumb_url = gallery[0]["url"] if gallery else ""
            thumb_nsfw_level = gallery[0]["nsfw_level"] if gallery else None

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
                "thumbnail_url": thumb_url,
                "thumbnail_nsfw_level": thumb_nsfw_level,
                "gallery": gallery,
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


def enrich_usage_control(records: List[dict], client: Civitai,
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
            data = client.version(rec["version_id"])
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
    client = Civitai(token=token)

    items, crawl_meta = client.iter_models(DEFAULT_PARAMS, pause=args.pause, max_pages=args.max_pages)
    records = normalize_records(items)
    crawl_meta.update(enrich_usage_control(records, client))

    write_output(records=records, out_dir=Path(args.out_dir), shard_count=args.shards, crawl_meta=crawl_meta)
    print(f"Mirror build complete. records={len(records)} shards={args.shards} out={args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
