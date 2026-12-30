"""Minimal stdlib-only Civitai REST API v1 wrapper."""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


class Civitai:
    """Thin stdlib client for Civitai REST API v1 (models, versions, images, creators, tags)."""

    def __init__(
        self,
        token: str = "",
        host: str = "civitai.red",
        ua: str = "civitai-mirror/1.0 (+github-actions)",
        timeout: int = 30,
    ):
        self.token = token.strip()
        self.host = host.strip().strip("/")
        self.base = f"https://{self.host}/api/v1"
        self.ua = ua
        self.timeout = timeout

    def headers(self) -> Dict[str, str]:
        h = {
            "User-Agent": self.ua,
            "Accept": "application/json",
        }
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def get(self, path_or_url: str, params: Optional[Dict[str, Any]] = None) -> dict:
        if path_or_url.startswith(("http://", "https://")):
            url = path_or_url
        else:
            url = f"{self.base}/{path_or_url.lstrip('/')}"
        if params:
            clean = {k: v for k, v in params.items() if v is not None and v != ""}
            if clean:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}{urllib.parse.urlencode(clean)}"
        req = urllib.request.Request(url, headers=self.headers())
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # --- REST API v1 endpoints ---

    def models(self, **params: Any) -> dict:
        return self.get("models", params)

    def model(self, model_id: int) -> dict:
        return self.get(f"models/{int(model_id)}")

    def version(self, version_id: int) -> dict:
        return self.get(f"model-versions/{int(version_id)}")

    def by_hash(self, file_hash: str) -> dict:
        return self.get(f"model-versions/by-hash/{urllib.parse.quote(file_hash.strip())}")

    def images(self, **params: Any) -> dict:
        return self.get("images", params)

    def creators(self, **params: Any) -> dict:
        return self.get("creators", params)

    def tags(self, **params: Any) -> dict:
        return self.get("tags", params)

    def iter_models(
        self,
        params: Dict[str, Any],
        pause: float = 0.5,
        max_pages: int = 0,
    ) -> Tuple[List[dict], dict]:
        all_items: List[dict] = []
        next_page_url: Optional[str] = None
        page = 1
        pages_fetched = 0
        seen_urls = set()

        while True:
            if next_page_url:
                url = next_page_url
            else:
                p = dict(params)
                p["page"] = page
                url = f"{self.base}/models?{urllib.parse.urlencode(p)}"

            if url in seen_urls:
                print(f"Pagination loop detected at: {url}")
                break
            seen_urls.add(url)

            print(f"Fetching page {page}: {url}")
            data = self.get(url)
            pages_fetched += 1
            items = data.get("items") or []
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
            if pause > 0:
                time.sleep(pause)

        meta = {
            "pages_fetched": pages_fetched,
            "models_fetched": len(all_items),
            "stopped_at": datetime.now(timezone.utc).isoformat(),
        }
        return all_items, meta

    # --- URL & CDN helpers ---

    def download_url(self, version_id: int) -> str:
        return f"https://{self.host}/api/download/models/{int(version_id)}"

    def source_url(self, model_id: int, version_id: Optional[int] = None) -> str:
        base = f"https://{self.host}/models/{int(model_id)}"
        return f"{base}?modelVersionId={int(version_id)}" if version_id else base

    @staticmethod
    def thumb_url(raw: str, width: int = 450) -> str:
        """Rewrite a Civitai CDN URL to a fixed-width thumbnail (poster frame for .mp4)."""
        if not raw:
            return ""
        is_video = raw.split("?")[0].lower().endswith(".mp4")
        if "original=true" in raw:
            params = f"anim=false,width={width}" if is_video else f"width={width}"
            return raw.replace("original=true", params)
        if "width=" in raw:
            return re.sub(r"width=\d+", f"width={width}", raw)
        return raw

    @staticmethod
    def full_url(url: str, still_only: bool = False, still_width: int = 1200) -> str:
        """Derive the full-resolution Civitai CDN URL from a width= thumbnail URL."""
        if not url:
            return ""
        if still_only and "anim=false," in url:
            return re.sub(r"anim=false,width=\d+", f"anim=false,width={still_width}", url)
        return re.sub(r"(?:anim=false,)?width=\d+", "original=true", url)

    @classmethod
    def gallery(cls, version: dict, limit: int = 6, width: int = 450) -> List[dict]:
        """Extract up to `limit` sample thumbnails + per-image nsfw_level from a version dict."""
        out: List[dict] = []
        for img in (version.get("images") or [])[: max(0, limit)]:
            raw = img.get("url") or ""
            if not raw:
                continue
            out.append(
                {
                    "url": cls.thumb_url(raw, width=width),
                    "nsfw_level": img.get("nsfwLevel"),
                }
            )
        return out
