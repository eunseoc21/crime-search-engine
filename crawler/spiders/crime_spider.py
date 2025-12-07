"""
crime_spider.py
Scrapy spider that crawls Wikipedia pages (same-domain /wiki/ links), saves HTML files and a master metadata JSON.
Features:
- Accepts seed, domain, max_pages, max_depth, output_dir as spider args.
- Obeys robots.txt, uses AutoThrottle.
- Normalizes URLs and avoids duplicates.
- Saves per-page metadata (filename, url, normalized_url, title, saved_path, timestamp).
Usage (from crawler directory):
scrapy runspider spiders/crime_spider.py -a seed="https://en.wikipedia.org/wiki/Serial_killer" -a max_pages=200 -a max_depth=2
"""

import os
import hashlib
import json
import time
from urllib.parse import urlparse, urlunparse, urljoin
from datetime import datetime

import scrapy
from scrapy import Request
from scrapy.exceptions import CloseSpider


class CrimeSpider(scrapy.Spider):
    name = "crime"
    allowed_domains = ["en.wikipedia.org"]

    custom_settings = {
        "ROBOTSTXT_OBEY": True,
        "AUTOTHROTTLE_ENABLED": True,
        "AUTOTHROTTLE_START_DELAY": 1.0,
        "AUTOTHROTTLE_MAX_DELAY": 10.0,
        "CONCURRENT_REQUESTS": 8,
        "LOG_LEVEL": "INFO",
        "DEPTH_PRIORITY": 0,
    }

    def __init__(self, seed="https://en.wikipedia.org/wiki/List_of_serial_killers_by_country",
                 domain="en.wikipedia.org", max_pages=50, max_depth=2,
                 output_dir=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_urls = [seed]
        self.allowed_domains = [domain]
        self.max_pages = int(max_pages)
        self.max_depth = int(max_depth)

        if output_dir:
            self.output_dir = os.path.abspath(output_dir)
        else:
            self.output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "output"))

        os.makedirs(self.output_dir, exist_ok=True)
        self.metadata_path = os.path.join(self.output_dir, "metadata.json")
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as mf:
                    self.metadata = json.load(mf)
            except Exception:
                self.metadata = {}
        else:
            self.metadata = {}

        self.visited = set([m.get("normalized_url") for m in self.metadata.values() if m.get("normalized_url")])
        self.page_count = len(self.metadata)

        self.logger.info(f"Output dir: {self.output_dir}")
        self.logger.info(f"Starting with {self.page_count} pages already saved.")
        self.logger.info(f"max_pages={self.max_pages}, max_depth={self.max_depth}")

    def _normalize_url(self, url: str) -> str:
        p = urlparse(url)
        return urlunparse((p.scheme, p.netloc, p.path, "", "", ""))

    def _url_hash(self, url: str) -> str:
        return hashlib.md5(url.encode("utf-8")).hexdigest()

    def _save_metadata(self):
        try:
            with open(self.metadata_path, "w", encoding="utf-8") as mf:
                json.dump(self.metadata, mf, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.warning(f"Failed to write metadata.json: {e}")

    def parse(self, response):
        if self.page_count >= self.max_pages:
            raise CloseSpider(reason="max_pages_reached")

        url = response.url
        norm = self._normalize_url(url)

        if norm not in self.visited:
            title = response.xpath("//title/text()").get() or ""
            file_hash = self._url_hash(norm)
            filename = f"page_{self.page_count+1:04d}_{file_hash}.html"
            file_path = os.path.join(self.output_dir, filename)
            try:
                with open(file_path, "wb") as f:
                    f.write(response.body)
            except Exception as e:
                self.logger.warning(f"Failed to write file {file_path}: {e}")
                return

            meta = {
                "filename": filename,
                "path": os.path.abspath(file_path),
                "url": url,
                "normalized_url": norm,
                "title": title.strip(),
                "saved_at": datetime.utcnow().isoformat() + "Z"
            }

            self.metadata[filename] = meta
            self._save_metadata()

            self.page_count += 1
            self.visited.add(norm)
            self.logger.info(f"Saved ({self.page_count}/{self.max_pages}): {url} -> {filename}")

            if self.page_count >= self.max_pages:
                self.logger.info("Max pages reached -> Closing spider.")
                raise CloseSpider(reason="max_pages_reached")

        depth = response.meta.get("depth", 0)
        if depth >= self.max_depth:
            return

        for href in response.css("a::attr(href)").getall():
            if not href:
                continue
            if href.startswith("/wiki/") and (":" not in href):
                next_url = urljoin(response.url, href)
                if self._normalize_url(next_url) not in self.visited:
                    yield Request(next_url, callback=self.parse, dont_filter=True)
            else:
                if href.startswith("https://") or href.startswith("http://"):
                    parsed = urlparse(href)
                    if parsed.netloc.endswith(self.allowed_domains[0]) and parsed.path.startswith("/wiki/") and ":" not in parsed.path:
                        next_url = self._normalize_url(href)
                        if next_url not in self.visited:
                            yield Request(href, callback=self.parse, dont_filter=True)
