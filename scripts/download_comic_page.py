"""
Download comic images from a blog/website URL.

Usage:
    python Capstone_project/scripts/download_comic_page.py \
        --url "https://example.blogspot.com/..." \
        --out-dir /tmp/comic_pages

    # Minimum image width filter (skip icons/thumbnails)
    python ... --url "..." --min-width 400
"""

import argparse
import re
import sys
import time
import urllib.parse
from pathlib import Path

import requests
from bs4 import BeautifulSoup


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def get_image_urls(page_url: str) -> list[str]:
    """Extract all image URLs from the page."""
    resp = requests.get(page_url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    urls = []
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src") or img.get("data-original")
        if not src:
            continue
        # Make absolute URL
        src = urllib.parse.urljoin(page_url, src)
        # Blogspot: upgrade to full resolution (remove /sXXX- size suffix)
        # e.g. https://...blogspot.com/s400/image.jpg → /s0/image.jpg (original)
        src = re.sub(r"/s\d+(-[a-z])?/", "/s0/", src)
        urls.append(src)

    # Also check <a href="...jpg"> links (some blogs link full-size)
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.search(r"\.(jpg|jpeg|png|webp)(\?.*)?$", href, re.I):
            href = urllib.parse.urljoin(page_url, href)
            if href not in urls:
                urls.append(href)

    return urls


def download_images(
    urls: list[str],
    out_dir: Path,
    min_size_bytes: int = 10_000,
    delay: float = 0.5,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for i, url in enumerate(urls):
        # Derive filename from URL
        path_part = urllib.parse.urlparse(url).path
        name      = Path(path_part).name or f"image_{i:03d}.jpg"
        # Keep only safe filename characters
        name      = re.sub(r"[^\w.\-]", "_", name)
        out_path  = out_dir / f"{i:03d}_{name}"

        try:
            resp = requests.get(url, headers=HEADERS, timeout=30, stream=True)
            resp.raise_for_status()

            content_type = resp.headers.get("content-type", "")
            if "image" not in content_type and not any(
                ext in url.lower() for ext in (".jpg", ".jpeg", ".png", ".webp")
            ):
                print(f"  [{i+1:3d}] skip (not image): {url[:60]}")
                continue

            data = resp.content
            if len(data) < min_size_bytes:
                print(f"  [{i+1:3d}] skip (too small {len(data)}B): {url[:60]}")
                continue

            out_path.write_bytes(data)
            print(f"  [{i+1:3d}] saved {len(data)//1024:4d}KB → {out_path.name}")
            saved.append(out_path)

        except Exception as e:
            print(f"  [{i+1:3d}] ERROR: {e}  ({url[:60]})")

        time.sleep(delay)

    return saved


def main():
    p = argparse.ArgumentParser(description="Download comic images from a URL")
    p.add_argument("--url",          required=True, help="Page URL")
    p.add_argument("--out-dir",      default="/tmp/comic_pages",
                   help="Output directory")
    p.add_argument("--min-size-kb",  type=int, default=20,
                   help="Minimum image size in KB (skip thumbnails)")
    p.add_argument("--delay",        type=float, default=0.5,
                   help="Delay between downloads (seconds)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    print(f"Fetching page: {args.url}")

    urls = get_image_urls(args.url)
    print(f"Found {len(urls)} image(s) on page\n")

    if not urls:
        print("No images found. The page may require JavaScript — try --url with a direct image list.")
        sys.exit(1)

    saved = download_images(
        urls,
        out_dir,
        min_size_bytes = args.min_size_kb * 1024,
        delay          = args.delay,
    )

    print(f"\nDownloaded {len(saved)} image(s) → {out_dir}")
    for p in saved:
        print(f"  {p}")


if __name__ == "__main__":
    main()
