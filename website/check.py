"""Check the generated static site's internal links, anchors, search records and SEO metadata."""
import argparse
import json
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ORIGIN = "https://shuqi2077.github.io"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links, self.ids = [], set()
        self.title_parts = []
        self.in_title = False
        self.in_json_ld = False
        self.current_json_ld = []
        self.json_ld = []
        self.meta = {}
        self.canonical = None
        self.hreflangs = {}
        self.feed(path.read_text(encoding="utf-8"))
        self.title = " ".join("".join(self.title_parts).split())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "title":
            self.in_title = True
        elif tag == "meta":
            key = attrs.get("name") or attrs.get("property")
            if key and "content" in attrs:
                self.meta[key] = attrs["content"]
        elif tag == "link":
            rel = set((attrs.get("rel") or "").split())
            href = attrs.get("href")
            if "canonical" in rel and href:
                self.canonical = href
            if "alternate" in rel and "hreflang" in attrs and href:
                self.hreflangs[attrs["hreflang"]] = href
        elif tag == "script" and attrs.get("type") == "application/ld+json":
            self.in_json_ld = True
            self.current_json_ld = []
        if tag in ("a", "link", "script", "img"):
            target = attrs.get("href") or attrs.get("src")
            if target:
                self.links.append(target)
        if tag == "option" and "value" in attrs:
            self.links.append(attrs["value"])
        if tag == "form" and "action" in attrs:
            self.links.append(attrs["action"])

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        elif tag == "script" and self.in_json_ld:
            self.in_json_ld = False
            self.json_ld.append("".join(self.current_json_ld))

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        if self.in_json_ld:
            self.current_json_ld.append(data)


def check_seo(root, base, pages, errors):
    base_prefix = ORIGIN + ("/" + base.strip("/") + "/" if base.strip("/") else "/")
    og_card = root / "assets" / "og-card.png"
    if not og_card.is_file() or og_card.stat().st_size < 10_000:
        errors.append("Missing or invalid OpenGraph preview image: assets/og-card.png")

    robots = root / "robots.txt"
    if not robots.is_file():
        errors.append("Missing robots.txt")
    else:
        robots_text = robots.read_text(encoding="utf-8")
        for expected in ("User-agent: ClaudeBot", "User-agent: *", "Allow: /", f"Sitemap: {base_prefix}sitemap.xml"):
            if expected not in robots_text:
                errors.append(f"robots.txt missing expected directive: {expected}")

    llms = root / "llms.txt"
    if not llms.is_file():
        errors.append("Missing llms.txt")
    else:
        llms_text = llms.read_text(encoding="utf-8")
        if "# RUDA" not in llms_text or base_prefix not in llms_text:
            errors.append("llms.txt missing project header or canonical links")

    sitemap = root / "sitemap.xml"
    if not sitemap.is_file():
        errors.append("Missing sitemap.xml")
    else:
        try:
            tree = ET.fromstring(sitemap.read_text(encoding="utf-8"))
            ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
            locs = []
            for url_el in tree.findall("sm:url", ns):
                loc = url_el.findtext("sm:loc", default="", namespaces=ns)
                lastmod = url_el.findtext("sm:lastmod", default="", namespaces=ns)
                if not loc or not lastmod:
                    errors.append(f"sitemap.xml entry missing <loc> or <lastmod>: {loc}")
                locs.append(loc)
            if len(locs) != len(set(locs)):
                errors.append("sitemap.xml contains duplicate <loc> entries")
            if base_prefix not in locs:
                errors.append(f"sitemap.xml missing root homepage {base_prefix}")
            if base_prefix + "en/" in locs:
                errors.append("sitemap.xml must not include duplicate non-canonical /en/ homepage")
            if any("/search/" in loc or loc.endswith("/404.html") for loc in locs):
                errors.append("sitemap.xml must not include noindex utility pages")
        except ET.ParseError as exc:
            errors.append(f"Invalid sitemap.xml: {exc}")

    en_doc_descriptions = set()
    for path, page in pages.items():
        rel = path.relative_to(root).as_posix()
        is_utility = rel == "404.html" or rel.endswith("/search/index.html")
        robots_meta = page.meta.get("robots", "")
        if is_utility:
            if "noindex" not in robots_meta:
                errors.append(f"{rel}: utility page must set meta robots noindex")
            if page.canonical is not None:
                errors.append(f"{rel}: noindex utility page should not emit rel=canonical")
            continue

        if not page.title or "· RUDA · RUDA" in page.title:
            errors.append(f"{rel}: missing or duplicated title suffix ({page.title!r})")
        desc = page.meta.get("description", "").strip()
        if len(desc) < 14:
            errors.append(f"{rel}: meta description too short ({desc!r})")
        if rel.startswith("en/docs/"):
            en_doc_descriptions.add(desc)
        if not page.canonical or not page.canonical.startswith(base_prefix):
            errors.append(f"{rel}: missing or invalid canonical URL ({page.canonical!r})")
        if rel in ("index.html", "en/index.html") and page.canonical != base_prefix:
            errors.append(f"{rel}: English homepage must canonicalize to {base_prefix}, got {page.canonical!r}")
        if page.meta.get("og:image") != base_prefix + "assets/og-card.png":
            errors.append(f"{rel}: missing or unexpected og:image")
        if page.meta.get("twitter:card") != "summary_large_image":
            errors.append(f"{rel}: missing twitter:card summary_large_image")
        if "x-default" not in page.hreflangs:
            errors.append(f"{rel}: missing hreflang=x-default alternate link")
        if not page.json_ld:
            errors.append(f"{rel}: missing JSON-LD structured data")
        for block in page.json_ld:
            try:
                json.loads(block)
            except json.JSONDecodeError as exc:
                errors.append(f"{rel}: invalid JSON-LD ({exc})")

    if len(en_doc_descriptions) < 30:
        errors.append(f"Expected >= 30 unique English doc descriptions, found {len(en_doc_descriptions)}")


def check(root, base):
    pages = {path.resolve(): Page(path) for path in root.rglob("*.html")}
    errors = []
    total = 0

    def verify(url, source):
        nonlocal total
        parsed = urlsplit(url)
        if parsed.netloc or parsed.scheme:
            return
        total += 1
        if parsed.path.startswith(base):
            dest = root / unquote(parsed.path[len(base):])
        elif parsed.path.startswith("/"):
            errors.append(f"{source}: outside base path: {url}")
            return
        else:
            dest = source.parent / unquote(parsed.path) if parsed.path else source
        if dest.is_dir():
            dest /= "index.html"
        dest = dest.resolve()
        if not dest.is_relative_to(root.resolve()) or not dest.is_file():
            errors.append(f"{source.relative_to(root)}: missing target {url}")
        elif parsed.fragment and dest in pages and unquote(parsed.fragment) not in pages[dest].ids:
            errors.append(f"{source.relative_to(root)}: missing anchor {url}")

    for path, page in pages.items():
        for url in page.links:
            verify(url, path)
    for index in root.glob("assets/search-*.json"):
        entries = json.loads(index.read_text(encoding="utf-8"))
        if not entries:
            errors.append(f"Empty search index: {index.name}")
        for entry in entries:
            verify(entry["url"], root / "index.html")
    check_seo(root, base, pages, errors)
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(pages)} HTML pages, {total} internal links/anchors, and SEO/JSON-LD/sitemap/llms.txt invariants; all passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path, default=Path(__file__).parent / "_site")
    parser.add_argument("--base-path", default="/RUDA/")
    args = parser.parse_args()
    check(args.site.resolve(), args.base_path)
