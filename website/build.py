"""Build the RUDA homepage and documentation from repository Markdown."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import os
import posixpath
import re
import subprocess
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import markdown
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "website"
REPO = "https://github.com/shuqi2077/RUDA"
ORIGIN = "https://shuqi2077.github.io"
COPY = json.loads((WEB / "content.json").read_text(encoding="utf-8"))
SEO_CONFIG = json.loads((WEB / "seo.json").read_text(encoding="utf-8")) if (WEB / "seo.json").is_file() else {}
GOOGLE_VERIFY = os.environ.get("GOOGLE_SITE_VERIFICATION", "").strip() or SEO_CONFIG.get("googleSiteVerification", "").strip()
BING_VERIFY = os.environ.get("BING_SITE_VERIFICATION", "").strip() or SEO_CONFIG.get("bingSiteVerification", "").strip()
OG_LOCALE = {"en": "en_US", "zh": "zh_CN", "ja": "ja_JP", "de": "de_DE", "ru": "ru_RU"}
OG_ALT = "RUDA — Full-Stack Rust GPU Computing, Direct PTX Compiler, and Native PyTorch Backend"
TEXT_ASSETS = {".css", ".js", ".svg", ".json", ".txt", ".xml", ".html", ".webmanifest"}
GUIDES = ["README", "getting-started", "native-pytorch-quickstart", "programming-guide", "tensor-framework", "tensor-recipes",
          "backend-composition", "data-and-storage", "training", "distributed-training", "distributed-guide", "ascend-guide", "parallel-and-data",
          "architecture-training", "finetuning", "model-compiler", "static-pytorch-graphs",
          "model-inference", "flashinfer", "samples", "stack-autotuning", "fused-adamw", "gradient-guard", "muon"]
REFERENCE = ["api-reference", "rust-api", "python-api-signatures", "native-pytorch", "native-pytorch-api", "compiler-guide", "ptx", "runtime-api", "driver-api", "compatibility", "debugging"]
PROJECT = ["project", "CONTRIBUTING"]


def esc(value):
    return html.escape(str(value), quote=True)


def slug(value, separator):
    value = re.sub(r"[^\w\-\s]", "", value.lower(), flags=re.UNICODE)
    return re.sub(r"\s", separator, value.strip())


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain(value):
    parser = Text()
    parser.feed(value)
    return " ".join(" ".join(parser.parts).split())


def extract_description(body_html, fallback):
    cleaned = re.sub(r"<(pre|table|blockquote)\b[^>]*>.*?</\1>", " ", body_html, flags=re.S)
    for pool in (cleaned, body_html):
        for paragraph in re.findall(r"<p\b[^>]*>(.*?)</p>", pool, flags=re.S):
            full_text = plain(paragraph)
            if not full_text:
                continue
            non_link = plain(re.sub(r"<a\b[^>]*>.*?</a>|<img\b[^>]*>", " ", paragraph, flags=re.S))
            prose_chars = re.sub(r"[\s·|•/—\-:,;()\[\]]+", "", non_link)
            has_cjk = bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", non_link))
            if len(prose_chars) < (10 if has_cjk else 22) or len(full_text) < (14 if has_cjk else 30):
                continue
            if len(full_text) <= 160:
                return full_text
            if has_cjk:
                return full_text[:159].rstrip(" ，、；：,;:.-") + "…"
            cut = full_text[:159]
            if " " in cut[100:]:
                cut = cut.rsplit(" ", 1)[0]
            return cut.rstrip(",;:.- ") + "…"
    return fallback


def format_title(title, mode):
    if mode == "home":
        return title
    lower = title.lower()
    if lower.startswith(("ruda ", "ruda—", "ruda -")) or lower.endswith("ruda"):
        return title
    return f"{title} · RUDA"


def git_lastmod_dates():
    fallback = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dates = {}
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "log", "--format=DATE:%cs", "--name-only"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False, timeout=20,
        )
    except OSError:
        return dates, fallback
    current = fallback
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("DATE:"):
            candidate = line[5:].strip()
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
                current = candidate
        elif line not in dates:
            dates[line] = current
    return dates, fallback


def document_sources():
    sources = {}
    for lang in COPY:
        folder = ROOT / "docs" / lang
        for name in GUIDES + REFERENCE + PROJECT:
            path = folder / (name + ".md")
            if path.exists():
                sources[path.relative_to(ROOT).as_posix()] = (lang, "index" if name == "README" else name)
        for path in sorted((folder / "libraries").glob("*.md")):
            sources[path.relative_to(ROOT).as_posix()] = (lang, "libraries/" + ("index" if path.stem == "README" else path.stem))
    sources["README.md"] = ("en", "project")
    sources["ruda-torch/README.md"] = ("en", "native-pytorch")
    return sources


class Site:
    def __init__(self, base):
        self.base = "/" + base.strip("/") + "/" if base.strip("/") else "/"
        self.sources = document_sources()
        self.routes = {path: self.url(f"{lang}/docs/{key}/") for path, (lang, key) in self.sources.items()}
        self.git_dates, self.today = git_lastmod_dates()
        self.home_lastmod = max(
            (self.git_dates.get(p, "") for p in ("website/content.json", "website/build.py", "README.md")),
            default="",
        ) or self.today
        self.pages = {}
        self.index = {lang: [] for lang in COPY}
        self.files = {}

    def url(self, path=""):
        return self.base + path.lstrip("/")

    def home_canonical_route(self, lang):
        return self.url() if lang == "en" else self.url(f"{lang}/")

    def doc(self, lang, key):
        return self.url(f"{lang}/docs/{key}/")

    def alternates(self, mode, key=None):
        if mode == "home":
            items = [(words["html"], ORIGIN + self.home_canonical_route(code)) for code, words in COPY.items()]
            items.append(("x-default", ORIGIN + self.url()))
            return items
        if mode == "doc" and key:
            avail = [code for code in COPY if (code, key) in self.pages]
            if not avail:
                return []
            items = [(COPY[code]["html"], ORIGIN + self.pages[(code, key)]["route"]) for code in avail]
            default_code = "en" if "en" in avail else avail[0]
            items.append(("x-default", ORIGIN + self.pages[(default_code, key)]["route"]))
            return items
        return []

    def rewrite_link(self, value, source, image=False):
        value = html.unescape(value)
        parsed = urlsplit(value)
        if value.startswith("#") or parsed.scheme not in ("", "http", "https"):
            return value
        if parsed.netloc:
            prefix = REPO + "/blob/main/"
            if not value.startswith(prefix):
                return value
            target = unquote(urlsplit(value[len(prefix):]).path)
        else:
            if parsed.path.startswith("/"):
                return value
            target = posixpath.normpath(posixpath.join(posixpath.dirname(source), unquote(parsed.path)))
        if target == "docs/README.md":
            return self.doc(self.sources[source][0], "index")
        # Crate README links share the same underlying library manual.
        match = re.fullmatch(r"(ruBLAS|ruDNN|ruFFT|ruPRIM|ruRAND|ruSPARSE|ruTENSOR|ruCCL|ruSOLVER|ruINTEGRATE)/(?:docs/(zh|ja|de|ru)/)?README.md", target)
        if match:
            target = f"docs/{match[2] or 'en'}/libraries/{match[1].lower()}.md"
        tail = ("?" + parsed.query if parsed.query else "") + ("#" + parsed.fragment if parsed.fragment else "")
        if target in self.routes:
            return self.routes[target] + tail
        if image:
            return "https://raw.githubusercontent.com/shuqi2077/RUDA/main/" + quote(target, safe="/") + tail
        return REPO + "/blob/main/" + quote(target, safe="/") + tail

    def load(self):
        for source, (lang, key) in self.sources.items():
            md = markdown.Markdown(extensions=["extra", "toc", "codehilite", "sane_lists"],
                                   extension_configs={"toc": {"slugify": slug, "permalink": False},
                                                      "codehilite": {"guess_lang": False}})
            body = md.convert((ROOT / source).read_text(encoding="utf-8"))
            body = re.sub(r'(href|src)="([^"]*)"', lambda m: f'{m[1]}="{esc(self.rewrite_link(m[2], source, m[1] == "src"))}"', body)
            heading = re.search(r"<h1[^>]*>(.*?)</h1>", body, re.S)
            title = plain(heading[1]) if heading else key
            fallback_desc = COPY[lang].get("seoDescription") or re.sub(r"<[^>]+>", " ", COPY[lang]["lead"])
            description = extract_description(body, fallback_desc)
            lastmod = self.git_dates.get(source, self.today)
            self.pages[(lang, key)] = {
                "source": source,
                "title": title,
                "description": description,
                "lastmod": lastmod,
                "body": body,
                "toc": md.toc,
                "route": self.routes[source],
            }
            chunks = re.split(r'(<h[1-3]\b[^>]*>.*?</h[1-3]>)', body, flags=re.S)
            section, anchor = title, ""
            for chunk in chunks:
                if re.match(r"<h[1-3]\b", chunk):
                    section = plain(chunk)
                    found = re.search(r'id="([^"]+)"', chunk)
                    anchor = "#" + found[1] if found else ""
                elif plain(chunk):
                    self.index[lang].append({"title": title, "section": section, "url": self.routes[source] + anchor, "text": plain(chunk)})

    def language_links(self, lang, key=None, mode="home"):
        options = []
        for code, words in COPY.items():
            route = self.home_canonical_route(code)
            if mode == "doc":
                route = self.doc(code, key if (code, key) in self.pages else "index")
            elif mode == "search":
                route = self.url(code + "/search/")
            options.append(f'<option value="{route}" {"selected" if code == lang else ""}>{words["name"]}</option>')
        return '<select class="language" aria-label="Language" data-language>' + "".join(options) + "</select>"

    def structured_data(self, lang, title, description, canonical_url, key=None, mode="home", lastmod=None):
        t = COPY[lang]
        og_image = ORIGIN + self.url("assets/og-card.png")
        website_id = ORIGIN + self.url() + "#website"
        software_id = ORIGIN + self.url() + "#software"
        if mode == "home":
            schema = {
                "@context": "https://schema.org",
                "@graph": [
                    {
                        "@type": "WebSite",
                        "@id": website_id,
                        "url": canonical_url,
                        "name": "RUDA",
                        "alternateName": "Ruda Rust GPU Computing Stack",
                        "description": description,
                        "inLanguage": t["html"],
                        "potentialAction": {
                            "@type": "SearchAction",
                            "target": {
                                "@type": "EntryPoint",
                                "urlTemplate": ORIGIN + self.url(f"{lang}/search/") + "?q={search_term_string}",
                            },
                            "query-input": "required name=search_term_string",
                        },
                    },
                    {
                        "@type": "SoftwareSourceCode",
                        "@id": software_id,
                        "name": "RUDA",
                        "version": "0.4.0",
                        "description": description,
                        "url": canonical_url,
                        "codeRepository": REPO,
                        "downloadUrl": REPO + "/releases/tag/v0.4.0",
                        "license": REPO + "/blob/main/LICENSE",
                        "programmingLanguage": ["Rust", "Python", "C++", "PTX"],
                        "runtimePlatform": [
                            "NVIDIA CUDA / Direct PTX",
                            "AMD ROCm / HIP",
                            "Apple Metal",
                            "WebGPU / SPIR-V",
                            "Huawei Ascend CANN",
                            "PyTorch PrivateUse1",
                        ],
                        "operatingSystem": ["Linux", "Windows", "macOS"],
                        "keywords": "Rust GPU, Direct PTX compiler, zero-nvcc CUDA, Rust tensor framework, PyTorch custom backend, FlashInfer Rust, ruBLAS, ruDNN, ruSOLVER, ruLLM, Ascend NPU Rust",
                    },
                ],
            }
        elif mode == "doc":
            crumbs = [
                {"@type": "ListItem", "position": 1, "name": t["home"], "item": ORIGIN + self.home_canonical_route(lang)},
                {"@type": "ListItem", "position": 2, "name": t["docs"], "item": ORIGIN + self.doc(lang, "index")},
            ]
            if key and key != "index":
                if key.startswith("libraries/") and key != "libraries/index" and (lang, "libraries/index") in self.pages:
                    crumbs.append({"@type": "ListItem", "position": 3, "name": t["libraries"], "item": ORIGIN + self.doc(lang, "libraries/index")})
                    crumbs.append({"@type": "ListItem", "position": 4, "name": title, "item": canonical_url})
                else:
                    crumbs.append({"@type": "ListItem", "position": 3, "name": title, "item": canonical_url})
            schema = {
                "@context": "https://schema.org",
                "@graph": [
                    {
                        "@type": "TechArticle",
                        "headline": title,
                        "description": description,
                        "url": canonical_url,
                        "inLanguage": t["html"],
                        "dateModified": lastmod or self.today,
                        "isPartOf": {"@id": website_id},
                        "about": {"@id": software_id},
                        "author": {"@type": "Organization", "name": "RUDA Contributors", "url": REPO},
                        "publisher": {"@type": "Organization", "name": "RUDA", "url": ORIGIN + self.url()},
                        "image": og_image,
                    },
                    {
                        "@type": "BreadcrumbList",
                        "itemListElement": crumbs,
                    },
                ],
            }
        else:
            return ""
        payload = json.dumps(schema, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        return f'<script type="application/ld+json">{payload}</script>'

    def shell(self, lang, title, body, route, key=None, mode="home", sidebar="", description=None, lastmod=None):
        t = COPY[lang]
        config = json.dumps({"base": self.base, "lang": lang, "copy": t["copy"], "copied": t["copied"],
                             "copyError": t["copyError"], "loading": t["loading"], "empty": t["empty"],
                             "error": t["error"], "results": t["results"]}, ensure_ascii=False).replace("<", "\\u003c")
        full_title = format_title(title, mode)
        description = description or t.get("seoDescription") or re.sub(r"<[^>]+>", " ", t["lead"])
        indexable = mode in ("home", "doc")
        canonical_route = self.home_canonical_route(lang) if mode == "home" else route
        canonical_url = ORIGIN + canonical_route
        og_image = ORIGIN + self.url("assets/og-card.png")

        seo_tags = []
        if GOOGLE_VERIFY:
            seo_tags.append(f'<meta name="google-site-verification" content="{esc(GOOGLE_VERIFY)}">')
        if BING_VERIFY:
            seo_tags.append(f'<meta name="msvalidate.01" content="{esc(BING_VERIFY)}">')

        if indexable:
            seo_tags.append('<meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large, max-video-preview:-1">')
            seo_tags.append(f'<link rel="canonical" href="{esc(canonical_url)}">')
            for hlang, hurl in self.alternates(mode, key):
                seo_tags.append(f'<link rel="alternate" hreflang="{esc(hlang)}" href="{esc(hurl)}">')
            if mode == "home":
                alt_codes = [c for c in COPY if c != lang]
            else:
                alt_codes = [c for c in COPY if c != lang and (c, key) in self.pages]
            seo_tags.extend([
                '<meta property="og:site_name" content="RUDA">',
                f'<meta property="og:locale" content="{OG_LOCALE[lang]}">',
                *(f'<meta property="og:locale:alternate" content="{OG_LOCALE[c]}">' for c in alt_codes),
                f'<meta property="og:type" content="{"article" if mode == "doc" else "website"}">',
                f'<meta property="og:title" content="{esc(full_title)}">',
                f'<meta property="og:description" content="{esc(description)}">',
                f'<meta property="og:url" content="{esc(canonical_url)}">',
                f'<meta property="og:image" content="{esc(og_image)}">',
                '<meta property="og:image:type" content="image/png">',
                '<meta property="og:image:width" content="1200">',
                '<meta property="og:image:height" content="630">',
                f'<meta property="og:image:alt" content="{esc(OG_ALT)}">',
                '<meta name="twitter:card" content="summary_large_image">',
                f'<meta name="twitter:title" content="{esc(full_title)}">',
                f'<meta name="twitter:description" content="{esc(description)}">',
                f'<meta name="twitter:image" content="{esc(og_image)}">',
                f'<meta name="twitter:image:alt" content="{esc(OG_ALT)}">',
                self.structured_data(lang, title, description, canonical_url, key, mode, lastmod),
            ])
        else:
            seo_tags.append('<meta name="robots" content="noindex, follow">')

        home_href = self.home_canonical_route(lang)
        body_class = "search" if mode == "404" else mode
        menu = f'<button class="menu-button" aria-expanded="false" aria-controls="sidebar" data-menu>{t["menu"]} <span aria-hidden="true">☰</span></button>' if sidebar else ""
        return f'''<!doctype html>
<html lang="{t['html']}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark"><style>html,body{{background:#101312;color-scheme:dark}}</style>
<title>{esc(full_title)}</title><meta name="description" content="{esc(description)}"><meta name="theme-color" content="#101312">
{"".join(seo_tags)}
<link rel="icon" href="{self.url('assets/favicon.svg')}" type="image/svg+xml"><link rel="stylesheet" href="{self.url('assets/site.css')}"><link rel="stylesheet" href="{self.url('assets/highlight.css')}">
<script id="site-config" type="application/json">{config}</script><script defer src="{self.url('assets/site.js')}"></script></head>
<body class="{body_class}"><a class="skip" href="#main">{t['skip']}</a>
<header class="site-header"><a class="brand" href="{home_href}"><span class="brand-symbol" aria-hidden="true">r</span>RUDA<span class="brand-dot">.</span></a>
<nav class="top-nav" aria-label="{t['menu']}"><a href="{self.doc(lang, 'index')}">{t['docs']}</a><a href="{REPO}">GitHub <span aria-hidden="true">↗</span></a></nav>
<form class="header-search" role="search" action="{self.url(lang + '/search/')}"><label class="sr-only" for="header-q">{t['search']}</label><input id="header-q" name="q" type="search" placeholder="{t['search']}" autocomplete="off"><button aria-label="{t['search']}" type="submit">⌕</button></form>
{self.language_links(lang, key, mode)}{menu}</header>{sidebar}{body}
<footer class="site-footer"><a class="brand" href="{home_href}">RUDA<span class="brand-dot">.</span></a><p>{t['footer']}</p><nav><a href="{self.doc(lang, 'CONTRIBUTING')}">{t['contribute']}</a><a href="{REPO}/blob/main/LICENSE">License</a><a href="{REPO}">GitHub ↗</a></nav></footer></body></html>'''

    def sidebar(self, lang, current):
        t = COPY[lang]
        groups = [("guides", ["index"] + GUIDES[1:]),
                  ("libraries", sorted(k for l, k in self.pages if l == lang and k.startswith("libraries/"))),
                  ("reference", REFERENCE), ("community", PROJECT)]
        blocks = []
        for label, keys in groups:
            links = []
            for key in keys:
                page = self.pages.get((lang, key))
                if page:
                    title = page["title"]
                    if key.startswith("libraries/") and key != "libraries/index":
                        title = title.split(" — ")[0]
                    links.append(f'<a href="{page["route"]}" {"aria-current=\"page\"" if key == current else ""}>{esc(title)}</a>')
            if label == "guides":
                links.append(f'<a href="{self.doc("en", "native-pytorch")}" {"aria-current=\"page\"" if current == "native-pytorch" else ""}>PyTorch <span class="subtle">EN</span></a>')
            blocks.append(f'<div class="nav-group"><h2>{t[label]}</h2>{"".join(links)}</div>')
        return '<aside class="sidebar" id="sidebar"><nav aria-label="' + t["docs"] + '">' + "".join(blocks) + '</nav></aside>'

    def homepage(self, lang):
        t = COPY[lang]
        stack = [("04", "layerModel", "ruLLM / ruda-nn / ruda-optim"), ("03", "layerTensor", "ruda-tensor / ruda-autodiff / ruda-torch"),
                 ("02", "layerMath", "ruBLAS / ruDNN / ruFFT / ruTENSOR"), ("01", "layerCore", "ruda-kernel / ruda-compiler / runtime")]
        stack_html = "".join(f'<div class="stack-layer"><span>{n}</span><div><strong>{t[label]}</strong><code>{code}</code></div><span class="stack-arrow" aria-hidden="true">↗</span></div>' for n, label, code in stack)
        paths = [("01", "kernel", "kernelDesc", self.doc(lang, "programming-guide")), ("02", "torch", "torchDesc", self.doc("en", "native-pytorch")), ("03", "model", "modelDesc", self.doc(lang, "model-inference"))]
        cards = "".join(f'<a class="path-card" href="{route}"><span class="card-index">{n} /</span><h3>{t[title]} <span aria-hidden="true">↗</span></h3><p>{t[desc]}</p></a>' for n, title, desc, route in paths)
        libs = [("ruBLAS", "blas"), ("ruDNN", "dnn"), ("ruTENSOR", "tensor"), ("ruFFT", "fft"), ("ruSPARSE", "sparse"), ("ruCCL", "ccl")]
        library_html = "".join(f'<a href="{self.doc(lang, "libraries/" + name.lower())}"><strong>{name}</strong><span>{t[desc]}</span><b aria-hidden="true">↗</b></a>' for name, desc in libs)
        body = f'''<main id="main" class="home-main">
<section class="hero"><div class="hero-copy"><p class="eyebrow"><span class="status-dot"></span>{t['eyebrow']}</p><h1>{t['hero']}</h1><p class="hero-lead">{t['lead']}</p><div class="terminal hero-install"><pre><code>cargo add ruda --features cuda,direct-ptx</code></pre></div><div class="actions"><a class="button primary" href="{self.doc(lang, 'getting-started')}">{t['start']} <span>↗</span></a><a class="text-link" href="{REPO}">{t['github']} →</a></div><div class="hero-tags"><span>Rust 2024</span><span>Direct PTX</span><span>Native PyTorch</span></div></div>
<div class="stack-art"><div class="art-heading"><span>RUDA / COMPUTE STACK</span><span class="cross">+</span></div><div class="stack-layers">{stack_html}</div><div class="art-bottom"><span>GPU KERNEL → TENSOR → MODEL</span><span aria-hidden="true">[ R ]</span></div></div></section>
<section class="entry-section"><div class="section-heading"><p class="eyebrow">01 / BUILD</p><h2>{t['choose']}</h2><p>{t['chooseLead']}</p></div><div class="path-grid">{cards}</div></section>
<section class="compute-section"><div class="section-heading"><p class="eyebrow">02 / COMPUTE</p><h2>{t['compute']}</h2><p>{t['stackLead']}</p></div><div class="library-grid">{library_html}</div><a class="text-link" href="{self.doc(lang, 'libraries/index')}">{t['allDocs']} →</a></section>
<section class="quick-section"><div><p class="eyebrow">03 / GET STARTED</p><h2>{t['quick']}</h2><p>{t['quickDesc']}</p><a class="text-link" href="{self.doc(lang, 'getting-started')}">{t['start']} →</a></div><div class="terminal"><div class="terminal-bar"><span class="terminal-dots">● ● ●</span><span>TERMINAL</span></div><pre><code>git clone https://github.com/shuqi2077/RUDA.git
cd RUDA</code></pre><p>{t['installNote']}</p></div></section>
<section class="closing"><h2>{t['stackTitle']}</h2><a class="button primary" href="{self.doc(lang, 'index')}">{t['allDocs']} ↗</a></section></main>'''
        return self.shell(lang, t["seoTitle"], body, self.home_canonical_route(lang), mode="home", description=t["seoDescription"], lastmod=self.home_lastmod)

    def build_sitemap(self):
        entries = []
        home_alts = "".join(
            f'<xhtml:link rel="alternate" hreflang="{esc(hlang)}" href="{esc(hurl)}"/>'
            for hlang, hurl in self.alternates("home")
        )
        for code in COPY:
            loc = ORIGIN + self.home_canonical_route(code)
            entries.append(f"<url><loc>{esc(loc)}</loc><lastmod>{esc(self.home_lastmod)}</lastmod>{home_alts}</url>")
        for (lang, key), page in sorted(self.pages.items()):
            loc = ORIGIN + page["route"]
            alts = "".join(
                f'<xhtml:link rel="alternate" hreflang="{esc(hlang)}" href="{esc(hurl)}"/>'
                for hlang, hurl in self.alternates("doc", key)
            )
            entries.append(f"<url><loc>{esc(loc)}</loc><lastmod>{esc(page['lastmod'])}</lastmod>{alts}</url>")
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">'
            + "".join(entries)
            + "</urlset>"
        )

    def build_llms_txt(self):
        lines = [
            "# RUDA",
            "",
            "> RUDA is a full-stack Rust GPU computing ecosystem: write GPU kernels in pure Rust with a zero-nvcc Direct Rust-to-PTX compiler (SM80/SM90/SM100), target AMD HIP, Apple Metal, WebGPU/SPIR-V, Host CPU, and Huawei Ascend CANN/CCE, use domain compute libraries (ruBLAS, ruDNN, ruFFT, ruSPARSE, ruTENSOR, ruSOLVER, ruINTEGRATE, ruCCL, ruLLM), or run unmodified PyTorch workloads on the native `ruda:0` PrivateUse1 backend (`ruda_torch`).",
            "",
            "- Rust crates quickstart: `cargo add ruda --features cuda,direct-ptx` (no `nvcc` or CUDA Toolkit required when `RUDA_CUDA_COMPILER=ptx`).",
            "- Python / PyTorch quickstart: prebuilt `ruda_torch` v0.4.0 wheels for Linux x86_64 and Windows x86_64 (CPython 3.13) plus Google Colab notebook.",
            "- Multilingual documentation: English (`/RUDA/en/docs/index/`), 简体中文 (`/RUDA/zh/docs/index/`), 日本語 (`/RUDA/ja/docs/index/`), Deutsch (`/RUDA/de/docs/index/`), Русский (`/RUDA/ru/docs/index/`).",
            "",
            "## Core Links",
            "",
            f"- [RUDA Homepage]({ORIGIN}{self.url()}): {COPY['en']['seoDescription']}",
            f"- [GitHub Repository]({REPO}): Source workspace, benchmarks, examples, and issue tracker.",
            f"- [RUDA v0.4.0 Releases & Prebuilt Wheels]({REPO}/releases/tag/v0.4.0): Precompiled Linux and Windows CPython 3.13 `ruda_torch` wheels and release notes.",
            f"- [rust-ascend Companion Repository](https://github.com/shuqi2077/rust-ascend): Native Rust Ascend CANN runtime, RUDA shared Kernel-IR to CCE/SIMT compiler, and HCCL distributed backend.",
        ]
        sections = [
            ("Guides & Tutorials", ["index"] + GUIDES[1:]),
            ("Compute Libraries", sorted(k for l, k in self.pages if l == "en" and k.startswith("libraries/"))),
            ("Compiler, Runtime & PyTorch Reference", REFERENCE),
            ("Project & Community", PROJECT),
        ]
        for heading, keys in sections:
            items = []
            for key in keys:
                page = self.pages.get(("en", key))
                if page:
                    items.append(f"- [{page['title']}]({ORIGIN}{page['route']}): {page['description']}")
            if items:
                lines.extend(["", f"## {heading}", "", *items])
        return "\n".join(lines) + "\n"

    def build(self):
        self.load()
        for lang in COPY:
            self.files[f"{lang}/index.html"] = self.homepage(lang)
            t = COPY[lang]
            body = f'''<main id="main" class="search-main"><p class="eyebrow">{t['docs']}</p><h1>{t['prompt']}</h1><p>{t['searchHelp']}</p><form role="search" id="search-form"><label for="search-q" class="sr-only">{t['search']}</label><input type="search" id="search-q" name="q" placeholder="{t['searchHint']}" autocomplete="off"><button class="button primary" type="submit">{t['search']}</button></form><p id="search-status" role="status" aria-live="polite"></p><div id="search-results"></div><noscript>JavaScript is required for full-text search. <a href="{self.doc(lang, 'index')}">{t['docs']}</a></noscript></main>'''
            self.files[f"{lang}/search/index.html"] = self.shell(lang, t["search"], body, self.url(lang + "/search/"), mode="search", description=t["searchHelp"])
            self.files[f"assets/search-{lang}.json"] = json.dumps(self.index[lang], ensure_ascii=False, separators=(",", ":"))
        self.files["index.html"] = self.files["en/index.html"]
        for (lang, key), page in self.pages.items():
            t = COPY[lang]
            body = f'''<main id="main" class="doc-main"><div class="article-top"><span>{t['docs']} / {COPY[lang]['name']}</span><a href="{REPO}/blob/main/{page['source']}">{t['source']} ↗</a></div><article class="prose">{page['body']}</article></main><aside class="page-toc"><p>{t['toc']}</p>{page['toc']}</aside>'''
            self.files[f"{lang}/docs/{key}/index.html"] = self.shell(
                lang, page["title"], body, page["route"], key, "doc", self.sidebar(lang, key),
                description=page["description"], lastmod=page["lastmod"],
            )
        t = COPY["en"]
        self.files["404.html"] = self.shell(
            "en", t["notFound"],
            f'<main id="main" class="search-main"><p class="eyebrow">404</p><h1>{t["notFound"]}</h1><p>{t["notFoundText"]}</p><a class="button primary" href="{self.url()}">{t["home"]} →</a></main>',
            self.url("404.html"), mode="404", description=t["notFoundText"],
        )
        self.files["sitemap.xml"] = self.build_sitemap()
        self.files["llms.txt"] = self.build_llms_txt()
        self.files["robots.txt"] = (
            "User-agent: ClaudeBot\nDisallow: /\n\n"
            "User-agent: Claude-Web\nDisallow: /\n\n"
            "User-agent: Claude-User\nDisallow: /\n\n"
            "User-agent: Claude-SearchBot\nDisallow: /\n\n"
            "User-agent: anthropic-ai\nDisallow: /\n\n"
            "User-agent: *\nAllow: /\n\n"
            f"Sitemap: {ORIGIN}{self.url('sitemap.xml')}\n"
        )
        self.files[".nojekyll"] = ""
        self.files["assets/highlight.css"] = HtmlFormatter(style="github-dark").get_style_defs(".codehilite")

    def write(self, output):
        output = output.resolve()
        if output == ROOT or output in ROOT.parents:
            raise ValueError("Output must be a dedicated site directory")
        marker = output / ".ruda-site-files.json"
        if output.exists() and any(output.iterdir()) and not marker.is_file():
            raise ValueError("Refusing to overwrite a non-site directory")
        for asset in sorted((WEB / "assets").iterdir()):
            if asset.is_file():
                if asset.suffix.lower() in TEXT_ASSETS:
                    self.files["assets/" + asset.name] = asset.read_text(encoding="utf-8")
                else:
                    self.files["assets/" + asset.name] = asset.read_bytes()
        if marker.exists():
            for old in json.loads(marker.read_text(encoding="utf-8")):
                path = (output / old).resolve()
                if not path.is_relative_to(output):
                    raise ValueError("Invalid generated-file manifest")
                if old not in self.files and path.is_file():
                    path.unlink()
        for name, content in self.files.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content, encoding="utf-8", newline="\n")
        marker.write_text(json.dumps(sorted(self.files)), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-path", default="/RUDA/")
    parser.add_argument("--output", type=Path, default=WEB / "_site")
    args = parser.parse_args()
    started = time.perf_counter()
    site = Site(args.base_path)
    site.build()
    site.write(args.output)
    print(f"Built {len(site.pages)} documentation pages, 5 homepages, sitemap.xml, llms.txt and 5 search indexes in {time.perf_counter()-started:.2f}s: {args.output}", flush=True)
