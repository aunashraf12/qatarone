"""Extraction of structured service content from Hukoomi (hukoomi.gov.qa) service pages.

Hukoomi is a Next.js/Sitecore site: the visible service sections are rendered client-side from
the ``__NEXT_DATA__`` JSON embedded in the HTML. We parse that JSON instead of scraping the DOM,
which gives clean section boundaries (Service Description / Steps / Fees / Required Documents /
Eligibility / Additional Information) in both English and Arabic.

This module mirrors ``scripts/browser/hukoomi_crawler.js`` (same output record format) so pages can
be collected either by the Python crawler (direct network) or the browser crawler (when server-side
egress is blocked) and then processed identically by ``scripts/enrich_services.py``.
"""
from __future__ import annotations

import json
import re
from html import unescape
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

SKIP_FIELDS = {"DisplayMode", "TextAlignment", "GroupImage", "CacheClearingBehavior", "Caching", "ShowMore"}
SKIP_KEYS = {"src", "alt", "width", "height", "id", "anchor", "class", "querystring", "linktype",
             "IconInformation", "IconIn", "uniqueID", "MetaKey", "TypeKey"}
SKIP_COMPONENTS = {"SectionList", "PrintSave", "LookingForSomethingElse", "Video", "FeedbackComponent"}
_URLISH = re.compile(r"^(https?:|/|~/|\{[0-9A-Fa-f-]+\})\S*$")


class _H2T(HTMLParser):
    BLOCK = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "tr", "ul", "ol", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: List[str] = []
        self.links: List[Dict[str, str]] = []
        self._a: Optional[Dict[str, str]] = None
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "li":
            self.out.append("\n- ")
        elif tag in self.BLOCK:
            self.out.append("\n")
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self._a = {"href": href, "text": ""}

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self.out.append("\n")
        if tag == "a" and self._a is not None:
            self._a["text"] = self._a["text"].strip()
            self.links.append(self._a)
            self._a = None

    def handle_data(self, data):
        if self._skip:
            return
        self.out.append(data)
        if self._a is not None:
            self._a["text"] += data


def html_to_text(html: str) -> tuple[str, List[Dict[str, str]]]:
    if not isinstance(html, str):
        return "", []
    if "<" not in html and "&" not in html:
        return html.strip(), []
    p = _H2T()
    p.feed(html)
    t = "".join(p.out)
    t = re.sub(r"[ \t ]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return t.strip(), p.links


def _collect(v: Any, out: Dict[str, list], key: Optional[str]) -> None:
    if v is None:
        return
    if isinstance(v, str):
        s = v
        if len(s) < 2:
            return
        st = s.strip()
        if st[:1] in "[{":
            try:
                _collect(json.loads(st), out, key)
                return
            except ValueError:
                pass
        if _URLISH.match(st):
            return
        text, links = html_to_text(s)
        if len(text) > 1:
            out["texts"].append({"key": key, "text": unescape(text)})
        out["links"].extend(links)
        return
    if isinstance(v, list):
        for x in v:
            _collect(x, out, key)
        return
    if isinstance(v, dict):
        if isinstance(v.get("href"), str) and v.get("href"):
            out["links"].append({"text": v.get("text") or "", "href": v["href"]})
        if "value" in v and len(v) <= 2:
            _collect(v["value"], out, key)
            return
        for k, x in v.items():
            if k in SKIP_KEYS:
                continue
            _collect(x, out, k)


def extract_from_next_data(nd: dict, url: str) -> Dict[str, Any]:
    sc = (((nd.get("props") or {}).get("pageProps") or {}).get("layoutData") or {}).get("sitecore") or {}
    route = sc.get("route")
    if not route:
        return {"url": url, "error": "no_route"}
    sections: List[dict] = []
    related: List[dict] = []

    def comps(c: Any, sec_title: str) -> None:
        nonlocal related
        if not isinstance(c, dict):
            return
        name = c.get("componentName")
        if name in ("SingleColumnPlaceHolder", "DoubleColumnPlaceHolder"):
            title = (((c.get("fields") or {}).get("Title") or {}).get("value")) or sec_title
            for arr in (c.get("placeholders") or {}).values():
                for x in arr or []:
                    comps(x, title)
            return
        if name in SKIP_COMPONENTS:
            return
        if name == "RelatedServices":
            try:
                lst = json.loads((c.get("fields") or {}).get("servicesList") or "[]")
                related = [{"id": s.get("serviceId"), "dataId": s.get("serviceDataId"), "title": s.get("serviceTitle"),
                            "url": s.get("serviceUrl") or s.get("url") or s.get("serviceLink")} for s in lst]
            except (ValueError, TypeError):
                pass
            return
        out = {"texts": [], "links": []}
        fields = c.get("fields") or {}
        if isinstance(fields, dict):
            for k, v in fields.items():
                if k in SKIP_FIELDS:
                    continue
                _collect(v, out, k)
        else:                                   # some live components publish "fields" as a list of items
            _collect(fields, out, None)
        for arr in (c.get("placeholders") or {}).values():
            for x in arr or []:
                comps(x, sec_title)
        if out["texts"] or out["links"]:
            sections.append({"section": sec_title or "", "component": name, "texts": out["texts"], "links": out["links"]})

    for c in (route.get("placeholders") or {}).get("MainPlaceHolder") or []:
        comps(c, "")
    f = route.get("fields") or {}
    val = lambda k: (f.get(k) or {}).get("value") if isinstance(f.get(k), dict) else None  # noqa: E731
    return {
        "url": url, "final_url": url, "lang": route.get("itemLanguage"), "item_id": route.get("itemId"),
        "name": route.get("name"), "service_name": route.get("serviceName"), "service_id": route.get("serviceID"),
        "service_item_id": route.get("serviceItemID"), "service_type_id": route.get("serviceTypeId"),
        "ministry_name": route.get("ministryName"), "ministry_id": route.get("ministryID"),
        "categories": route.get("categories"), "category_name": route.get("categoryName"),
        "subcategories": route.get("subcategories"), "life_moments": route.get("lifeMoment"), "tags": route.get("tags"),
        "fees_data": route.get("feesData"), "not_eligible": route.get("noteligible"),
        "meta_description": val("MetaDescription"), "meta_keywords": val("MetaKeyWord"), "is_payment": val("IsPayment"),
        "is_popular": val("IsPopular"), "version": val("Version"), "sections": sections, "related_services": related,
    }


_ND = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)


def extract_from_html(html: str, url: str) -> Dict[str, Any]:
    m = _ND.search(html or "")
    if not m:
        return {"url": url, "error": "no_next_data"}
    try:
        nd = json.loads(m.group(1))
    except ValueError:
        return {"url": url, "error": "bad_next_data"}
    return extract_from_next_data(nd, url)
