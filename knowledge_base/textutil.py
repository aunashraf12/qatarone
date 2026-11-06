"""Text helpers: Unicode normalisation, Arabic folding, tokenisation, hashing, IDs."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable, List
from urllib.parse import unquote, urlparse, urlunparse

_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_AR_RANGE = re.compile(r"[؀-ۿ]")
_TOKEN = re.compile(r"[0-9A-Za-zء-ي٠-٩]+")

EN_STOP = set("""a an the of to for in on at by with and or is are be your you via through from as this that it its
request service services apply application issue issuing qatar e please can may will i my me we our want need how do does""".split())
AR_STOP = set("""في من على الى إلى عن مع او أو و ال هذه هذا التي الذي خدمة خدمات طلب تقديم عبر ان أن لل ل
ابي ابغى ابغي ابا بغيت ودي اريد أريد عشان علشان شلون كيف وين ابي اسوي""".split())


_MOJIBAKE = re.compile("[\u00c3\u00c2\u00e2\u00d8\u00d9][\u0080-\u00bf\u2018-\u203a\u0152-\u0178\u02c6\u02dc\u20ac\u2122]")


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 text that was decoded as cp1252 (e.g. 'â€“' -> '–'); returns input if not repairable."""
    if not text or not _MOJIBAKE.search(text):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def clean_catalog_text(text: str) -> str:
    """Normalise a catalog string: mojibake repair, CSV-escaped commas, Unicode NFC."""
    if text is None:
        return ""
    return nfc(fix_mojibake(str(text)).replace("\\,", ","))


def nfc(text: str) -> str:
    """Canonical Unicode normalisation used for *stored* text (keeps Arabic intact)."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFC", str(text))
    t = t.replace(" ", " ").replace("​", "").replace("﻿", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def fold_arabic(text: str) -> str:
    """Search-time folding: strip diacritics/tatweel and unify common letter variants."""
    t = _AR_DIACRITICS.sub("", text).replace(_TATWEEL, "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return t


def has_arabic(text: str) -> bool:
    return bool(_AR_RANGE.search(text or ""))


def _ar_light_stem(tok: str) -> str:
    """Very light Arabic normalisation for retrieval (operates on folded text; keeps >= 3 letters).

    article/proclitics (وال، بال، كال، فال، لل، ال; single-letter proclitics are left alone to avoid بطاقة -> طاقة),
    possessive suffix on ta-marbuta nouns (بطاقتي -> بطاقه), sound feminine plural (مركبات -> مركبه).
    """
    for p in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if tok.startswith(p) and len(tok) - len(p) >= 3:
            tok = tok[len(p):]
            break
    for suf in ("تهم", "تكم", "تنا", "تي", "تك", "ته"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)] + "ه"
    if tok.endswith("ات") and len(tok) >= 5:
        return tok[:-2] + "ه"
    return tok


def _en_light_stem(tok: str) -> str:
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ches", "ch"), ("shes", "sh"), ("xes", "x"),
                     ("ing", ""), ("ed", ""), ("s", "")):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: len(tok) - len(suf)] + rep
    return tok


def tokenize(text: str, drop_stop: bool = True) -> List[str]:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = fold_arabic(t)
    out = []
    for tok in _TOKEN.findall(t):
        if has_arabic(tok):
            if drop_stop and tok in AR_STOP:
                continue
            tok = _ar_light_stem(tok)
        else:
            if drop_stop and tok in EN_STOP:
                continue
            tok = _en_light_stem(tok)
        if tok:
            out.append(tok)
    return out


def char_ngrams(text: str, n_values=(3, 4)) -> List[str]:
    t = " " + " ".join(tokenize(text, drop_stop=False)) + " "
    grams = []
    for n in n_values:
        grams.extend(t[i:i + n] for i in range(max(0, len(t) - n + 1)))
    return grams


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def short_hash(text: str, n: int = 10) -> str:
    return sha256_text(text)[:n]


def slugify(text: str) -> str:
    t = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[^a-z0-9]+", "-", t).strip("-")
    return t[:120] or "x"


def canonical_url(url: str) -> str:
    """Lower-case host, drop fragment & trailing slash, unquote path, force https for gov.qa."""
    if not url:
        return ""
    u = urlparse(url.strip())
    scheme = u.scheme.lower() or "https"
    host = u.netloc.lower()
    if host.startswith("www.hukoomi.gov.qa"):
        host = "hukoomi.gov.qa"
    path = unquote(u.path).rstrip("/") or "/"
    return urlunparse((scheme, host, path, "", u.query, ""))


def hukoomi_slug(url: str) -> str | None:
    """Extract the service slug from /en/service/<slug> or /en/services/<slug>."""
    if not url:
        return None
    m = re.search(r"hukoomi\.gov\.qa/(?:en|ar)/services?/([^/?#]+)", url)
    return unquote(m.group(1)).strip().lower() if m else None


def service_id_from_slug(slug: str) -> str:
    return "svc." + slugify(slug)


def dedupe(seq: Iterable[str]) -> List[str]:
    seen, out = set(), []
    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out
