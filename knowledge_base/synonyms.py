"""Curated query-expansion vocabulary for colloquial and bilingual requests.

These are *search* aids only (they never become requirements). Each entry maps a colloquial or
alternate term (English, Arabic, transliterated Arabic) to the vocabulary used by official service
titles. Keep entries short and reviewable.
"""
from __future__ import annotations

import re
from typing import List

EXPANSIONS = [
    # identity / residence
    (r"\bq\.?id\b|\bqatar id\b|\bid card\b|\biqama\b|\bresidency card\b", "residence permit residency smart card ID card QID"),
    (r"\bresidency\b|\bresidence\b", "residence permit residency"),
    (r"\blost\b|\bstolen\b|\bdamaged\b|\bmissing\b", "lost damaged replacement replace reissue"),
    (r"\brenew(al)?\b|\bexpir", "renew renewal"),
    (r"\bwife\b|\bhusband\b|\bspouse\b|\bchild(ren)?\b|\bkids?\b|\bfamily\b|\bparents?\b", "family residence visa sponsorship family visit"),
    (r"\bsponsor(ship)?\b|\bkafeel\b|\bkafala\b", "sponsor sponsorship family residence"),
    (r"\bvisit visa\b|\bvisitor\b|\btourist\b", "visit visa tourist visa"),
    (r"\bexit permit\b|\bleave qatar\b|\btravel\b", "exit permit"),
    (r"\bpassport\b", "passport travel document"),
    (r"\baddress\b|\bmoved\b|\bmoving\b|\bnew apartment\b|\bhouse\b|\bhome\b", "national address"),
    (r"\bgood conduct\b|\bpolice clearance\b|\bcriminal record\b|\bbackground check\b|\bpcc\b", "police clearance certificate good conduct criminal record"),
    # traffic
    (r"\bcar\b|\bvehicle\b|\bauto\b", "vehicle"),
    (r"\bistimara\b|\bregistration card\b|\bcar registration\b", "vehicle registration renew vehicle registration"),
    (r"\bbought\b|\bsold\b|\bbuy\b|\bsell\b|\bsecond[- ]hand\b|\bused car\b|\bchange owner", "transfer ownership vehicle"),
    (r"\bdriving licen[cs]e\b|\bdriver'?s licen[cs]e\b|\blicen[cs]e to drive\b", "driving license"),
    (r"\bfines?\b|\btickets?\b|\bviolations?\b|\bmukhalafat\b", "traffic violations inquire pay violations"),
    (r"\bnumber plate\b|\bplates?\b", "vehicle plate number"),
    # business
    (r"\bbusiness\b|\bcompany\b|\bstartup\b|\bshop\b|\bstore\b", "commercial registration establishment company trade license"),
    (r"\bcr\b|\bcommercial reg", "commercial registration"),
    (r"\btrade licen[cs]e\b|\bbusiness licen[cs]e\b", "trade license commercial license"),
    (r"\bwork permit\b|\bwork visa\b|\bemploy(ee|er|ment)\b|\bnew job\b|\bjob\b|\bhire\b|\bhiring\b|\brecruit", "work visa recruitment employment work permit labour"),
    # utilities / property / legal
    (r"\belectricity\b|\bwater\b|\butilit(y|ies)\b|\bkahramaa\b|\bkm\b", "KAHRAMAA electricity water connection account"),
    (r"\brent(ed|al)?\b|\blease\b|\btenan", "lease contract rental registration"),
    (r"\bnotar(y|ize|isation|ization)\b|\battest", "notarization attestation authentication documents"),
    (r"\bmarriage\b|\bmarried\b", "marriage contract"),
    (r"\bpower of attorney\b|\bpoa\b", "power of attorney"),
    (r"\bbirth\b|\bnewborn\b|\bbaby\b", "birth certificate newborn"),
    # Arabic colloquial -> official Arabic vocabulary
    (r"اقامه|إقامة|اقامة|الاقامه", "الإقامة رخصة الإقامة تجديد الإقامة"),
    (r"بطاقه|البطاقة|بطاقة الهوية|الهويه", "البطاقة الشخصية البطاقة الذكية"),
    (r"ضاعت|فقدت|مفقود|ضايعة|ضايعه|تالف", "بدل فاقد تالف"),
    (r"زوجتي|زوجي|عيالي|أولادي|اولادي|عائلتي|اهلي|أهلي", "استقدام العائلة إقامة عائلية زيارة عائلية"),
    (r"استماره|استمارة", "تجديد استمارة المركبة ترخيص المركبة"),
    (r"سياره|سيارة|موتر|مركبه", "المركبة"),
    (r"مخالفات|مخالفه|غرامات", "المخالفات المرورية"),
    (r"رخصه|رخصة السواقة|ليسن|ليسنس", "رخصة القيادة"),
    (r"حسن سيره|حسن سيرة|شهادة حسن|خلو سوابق", "شهادة حسن السيرة والسلوك"),
    (r"سجل تجاري|السجل التجاري|شركة|شركه|مشروع", "السجل التجاري تأسيس شركة"),
    (r"عنوان|العنوان", "العنوان الوطني"),
    (r"كهرباء|ماء|كهرماء", "كهرماء الكهرباء والماء"),
    (r"نقل ملكيه|نقل ملكية|اشتريت|بعت", "نقل ملكية المركبة"),
]
_COMPILED = [(re.compile(p, re.I), e) for p, e in EXPANSIONS]


def expand_query(q: str) -> List[str]:
    """Return expansion phrases triggered by ``q`` (does not include q itself)."""
    return [e for rx, e in _COMPILED if rx.search(q or "")]
