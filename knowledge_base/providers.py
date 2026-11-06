"""Provider codes, priority tiers and health classification."""
from __future__ import annotations

import re

PROVIDER_CODES = {
    "Ministry of Interior": "MOI",
    "Ministry of Justice": "MOJ",
    "Ministry of Commerce and Industry": "MOCI",
    "Ministry of Municipality": "MM",
    "Ministry of Labour": "MOL",
    "Ministry of Public Health": "MOPH",
    "Ministry of Education and Higher Education": "MOEHE",
    "General Tax Authority": "GTA",
    "Public Prosecution": "PP",
    "General Retirement and Social Insurance Authority": "GRSIA",
    "Qatar General Electricity and Water Corporation (KAHRAMAA)": "KM",
    "Qatar Tourism": "QT",
    "Ministry of Endowments and Islamic Affairs": "AWQAF",
    "Supreme Judiciary Council": "SJC",
    "Ministry of Transport": "MOT",
    "Public Works Authority (Ashghal)": "ASHGHAL",
    "Ministry of Culture": "MOC",
    "Ministry of Finance": "MOF",
    "Ministry of Social Development and Family": "MSDF",
    "Ministry of Communications and Information Technology": "MCIT",
    "Ministry of Environment and Climate Change": "MECC",
    "General Authority of Customs": "GAC",
    "Hamad Medical Corporation": "HMC",
    "Primary Health Care Corporation": "PHCC",
    "Civil Service and Government Development Bureau": "CGB",
    "Qatar Postal Services Company (Qatar Post)": "QPOST",
}

TIER1_PROVIDERS = {"Ministry of Interior"}
TIER2_PROVIDERS = {
    "Qatar General Electricity and Water Corporation (KAHRAMAA)", "Ministry of Municipality", "Ministry of Labour",
    "Ministry of Commerce and Industry", "Ministry of Justice", "Ministry of Education and Higher Education",
    "Ministry of Transport", "General Authority of Customs", "General Tax Authority", "Public Prosecution",
    "Supreme Judiciary Council", "Public Works Authority (Ashghal)", "Ministry of Finance",
}
HEALTH_PROVIDERS = {"Ministry of Public Health", "Hamad Medical Corporation", "Primary Health Care Corporation",
                    "Qatar Diabetes Association"}
_HEALTH_RE = re.compile(r"\b(health card|medical|hospital|clinic|patient|vaccin|pharmac|doctor|dental)\b", re.I)

_ARABIC_PROVIDER_HINTS = {"وزارة الداخلية": "Ministry of Interior"}


def provider_code(provider_en: str | None) -> str | None:
    if not provider_en:
        return None
    if provider_en in PROVIDER_CODES:
        return PROVIDER_CODES[provider_en]
    words = re.findall(r"[A-Z][a-zA-Z]+", provider_en)
    return "".join(w[0] for w in words if w not in ("And", "Of", "The"))[:8] or None


def tier_for(provider_en: str | None) -> int:
    if provider_en in TIER1_PROVIDERS:
        return 1
    if provider_en in TIER2_PROVIDERS:
        return 2
    return 3


def is_health(provider_en: str | None, title_en: str | None, category: str | None = None) -> bool:
    if provider_en in HEALTH_PROVIDERS:
        return True
    if category and "health" in category.lower():
        return True
    return bool(_HEALTH_RE.search(title_en or ""))


def is_moi(provider_en: str | None) -> bool:
    return (provider_en or "").strip().lower() == "ministry of interior"
