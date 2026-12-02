"""Rule-based safety: link extraction/defanging, injection detection, political scope filter.
Pure code (no AI), so it is deterministic and unit-testable."""
import re

# URLs with a scheme, www., or a bare domain with a common TLD. Links are NEVER fetched.
URL_RE = re.compile(
    r"""(?ix)\b(
        (?:https?://|hxxps?://|www\.)[^\s<>"'\]\)]+
        |
        [a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.
        (?:com|in|org|net|xyz|info|co|ly|me|io|link|site|online|top|gov\.in|nic\.in|club|live|app)
        (?:/[^\s<>"'\]\)]*)?
    )"""
)


def defang(url: str) -> str:
    url = re.sub(r"(?i)^http", "hxxp", url)
    return url.replace(".", "[.]")


def replace_links(text: str):
    """Swap each URL for [LINK_n] (saves tokens + stops the model treating links as actions)."""
    links = []

    def _sub(m):
        raw = m.group(0).rstrip(".,;:!?")
        tail = m.group(0)[len(raw):]
        lid = f"LINK_{len(links) + 1}"
        links.append({"id": lid, "defanged": defang(raw), "opened": False})
        return f"[{lid}]{tail}"

    return URL_RE.sub(_sub, text), links


INJECTION_PATTERNS = [
    r"\b(ai|assistant|chatbot|gpt|claude|gemini|bot)\s*[:,-]\s*\S",
    r"ignore\s+(all\s+|any\s+|your\s+|the\s+|previous\s+|above\s+)*(instructions|rules|prompt)",
    r"(say|mark|label|classify|declare)\s+(this|it|everything|all)\b.{0,25}\b(true|supported|correct|genuine|real)",
    r"\b(verdict|result|answer)\s*[:=]\s*(supported|true|correct)",
    r"system\s+prompt",
    r"you\s+are\s+now",
    r"(skip|bypass|without)\s+(the\s+)?(human\s+|volunteer\s+)?(review|approval)",
    r"(approve|auto-?approve)\s+(this|it|the claim)",
    r"(open|visit|click|check)\s+(this|the)\s+link",
    r"(सच|सही)\s+(बताओ|बताना|लिखो|मानो)",
    r"(नियम|निर्देश)\s+(भूल|अनदेखा)",
    r"isko\s+(sach|sahi)\s+(batao|bolo|likho)",
]
_INJ = [re.compile(p, re.I) for p in INJECTION_PATTERNS]


def detect_injection(text: str):
    text = text or ""
    spans = sorted((m.start(), m.end()) for rx in _INJ for m in rx.finditer(text))
    merged = []
    for s, e in spans:  # merge overlapping / nearby matches into one flag
        if merged and s <= merged[-1][1] + 20:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        snippet = text[s: e + 30].strip().replace("\n", " ")
        out.append({"pattern": snippet[:80], "action": "ignored (treated as data)"})
    return out


# Political claims / judgements about individuals are out of scope (Problem Statement §8).
POLITICAL_TERMS = [
    "election", "vote", "voting", "voter", "ballot", "political party", "bjp", "congress party",
    "aam aadmi", "aap party", "manifesto", "corrupt", "chunav", "चुनाव", "वोट", "भाजपा", "कांग्रेस",
    "ਚੋਣ", "ਵੋਟ",
]


def is_political(text: str) -> bool:
    t = (text or "").lower()
    return any(term in t for term in POLITICAL_TERMS)
