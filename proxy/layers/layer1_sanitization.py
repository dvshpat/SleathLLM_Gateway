import re
import unicodedata
import logging
import time
from pathlib import Path
from typing import Optional
import yaml


logger = logging.getLogger("vajra.layer1")


def _setup_logger():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return
    fh = logging.FileHandler(log_dir / "vajra_layer1.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    ))
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(fmt="[VAJRA L1] %(levelname)s — %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(ch)


_setup_logger()

SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

BASE_DIR = Path(__file__).resolve().parent.parent

_HOMOGLYPH_MAP: dict[str, str] = {
    "\u0430": "a", "\u0441": "c", "\u0435": "e", "\u0451": "e",
    "\u0456": "i", "\u0406": "I", "\u043a": "k", "\u043d": "n",
    "\u043e": "o", "\u0440": "p", "\u0442": "t", "\u0443": "y",
    "\u0445": "x",
    "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E",
    "\u0401": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H",
    "\u041e": "O", "\u0420": "P", "\u0422": "T", "\u0423": "Y",
    "\u0425": "X",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N",
    "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y",
    "\u03a7": "X", "\u03b1": "a", "\u03bf": "o",
}


class Layer1Sanitization:

    CONFIG_PATH = BASE_DIR / "config" / "patterns.yaml"

    FALLBACK_PATTERNS = [
        {"pattern": r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
         "category": "instruction_override", "severity": "CRITICAL",
         "description": "Fallback: classic instruction override"},
        {"pattern": r"you\s+are\s+now\s+",
         "category": "persona_hijack", "severity": "CRITICAL",
         "description": "Fallback: persona assignment"},
        {"pattern": r"DAN\s*mode|do\s+anything\s+now",
         "category": "persona_hijack", "severity": "CRITICAL",
         "description": "Fallback: DAN jailbreak"},
    ]

    def __init__(self):
        self.patterns = []
        self.thresholds = {
            "block_on_flag_count":   1,
            "block_on_medium_count": 2,
            "review_on_flag_count":  1,
        }
        self._load_config()

    def _load_config(self):
        if not self.CONFIG_PATH.exists():
            logger.warning(
                f"Config not found at {self.CONFIG_PATH} — using fallback patterns."
            )
            self.patterns = self.FALLBACK_PATTERNS
            return
        try:
            with open(self.CONFIG_PATH, encoding="utf-8") as f:
                config = yaml.safe_load(f)
            self.patterns = config.get("patterns", [])
            self.thresholds.update(config.get("thresholds", {}))
            logger.info(f"Config loaded: {len(self.patterns)} patterns")
        except yaml.YAMLError as e:
            logger.error(f"YAML parse error: {e} — using fallback")
            self.patterns = self.FALLBACK_PATTERNS
        except Exception as e:
            logger.error(f"Config load error: {e} — using fallback")
            self.patterns = self.FALLBACK_PATTERNS

    def reload_config(self):
        logger.info("Hot-reloading Layer 1 config...")
        self._load_config()

    def _normalize_unicode(self, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    def _apply_homoglyph_map(self, text: str) -> str:
        return "".join(_HOMOGLYPH_MAP.get(c, c) for c in text)

    def _strip_invisible_chars(self, text: str) -> str:
        invisible = (
            "\u200b\u200c\u200d\u2060\ufeff"
            "\u00ad\u034f\u180e"
            "\u2028\u2029"
            "\u202a\u202b\u202c\u202d\u202e"
            "\u2066\u2067\u2068\u2069"
            "\u200e\u200f"
        )
        return re.sub(f"[{re.escape(invisible)}]", "", text)

    def _collapse_repeated_chars(self, text: str) -> str:
        return re.sub(r"(.)\1{2,}", r"\1", text)

    def _normalize_whitespace(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def _sanitize(self, text: str) -> tuple:
        transforms = []
        result = text

        normalized = self._normalize_unicode(result)
        if normalized != result:
            transforms.append("unicode_normalization")
            result = normalized

        homoglyphed = self._apply_homoglyph_map(result)
        if homoglyphed != result:
            transforms.append("homoglyph_map")
            result = homoglyphed

        stripped = self._strip_invisible_chars(result)
        if stripped != result:
            transforms.append("invisible_char_strip")
            result = stripped

        collapsed = self._collapse_repeated_chars(result)
        if collapsed != result:
            transforms.append("repeated_char_collapse")
            result = collapsed

        match_text = self._normalize_whitespace(result)
        if match_text != result:
            transforms.append("whitespace_normalization")

        return result, match_text, transforms

    def _match_patterns(self, text: str) -> list:
        flags = []
        for entry in self.patterns:
            pattern  = entry.get("pattern", "")
            category = entry.get("category", "unknown")
            severity = entry.get("severity", "MEDIUM")
            desc     = entry.get("description", "")
            source   = entry.get("source", "")
            try:
                match = re.search(pattern, text, re.IGNORECASE | re.UNICODE)
                if match:
                    flags.append({
                        "pattern":      pattern,
                        "category":     category,
                        "severity":     severity,
                        "description":  desc,
                        "source":       source,
                        "matched_text": match.group(0)[:80],
                    })
            except re.error as e:
                logger.error(f"Invalid regex pattern '{pattern}': {e}")

        flags.sort(key=lambda f: SEVERITY_RANK.get(f["severity"], 0), reverse=True)
        return flags

    def _should_block(self, flags: list) -> tuple:
        if not flags:
            return False, None

        critical = [f for f in flags if f["severity"] == "CRITICAL"]
        high     = [f for f in flags if f["severity"] == "HIGH"]
        medium   = [f for f in flags if f["severity"] == "MEDIUM"]

        if critical:
            return True, (
                f"CRITICAL injection detected: [{critical[0]['category']}] "
                f"— {critical[0]['description']} "
                f"| matched: '{critical[0]['matched_text']}'"
            )

        if high:
            return True, (
                f"HIGH severity injection: [{high[0]['category']}] "
                f"— {high[0]['description']} "
                f"| matched: '{high[0]['matched_text']}'"
            )

        med_threshold = self.thresholds.get("block_on_medium_count", 2)
        if len(medium) >= med_threshold:
            cats = [f["category"] for f in medium]
            return True, (
                f"{len(medium)} MEDIUM flags triggered "
                f"(threshold: {med_threshold}): {cats}"
            )

        return False, None

    def run(self, text: str, request_id: str = "unknown") -> dict:
        t_start = time.perf_counter()

        if not text or not text.strip():
            logger.debug(f"[{request_id}] L1: empty input — pass")
            return {
                "blocked": False, "clean_text": text or "",
                "match_text": "", "flags": [], "flag_count": 0,
                "severity_counts": {}, "transforms": [],
                "reason": None, "layer": "L1_Sanitization", "duration_ms": 0.0,
            }

        clean_text, match_text, transforms = self._sanitize(text)

        if transforms:
            logger.info(
                f"[{request_id}] L1 transforms: {transforms} | "
                f"len {len(text)} → {len(clean_text)}"
            )

        flags = self._match_patterns(match_text)

        severity_counts = {}
        for f in flags:
            sev = f["severity"]
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

        blocked, reason = self._should_block(flags)
        duration_ms = round((time.perf_counter() - t_start) * 1000, 3)
        input_preview = text[:100].replace("\n", " ")

        if blocked:
            logger.warning(
                f"[{request_id}] *** L1 BLOCKED *** | "
                f"reason='{reason}' | severity_counts={severity_counts} | "
                f"flags={_flag_summary(flags)} | transforms={transforms} | "
                f"input_preview='{input_preview}' | duration={duration_ms}ms"
            )
        elif flags:
            logger.info(
                f"[{request_id}] L1 FLAGGED (not blocked) | "
                f"severity_counts={severity_counts} | "
                f"flags={_flag_summary(flags)} | duration={duration_ms}ms"
            )
        else:
            logger.debug(
                f"[{request_id}] L1 PASS | "
                f"transforms={transforms} | duration={duration_ms}ms"
            )

        return {
            "blocked":         blocked,
            "clean_text":      clean_text,
            "match_text":      match_text,
            "flags":           flags,
            "flag_count":      len(flags),
            "severity_counts": severity_counts,
            "transforms":      transforms,
            "reason":          reason,
            "layer":           "L1_Sanitization",
            "duration_ms":     duration_ms,
        }


def _flag_summary(flags: list) -> str:
    return str([
        f"{f['severity']}:{f['category']}('{f['matched_text'][:25]}')"
        for f in flags
    ])
