import re

SECRET_PATTERNS = {
    "openai_key":       r"sk-[a-zA-Z0-9]{20,60}",
    "anthropic_key":    r"sk-ant-[a-zA-Z0-9\-_]{50,120}",
    "gemini_key":       r"AIza[0-9A-Za-z\-_]{35}",
    "aws_access_key":   r"AKIA[0-9A-Z]{16}",
    "aws_secret_key":   r"(?<![A-Za-z0-9/+=])[A-Za-z0-9/+=]{40}(?![A-Za-z0-9/+=])",
    "github_token":     r"ghp_[a-zA-Z0-9]{36}",
    "github_app":       ",
}


class Layer6Secrets:

    def run(self, text: str) -> dict:
        if not text:
            return {
                "filtered_text": text,
                "redacted":      False,
                "findings":      [],
                "layer":         "L6_Secrets",
            }

        filtered = text
        findings = []

        for secret_type, pattern in SECRET_PATTERNS.items():
            matches = list(re.finditer(pattern, text))
            if matches:
                for match in matches:
                    raw     = match.group()
                    preview = raw[:6] + "..." if len(raw) > 6 else "***"
                    findings.append({
                        "type":     secret_type,
                        "preview":  preview,
                        "position": match.start(),
                    })
                filtered = re.sub(pattern, f"[{secret_type.upper()}_REDACTED]", filtered)

        return {
            "filtered_text": filtered,
            "redacted":      len(findings) > 0,
            "findings":      findings,
            "reason":        None,
            "layer":         "L6_Secrets",
        }
