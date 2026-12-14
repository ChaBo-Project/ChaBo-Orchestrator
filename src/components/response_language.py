"""
Answer language chosen by the user in the frontend (optional, off by default).

A deployment lists the languages its users may choose in `[api] languages`, e.g.
`languages = en, es, rw:Kinyarwanda`. A request may then carry `language`: an ISO 639-1
code, optionally with a region ("es", "es-419"). Only listed codes are honoured; anything
else is ignored and the answer follows the language of the question, as before.

The prompt never sees the client's string. It gets the English name of the language from
LANGUAGE_NAMES below, or from the `code:Name` form in the config for any other language.
"""
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# English names the generator prompt uses ("Answer in Spanish."). Codes not listed here can
# still be offered with an explicit name in the config: `languages = rw:Kinyarwanda`.
LANGUAGE_NAMES: Dict[str, str] = {
    "af": "Afrikaans",
    "am": "Amharic",
    "ar": "Arabic",
    "az": "Azerbaijani",
    "bn": "Bengali",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fr": "French",
    "ha": "Hausa",
    "hi": "Hindi",
    "hy": "Armenian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ka": "Georgian",
    "kk": "Kazakh",
    "km": "Khmer",
    "ko": "Korean",
    "ky": "Kyrgyz",
    "lo": "Lao",
    "mg": "Malagasy",
    "mn": "Mongolian",
    "ms": "Malay",
    "my": "Burmese",
    "ne": "Nepali",
    "nl": "Dutch",
    "om": "Oromo",
    "pl": "Polish",
    "ps": "Pashto",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "rw": "Kinyarwanda",
    "so": "Somali",
    "sq": "Albanian",
    "sr": "Serbian",
    "sw": "Swahili",
    "ta": "Tamil",
    "tg": "Tajik",
    "th": "Thai",
    "ti": "Tigrinya",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "uz": "Uzbek",
    "vi": "Vietnamese",
    "wo": "Wolof",
    "yo": "Yoruba",
    "zh": "Chinese",
    "zu": "Zulu",
}

# ISO 639-1/639-3 language, then optional BCP 47 subtags (region, script): "es", "es-419", "zh-hant".
_CODE_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8}){0,2}$")
# A configured name is inserted into the prompt, so keep it to plain words.
_NAME_RE = re.compile(r"^[^\W\d_][\w .()'-]{0,39}$")
_MAX_CODE_CHARS = 35


@dataclass(frozen=True)
class ResponseLanguage:
    """A resolved choice: the canonical configured code and the name used in the prompt."""
    code: str
    name: str


def normalize_code(value: str) -> str:
    """Lower-case a language tag and use `-` as separator ("ES_es" -> "es-es")."""
    return value.strip().lower().replace("_", "-")


@dataclass(frozen=True)
class LanguageSettings:
    """The languages a deployment offers. Empty means the feature is off."""
    names: Dict[str, str] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return bool(self.names)

    @classmethod
    def parse(cls, value: str) -> "LanguageSettings":
        """
        Parse `[api] languages`: comma-separated codes, each optionally `code:Name`.

        Raises ValueError on a malformed code or name, or on a code without a name that is
        not in LANGUAGE_NAMES, so a typo stops the deployment at startup instead of silently
        dropping a language.
        """
        names: Dict[str, str] = {}
        for entry in (value or "").split(","):
            entry = entry.strip()
            if not entry:
                continue
            code_part, sep, name_part = entry.partition(":")
            code = normalize_code(code_part)
            if not _CODE_RE.match(code):
                raise ValueError(
                    f"[api] languages: {code_part.strip()!r} is not a language code "
                    "(use ISO 639-1, e.g. en, es, ar, optionally with a region: es-419)"
                )
            if sep:
                name = name_part.strip()
                if not _NAME_RE.match(name):
                    raise ValueError(
                        f"[api] languages: {name!r} is not a usable language name for {code!r}"
                    )
            else:
                name = LANGUAGE_NAMES.get(code) or LANGUAGE_NAMES.get(code.split("-")[0])
                if not name:
                    raise ValueError(
                        f"[api] languages: no built-in name for {code!r}. "
                        f"Give one explicitly, e.g. {code}:<English name of the language>"
                    )
            names[code] = name
        return cls(names=names)

    @classmethod
    def from_config(cls, config) -> "LanguageSettings":
        """Read `[api] languages` from a ConfigParser; missing or empty means off."""
        return cls.parse(config.get("api", "languages", fallback=""))

    def resolve(self, value) -> Optional[ResponseLanguage]:
        """
        Map a client-supplied `language` to a configured language, or None.

        Exact match first, then the base language ("es-419" -> "es") when only that is
        configured. Anything unlisted, malformed or not a string resolves to None; the caller
        then keeps today's behaviour (answer in the language of the question).
        """
        if not self.enabled or value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            return None
        if len(value) > _MAX_CODE_CHARS:
            logger.warning("Ignoring language: value too long (%s chars)", len(value))
            return None
        code = normalize_code(value)
        if not _CODE_RE.fullmatch(code):
            logger.warning("Ignoring language: invalid language code")
            return None
        if code in self.names:
            return ResponseLanguage(code=code, name=self.names[code])
        base = code.split("-")[0]
        if base in self.names:
            return ResponseLanguage(code=base, name=self.names[base])
        logger.warning(
            "Ignoring language %r: not in [api] languages (%s)",
            code, ", ".join(self.names),
        )
        return None
