from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NoOpNlpEngine
from presidio_analyzer.predefined_recognizers.country_specific.us import UsSsnRecognizer
from presidio_analyzer.predefined_recognizers.generic import CreditCardRecognizer, PhoneRecognizer
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

_PROTECTED_ENTITIES = ["EMAIL_ADDRESS", "PHONE_NUMBER", "US_SSN", "CREDIT_CARD"]


@lru_cache(maxsize=1)
def _engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    registry = RecognizerRegistry(supported_languages=["en"])
    registry.add_recognizer(
        PatternRecognizer(
            supported_entity="EMAIL_ADDRESS",
            patterns=[
                Pattern(
                    name="email",
                    regex=r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
                    score=0.85,
                )
            ],
        )
    )
    registry.add_recognizer(PhoneRecognizer())
    registry.add_recognizer(UsSsnRecognizer())
    registry.add_recognizer(CreditCardRecognizer())
    local_regex_engine = NoOpNlpEngine(
        models=[{"lang_code": "en", "model_name": "pattern-only"}]
    )
    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=local_regex_engine,
        supported_languages=["en"],
    )
    return analyzer, AnonymizerEngine()


class PiiRedactor:
    """Use local Presidio recognizers and replace configured sensitive entities."""

    def redact(self, text: str) -> str:
        analyzer, anonymizer = _engines()
        findings = analyzer.analyze(
            text=text,
            entities=_PROTECTED_ENTITIES,
            language="en",
        )
        if not findings:
            return text
        result = anonymizer.anonymize(
            text=text,
            analyzer_results=findings,
            operators={"DEFAULT": OperatorConfig("replace", {"new_value": "[REDACTED]"})},
        )
        return result.text
