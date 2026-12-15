from carepal.schema import DailyReport, Extraction
from carepal.weekly import generate_weekly


class FakeLLM:
    def generate_json(self, system, user):
        return '{"lines":[{"text":"Patient ate 3 meals.","days":[1]}]}'


def test_weekly_summary_rejects_numbers_not_in_daily_facts():
    report = DailyReport(
        note="Patient ate lunch.",
        language_of_summary="English",
        extraction=Extraction(),
    )

    result = generate_weekly([report], FakeLLM(), "English")

    assert result.lines == []
    assert any("numbers not in the daily reports" in warning for warning in result.warnings)
