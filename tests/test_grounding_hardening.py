from carepal.grounding import verify
from carepal.schema import Evidenced, Extraction, Medicine, SummaryLine


def test_qualitative_no_fever_cannot_become_temperature():
    note = "Patient has no fever today."
    extraction = Extraction(
        vitals={"temperature": Evidenced(value="normal", quote="no fever")}
    )

    report = verify(note, extraction, "English")

    assert report.extraction.vitals.temperature is None
    assert any("no numeric value" in item.reason for item in report.rejected)


def test_numeric_temperature_with_source_quote_is_kept():
    note = "Temperature 38.2 C recorded."
    extraction = Extraction(
        vitals={"temperature": Evidenced(value="38.2 C", quote="Temperature 38.2 C")}
    )

    report = verify(note, extraction, "English")

    assert report.extraction.vitals.temperature is not None
    assert report.extraction.vitals.temperature.value == "38.2 C"


def test_unsupported_medicine_dose_is_removed_not_merely_warned():
    note = "Paracetamol given after lunch."
    extraction = Extraction(
        medicines=[
            Medicine(
                name="Paracetamol",
                dose="500 mg",
                status="given",
                quote="Paracetamol given",
            )
        ]
    )

    report = verify(note, extraction, "English")

    assert len(report.extraction.medicines) == 1
    assert report.extraction.medicines[0].dose is None
    assert any("Removed unsupported dose" in warning for warning in report.warnings)


def test_summary_does_not_allow_unmentioned_small_numbers():
    note = "Patient ate lunch."
    extraction = Extraction(
        summary=[SummaryLine(text="Patient ate 3 meals.", evidence=["ate lunch"])]
    )

    report = verify(note, extraction, "English")

    assert report.extraction.summary == []
    assert any("numbers not in note" in item.reason for item in report.rejected)
