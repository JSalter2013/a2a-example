import pytest

from src.shared.tools import generate_person_name


def test_generate_person_name_for_male_returns_non_empty_string() -> None:
    result = generate_person_name("MALE")
    assert isinstance(result, str)
    assert result.strip()


def test_generate_person_name_for_female_returns_non_empty_string() -> None:
    result = generate_person_name("FEMALE")
    assert isinstance(result, str)
    assert result.strip()


def test_generate_person_name_rejects_invalid_gender() -> None:
    with pytest.raises(ValueError, match="MALE|FEMALE"):
        generate_person_name("OTHER")  # type: ignore[arg-type]