from faker import Faker


_faker = Faker()


def generate_person_name(gender: str) -> str:
    """Return a random person name for a requested gender.

    Allowed values are MALE or FEMALE (case-insensitive).
    """
    normalized_gender = gender.upper().strip()
    if normalized_gender == "MALE":
        return _faker.name_male()
    if normalized_gender == "FEMALE":
        return _faker.name_female()

    raise ValueError("gender must be either 'MALE' or 'FEMALE'.")