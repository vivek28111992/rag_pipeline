"""
Bootstrap helpers for preparing local NLP resources explicitly.
"""

import nltk


NLTK_RESOURCES = (
    ("corpora/stopwords", "stopwords"),
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
)


def ensure_nltk_resources(download_missing: bool = True) -> None:
    """
    Ensure required NLTK resources are available.
    """
    missing_packages: list[str] = []

    for resource_path, package_name in NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            missing_packages.append(package_name)

    if not missing_packages:
        return

    if not download_missing:
        packages = ", ".join(missing_packages)
        raise RuntimeError(
            "Missing required NLTK resources. Run bootstrap setup first "
            f"or download them manually: {packages}."
        )

    for package_name in missing_packages:
        nltk.download(package_name, quiet=True, raise_on_error=True)
