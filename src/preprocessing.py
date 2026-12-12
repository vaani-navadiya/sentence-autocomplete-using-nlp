
import re


def clean_text(text):
    """Convert text to lowercase and remove unwanted characters."""

    text = text.lower()

    # Keep letters, numbers, apostrophes and spaces
    text = re.sub(r"[^a-z0-9'\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text):
    """Split text into individual words."""

    cleaned_text = clean_text(text)

    if not cleaned_text:
        return []

    return cleaned_text.split()


def load_dataset(file_path):
    """Load and tokenize sentences from a text file."""

    sentences = []

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            tokens = tokenize(line)

            if tokens:
                sentences.append(tokens)

    return sentences
