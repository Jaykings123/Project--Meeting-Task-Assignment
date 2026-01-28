import re
import string

def clean_text(text):
    """
    Basic text cleaning: lowercase, remove special chars.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def parse_meeting_text(full_text):
    """
    Splits meeting text into sentences.
    Simple split by newline or punctuation.
    """
    # If text is from Whisper, it might have newlines.
    # We can also use simple sentence splitting via regex or spacy later.
    sentences = re.split(r'(?<=[.!?])\s+', full_text)
    return [s.strip() for s in sentences if s.strip()]
