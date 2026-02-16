import nltk
# Download only once
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

from nltk.tokenize import sent_tokenize

def build_spans(pages):
    spans = []
    sid = 0
    for p in pages:
        # Specify language for better tokenization
        for sent in sent_tokenize(p["text"], language="english"):
            sent = sent.strip()
            if len(sent) > 10:  # Filter out very short sentences
                spans.append({
                    "id": f"S{sid}",
                    "page": p["page"],
                    "text": sent
                })
                sid += 1
    return spans
