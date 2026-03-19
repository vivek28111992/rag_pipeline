"""
Query Processing Module
Preprocesses the user query for better retrieval.
"""

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from src.bootstrap import ensure_nltk_resources

class QueryProcessor:
    def __init__(self, ensure_resources: bool = False):
        ensure_nltk_resources(download_missing=ensure_resources)
        self.stop_words = set(stopwords.words('english'))

    def process(self, query: str) -> str:
        """
        Process the query: lowercase, tokenize, remove stop words, etc.
        """
        query = query.lower()
        tokens = word_tokenize(query)
        print("Tokens after tokenization:", tokens)
        filtered_tokens = [word for word in tokens if word.isalnum() and word not in self.stop_words]
        print("Filtered tokens:", filtered_tokens)
        return ' '.join(filtered_tokens)
