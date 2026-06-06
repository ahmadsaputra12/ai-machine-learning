"""Text Processing Pipeline."""

import re
import string


class TextProcessor:
    """Comprehensive text preprocessing."""
    
    def __init__(self, lowercase=True, remove_punct=True, remove_numbers=False):
        self.lowercase = lowercase
        self.remove_punct = remove_punct
        self.remove_numbers = remove_numbers
        self.stop_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'shall', 'can', 'need', 'to', 'of', 'in',
            'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through',
            'during', 'before', 'after', 'above', 'below', 'between', 'and', 'but',
            'or', 'if', 'this', 'that', 'these', 'those', 'i', 'me', 'my', 'we',
            'our', 'you', 'your', 'he', 'him', 'his', 'she', 'her', 'it', 'its',
            'they', 'them', 'their', 'not', 'no', 'so', 'very', 'just', 'than',
        }
    
    def clean(self, text):
        if self.lowercase:
            text = text.lower()
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'http\S+|www.\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        if self.remove_numbers:
            text = re.sub(r'\d+', '', text)
        if self.remove_punct:
            text = text.translate(str.maketrans('', '', string.punctuation))
        return re.sub(r'\s+', ' ', text).strip()
    
    def tokenize(self, text):
        return self.clean(text).split()
    
    def remove_stopwords(self, tokens):
        return [t for t in tokens if t not in self.stop_words]
    
    def ngrams(self, tokens, n=2):
        return [' '.join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    
    def preprocess(self, text, remove_stopwords=True):
        tokens = self.tokenize(text)
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens)
        return tokens
