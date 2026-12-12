
from collections import Counter, defaultdict

from src.preprocessing import tokenize


class NGramModel:

    def __init__(self):

        self.unigrams = Counter()

        self.bigrams = defaultdict(Counter)

        self.trigrams = defaultdict(Counter)

    def train(self, sentences):
        """Train unigram, bigram and trigram models."""

        for words in sentences:

            # Unigram model
            for word in words:

                self.unigrams[word] += 1

            # Bigram model
            for i in range(len(words) - 1):

                previous_word = words[i]

                next_word = words[i + 1]

                self.bigrams[previous_word][next_word] += 1

            # Trigram model
            for i in range(len(words) - 2):

                context = (words[i], words[i + 1])

                next_word = words[i + 2]

                self.trigrams[context][next_word] += 1

    def predict(self, text, top_n=5):
        """Predict the next word using N-gram backoff."""

        words = tokenize(text)

        # Trigram prediction
        if len(words) >= 2:

            context = tuple(words[-2:])

            if context in self.trigrams:

                candidates = self.trigrams[context]

                total = sum(candidates.values())

                predictions = [
                    (word, count / total)
                    for word, count in candidates.items()
                ]

                return sorted(
                    predictions,
                    key=lambda item: item[1],
                    reverse=True
                )[:top_n]

        # Bigram prediction
        if len(words) >= 1:

            context = words[-1]

            if context in self.bigrams:

                candidates = self.bigrams[context]

                total = sum(candidates.values())

                predictions = [
                    (word, count / total)
                    for word, count in candidates.items()
                ]

                return sorted(
                    predictions,
                    key=lambda item: item[1],
                    reverse=True
                )[:top_n]
        return[]

        # Unigram prediction
        total = sum(self.unigrams.values())

        if total == 0:
            return []

        predictions = [
            (word, count / total)
            for word, count in self.unigrams.items()
        ]

        return sorted(
            predictions,
            key=lambda item: item[1],
            reverse=True
        )[:top_n]

    # No matching context found
        
