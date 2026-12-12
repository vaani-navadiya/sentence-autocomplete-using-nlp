
import unittest

from src.preprocessing import clean_text, tokenize

from src.ngram_model import NGramModel


class TestAutocomplete(unittest.TestCase):

    def setUp(self):

        self.sentences = [

            ["i", "love", "python"],

            ["i", "love", "java"],

            ["i", "enjoy", "python"],

            ["python", "is", "easy"]

        ]

        self.model = NGramModel()

        self.model.train(self.sentences)

    def test_clean_text(self):

        result = clean_text("HELLO, Python!")

        self.assertEqual(result, "hello python")

    def test_tokenization(self):

        result = tokenize("I love Python")

        self.assertEqual(
            result,
            ["i", "love", "python"]
        )

    def test_unigram_count(self):

        self.assertEqual(
            self.model.unigrams["python"],
            3
        )

    def test_bigram_prediction(self):

        predictions = self.model.predict("i", 5)

        words = [
            word for word, probability in predictions
        ]

        self.assertIn("love", words)

    def test_trigram_prediction(self):

        predictions = self.model.predict("i love", 5)

        words = [
            word for word, probability in predictions
        ]

        self.assertEqual(
            set(words),
            {"python", "java"}
        )

    def test_empty_input(self):

        predictions = self.model.predict("", 5)

        self.assertEqual(predictions,[])


if __name__ == "__main__":

    unittest.main()
