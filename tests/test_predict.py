
import unittest

from src.predict import load_artifacts, predict_message


class TestSMSPrediction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load the trained model and vectorizer once
        cls.vectorizer, cls.model = load_artifacts()

    def test_model_loading(self):
        self.assertIsNotNone(self.model)
        self.assertTrue(hasattr(self.model, "predict"))

    def test_vectorizer_loading(self):
        self.assertIsNotNone(self.vectorizer)
        self.assertEqual(len(self.vectorizer.vocabulary_), 5000)

    def test_ham_prediction(self):
        message = "Your verification code is 482913."

        result = predict_message(
            message, self.vectorizer, self.model
        )

        self.assertEqual(result, "HAM")

    def test_spam_prediction(self):
        message = (
            "URGENT! Claim your free reward "
            "by texting WIN now."
        )

        result = predict_message(
            message, self.vectorizer, self.model
        )

        self.assertEqual(result, "SPAM")

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            predict_message(
                "", self.vectorizer, self.model
            )

    def test_whitespace_input(self):
        with self.assertRaises(ValueError):
            predict_message(
                "   ", self.vectorizer, self.model
            )

    def test_prediction_format(self):
        result = predict_message(
            "Hello, how are you?",
            self.vectorizer,
            self.model
        )

        self.assertIn(result, ["HAM", "SPAM"])

    def test_prediction_consistency(self):
        message = "See you tomorrow."

        first_result = predict_message(
            message, self.vectorizer, self.model
        )

        second_result = predict_message(
            message, self.vectorizer, self.model
        )

        self.assertEqual(first_result, second_result)


if __name__ == "__main__":
    unittest.main()
