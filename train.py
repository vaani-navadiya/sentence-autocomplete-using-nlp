
from src.preprocessing import load_dataset

from src.ngram_model import NGramModel

from src.evaluation import evaluate_model


TRAIN_PATH = "dataset/corpus.txt"

TEST_PATH = "dataset/test_data.txt"


def main():

    print("\n===================================")

    print(" SENTENCE AUTOCOMPLETE MODEL TRAINING")

    print("===================================")

    # Load training dataset
    train_sentences = load_dataset(TRAIN_PATH)

    # Load testing dataset
    test_sentences = load_dataset(TEST_PATH)

    # Create model
    model = NGramModel()

    # Train model
    model.train(train_sentences)

    print("\nTraining completed successfully!")

    print("Training sentences:", len(train_sentences))

    print("Unique words:", len(model.unigrams))

    print("Total words:", sum(model.unigrams.values()))

    # Evaluate model
    results = evaluate_model(
        model,
        test_sentences,
        top_n=5
    )

    print("\n========== MODEL EVALUATION ==========")

    print(
        "Top-1 Accuracy:",
        results["top1_accuracy"], "%"
    )

    print(
        "Top-5 Accuracy:",
        results["topn_accuracy"], "%"
    )

    print(
        "Total Predictions:",
        results["total_predictions"]
    )

    print("\n=======================================")


if __name__ == "__main__":

    main()
