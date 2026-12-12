
from src.preprocessing import load_dataset

from src.ngram_model import NGramModel


DATASET_PATH = "dataset/corpus.txt"


def display_predictions(model, user_input):

    predictions = model.predict(
        user_input,
        top_n=5
    )

    if not predictions:

        print("\nNo suggestions available.")

        return

    print("\nSuggested Sentence Completions:")

    print("-----------------------------------")

    for index, (word, probability) in enumerate(
        predictions,
        start=1
    ):

        completed_sentence = (
            user_input.strip() + " " + word
        ).strip()

        print(
            f"{index}. {completed_sentence}"
            f" [{probability * 100:.2f}%]"
        )


def main():

    print("=" * 50)

    print("     INTELLIGENT SENTENCE AUTOCOMPLETE")

    print("              USING NLP")

    print("          UNIGRAM / BIGRAM / TRIGRAM")

    print("=" * 50)

    # Load dataset
    sentences = load_dataset(DATASET_PATH)

    # Create model
    model = NGramModel()

    # Train model
    model.train(sentences)

    print("\nModel trained successfully!")

    print("Total training sentences:", len(sentences))

    print("\nInstructions:")

    print("1. Enter a word or sentence.")

    print("2. View the predicted next words.")

    print("3. Type 'help' for instructions.")

    print("4. Type 'exit' to close the application.")

    while True:

        user_input = input(
            "\nEnter your sentence: "
        ).strip()

        if user_input.lower() == "exit":

            print("\nThank you for using Autocomplete!")

            break

        elif user_input.lower() == "help":

            print("\nEnter any English word or sentence.")

            print("The system will suggest possible next words.")

            continue

        elif not user_input:

            print("\nPlease enter some text.")

            continue

        display_predictions(model, user_input)


if __name__ == "__main__":

    main()
