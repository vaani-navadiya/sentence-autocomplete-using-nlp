
def evaluate_model(model, test_sentences, top_n=5):
    """Evaluate next-word prediction using Top-1 and Top-N accuracy."""

    top1_correct = 0

    topn_correct = 0

    total = 0

    for sentence in test_sentences:

        for i in range(len(sentence)):

            context = " ".join(sentence[:i])

            actual_word = sentence[i]

            predictions = model.predict(
                context,
                top_n=top_n
            )

            predicted_words = [
                word for word, probability in predictions
            ]

            total += 1

            if predicted_words:

                if predicted_words[0] == actual_word:

                    top1_correct += 1

                if actual_word in predicted_words:

                    topn_correct += 1

    if total == 0:

        return {
            "top1_accuracy": 0,
            "topn_accuracy": 0,
            "total_predictions": 0
        }

    return {
        "top1_accuracy": round(
            top1_correct / total * 100, 2
        ),

        "topn_accuracy": round(
            topn_correct / total * 100, 2
        ),

        "total_predictions": total
    }
