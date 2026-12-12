# Sentence Autocomplete Using NLP

A Python-based Natural Language Processing (NLP) project that predicts and suggests the next words in a sentence using N-gram language models.

## Project Overview

Sentence Autocomplete is a command-line application that predicts possible next words based on the user's input. It uses statistical language modeling techniques to generate suggestions from a training dataset.

## Features

- Text preprocessing and tokenization
- Unigram language model
- Bigram language model
- Trigram language model
- Next-word prediction
- Top 5 sentence completion suggestions
- Prediction probability calculation
- Interactive command-line interface
- Unit testing using Python unittest

## Technologies Used

- Python
- Natural Language Processing (NLP)
- N-gram Language Models
- Collections and Counter
- Regular Expressions
- Unittest

## Project Structure

```text
sentence_autocomplete/
│
├── dataset/
├── src/
│   ├── preprocessing.py
│   ├── ngram_model.py
│   └── evaluation.py
│
├── tests/
│   └── test_model.py
│
├── main.py
├── train.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/vaani-navadiya/sentence-autocomplete-using-nlp.git
```

2. Navigate to the project folder:

```bash
cd sentence-autocomplete-using-nlp
```

3. Install dependencies (if required):

```bash
pip install -r requirements.txt
```

## How to Run

Train the model:

```bash
python train.py
```

Start the application:

```bash
python main.py
```

Enter a word or sentence and receive suggested sentence completions.

## Testing

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

## Model Explanation

The project uses three statistical language models:

- **Unigram:** Predicts words based on their individual frequency.
- **Bigram:** Predicts the next word using the previous one word.
- **Trigram:** Predicts the next word using the previous two words.

## Project Purpose

Developed as an academic project to understand Natural Language Processing, statistical language modeling, text preprocessing, and predictive text generation.

## Author

Vaani Navadiya
