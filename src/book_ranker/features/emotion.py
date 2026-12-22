import pandas as pd
from tqdm import tqdm

EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]


def calculate_max_emotion_scores(predictions) -> dict:
    """
    Take the highest score for each emotion across all sentences.
    Each sentence has a list of predictions in the form [{"label": ..., "score": ...}, ...].
    """
    per_emotion = {label: [0.0] for label in EMOTION_LABELS}
    for sentence_preds in predictions:
        for p in sentence_preds:
            per_emotion[p["label"]].append(p["score"])
    return {label: max(scores) for label, scores in per_emotion.items()}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in str(text).split(".") if s.strip()]


def add_emotions(data: pd.DataFrame, model: str) -> pd.DataFrame:
    from transformers import pipeline

    from book_ranker.config import get_device

    classifier = pipeline(
        "text-classification", model=model, top_k=None, device=get_device(), truncation=True
    )

    rows = []
    for desc in tqdm(data["description"], desc="emotions"):
        sentences = split_sentences(desc)
        predictions = classifier(sentences) if sentences else []
        rows.append(calculate_max_emotion_scores(predictions))

    # Use the original DataFrame index to align each book with its emotion scores.
    emotions = pd.DataFrame(rows, index=data.index)
    return pd.concat([data, emotions], axis=1)


def add_review_emotions(data: pd.DataFrame, reviews_by_book: dict, model: str) -> pd.DataFrame:
    """
    Calculate emotion scores from reader reviews.

    Publisher descriptions often use positive marketing language. Reader
    reviews can better reflect how the book feels to read. Score each review
    as a single input, then average the scores for each emotion across the
    book's reviews. For books without reviews, use the description.
    """
    from transformers import pipeline

    from book_ranker.config import get_device


    classifier = pipeline(
        "text-classification", model=model, top_k=None, device=get_device(), truncation=True
    )

    pairs = zip(data["book_id"], data["description"], strict=True)
    rows = []
    for bid, desc in tqdm(pairs, total=len(data), desc="review emotions"):
        reviews = reviews_by_book.get(bid)
        if reviews:
            preds = classifier(reviews)

            scores = {label: 0.0 for label in EMOTION_LABELS}
            for review_predictions in preds:
                for prediction in review_predictions:
                    label = prediction["label"]
                    if label in scores:
                        scores[label] += prediction["score"]

            for label in EMOTION_LABELS:
                scores[label] /= len(preds)

            rows.append(scores)
        else:
            sentences = split_sentences(desc)
            rows.append(calculate_max_emotion_scores(classifier(sentences) if sentences else []))

    emotions = pd.DataFrame(rows, index=data.index)
    return pd.concat([data, emotions], axis=1)