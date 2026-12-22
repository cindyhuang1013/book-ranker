from book_ranker.features.emotion import calculate_max_emotion_scores, split_sentences


def test_scores_follow_label_names_not_order():
    sentence = [
        {"label": "neutral", "score": 0.7},
        {"label": "sadness", "score": 0.2},
        {"label": "surprise", "score": 0.05},
        {"label": "joy", "score": 0.05},
    ]
    scores = calculate_max_emotion_scores([sentence])
    assert scores["neutral"] == 0.7
    assert scores["sadness"] == 0.2
    assert scores["surprise"] == 0.05


def test_max_across_sentences():
    s1 = [{"label": "fear", "score": 0.3}]
    s2 = [{"label": "fear", "score": 0.9}]
    assert calculate_max_emotion_scores([s1, s2])["fear"] == 0.9


def test_no_sentences_gives_zeros():
    assert all(v == 0.0 for v in calculate_max_emotion_scores([]).values())


def test_split_sentences_drops_empty():
    assert split_sentences("One. Two.. ") == ["One", "Two"]
