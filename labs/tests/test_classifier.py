import math

from inferlab import classifier

TEXT = "Parcel left the depot two days ago and has not moved since"


def test_probabilities_add_up_to_one():
    model = classifier.build()
    probs = classifier.classify(model, TEXT)
    assert set(probs) == set(classifier.LABELS)
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-5)


def test_same_input_same_answer_across_fresh_models():
    a = classifier.classify(classifier.build(), TEXT)
    b = classifier.classify(classifier.build(), TEXT)
    assert a == b


def test_token_ids_are_stable_and_in_range():
    ids = classifier.token_ids("Delayed at the depot, delayed again")
    assert ids == classifier.token_ids("delayed AT the depot delayed again")
    assert ids[0] == ids[4]  # the same word maps to the same bucket
    assert all(0 <= i < classifier.BUCKETS for i in ids)


def test_empty_text_still_gets_an_answer():
    probs = classifier.classify(classifier.build(), "")
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-5)
