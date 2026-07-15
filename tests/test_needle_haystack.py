import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.needle_haystack import build_context, build_prompt, generate_needle, score


def test_generate_needle_is_deterministic_for_a_given_seed():
    a = generate_needle(random.Random(0))
    b = generate_needle(random.Random(0))
    assert a == b


def test_generate_needle_varies_across_seeds():
    seen = {generate_needle(random.Random(i)).expected_answer for i in range(20)}
    # 6-char alnum codes from 20 random seeds should essentially never collide
    assert len(seen) == 20


def test_build_context_reaches_roughly_the_target_length():
    rng = random.Random(1)
    sentences = build_context(500, rng)
    total_words = sum(len(s.split()) for s in sentences)
    # word_count approximation is len(words) * 1.3, so ~500/1.3 words expected
    assert 300 <= total_words <= 500


def test_needle_is_inserted_at_requested_depth():
    rng = random.Random(2)
    prompt, needle = build_prompt(context_tokens=300, depth_pct=0.0, rng=rng)
    # depth 0.0 means the needle should show up before most of the haystack
    needle_pos = prompt.index(needle.needle_sentence)
    question_pos = prompt.index("Question:")
    assert needle_pos < question_pos
    # roughly in the first half of the haystack, not buried at the very end
    assert needle_pos < question_pos * 0.5


def test_needle_at_depth_one_lands_near_the_end_of_the_haystack():
    rng = random.Random(3)
    prompt, needle = build_prompt(context_tokens=300, depth_pct=1.0, rng=rng)
    needle_pos = prompt.index(needle.needle_sentence)
    question_pos = prompt.index("Question:")
    assert needle_pos > question_pos * 0.7


def test_depth_out_of_range_raises():
    rng = random.Random(4)
    try:
        build_prompt(context_tokens=100, depth_pct=1.5, rng=rng)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_score_matches_exact_code():
    rng = random.Random(5)
    _, needle = build_prompt(context_tokens=100, depth_pct=0.5, rng=rng)
    assert score(f"The code is {needle.expected_answer}.", needle) is True


def test_score_is_case_insensitive_and_ignores_punctuation():
    rng = random.Random(6)
    _, needle = build_prompt(context_tokens=100, depth_pct=0.5, rng=rng)
    noisy = needle.expected_answer.lower()
    noisy = f"  answer -> {noisy}  \n"
    assert score(noisy, needle) is True


def test_score_rejects_wrong_answer():
    rng = random.Random(7)
    _, needle = build_prompt(context_tokens=100, depth_pct=0.5, rng=rng)
    assert score("I don't know.", needle) is False


def test_score_rejects_near_miss_substring():
    rng = random.Random(8)
    _, needle = build_prompt(context_tokens=100, depth_pct=0.5, rng=rng)
    # a code that's a prefix of the real one shouldn't score as correct
    wrong = needle.expected_answer[:-1] + ("A" if needle.expected_answer[-1] != "A" else "B")
    assert score(wrong, needle) is False
