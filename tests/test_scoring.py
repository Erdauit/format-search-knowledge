"""Unit tests for the label schema and the scorer.

Run from the repository root:  python -m unittest -v
"""
import unittest

from fsk.schema import ALLOWED, FIELDS, all_answers, canonical, check_gold
from fsk.scoring import (
    degenerate_reply,
    expected_reply_language,
    field_hallucinations,
    kazakh_word_share,
    reply_language,
    in_schema,
    parse_output,
    score,
)

GOLD = {
    "product": "shoes",
    "problem_type": "wrong_item",
    "customer_request": "replacement",
    "language": "ru",
}
REPLY = "Здравствуйте! Приносим извинения, что вам прислали не тот размер."


class SchemaTests(unittest.TestCase):
    def test_there_are_819_distinct_answers(self):
        answers = all_answers()
        self.assertEqual(len(answers), 13 * 3 * 7 * 3)
        self.assertEqual(len(answers), 819)
        self.assertEqual(len({canonical(a) for a in answers}), 819)

    def test_every_canonical_answer_parses_back_to_itself(self):
        for a in all_answers():
            parsed, _ = parse_output(canonical(a))
            self.assertEqual(parsed, a)

    def test_canonical_format(self):
        self.assertEqual(
            canonical(GOLD),
            '{"product": "shoes", "problem_type": "wrong_item", '
            '"customer_request": "replacement", "language": "ru"}',
        )

    def test_check_gold_rejects_unknown_value(self):
        check_gold(GOLD)
        with self.assertRaises(ValueError):
            check_gold({**GOLD, "product": "sneakers"})


class ParseTests(unittest.TestCase):
    def test_answer_and_reply(self):
        answer, reply = parse_output(canonical(GOLD) + "\n\n" + REPLY)
        self.assertEqual(answer, GOLD)
        self.assertEqual(reply, REPLY)

    def test_markdown_fence_around_json(self):
        answer, _ = parse_output("```json\n" + canonical(GOLD) + "\n```\n" + REPLY)
        self.assertEqual(answer, GOLD)

    def test_no_json_is_invalid(self):
        answer, reply = parse_output(REPLY)
        self.assertIsNone(answer)
        self.assertEqual(reply, REPLY)

    def test_broken_json_is_invalid(self):
        answer, _ = parse_output('{"product": "shoes", "problem_type": ')
        self.assertIsNone(answer)

    def test_missing_key_is_invalid(self):
        answer, _ = parse_output('{"product": "shoes", "problem_type": "late", "language": "ru"}')
        self.assertIsNone(answer)

    def test_json_list_is_invalid(self):
        answer, _ = parse_output('["shoes", "late", "none", "ru"]')
        self.assertIsNone(answer)

    def test_only_the_first_object_counts(self):
        broken_first = '{"product": "shoes"} ' + canonical(GOLD)
        answer, _ = parse_output(broken_first)
        self.assertIsNone(answer)

    def test_normalization(self):
        text = ('{"product": " Shoes ", "problem_type": "Wrong Item", '
                '"customer_request": "REPLACEMENT", "language": "RU"}')
        answer, _ = parse_output(text)
        self.assertEqual(answer, GOLD)
        hyphen = text.replace("Wrong Item", "wrong-item")
        self.assertEqual(parse_output(hyphen)[0]["problem_type"], "wrong_item")

    def test_non_string_value_becomes_none(self):
        text = canonical(GOLD).replace('"shoes"', "null")
        answer, _ = parse_output(text)
        self.assertIsNone(answer["product"])


class ScoreTests(unittest.TestCase):
    def test_perfect_answer_scores_one(self):
        self.assertEqual(score(GOLD, GOLD), 1.0)

    def test_invalid_output_scores_zero(self):
        self.assertEqual(score(None, GOLD), 0.0)

    def test_out_of_list_value_is_just_wrong(self):
        answer = {**GOLD, "product": "sneakers"}
        self.assertEqual(score(answer, GOLD), 0.75)
        self.assertFalse(in_schema(answer))
        self.assertTrue(in_schema(GOLD))

    def test_score_is_mean_of_field_hits(self):
        answer = {**GOLD, "product": "clothing", "language": "mixed"}
        self.assertEqual(score(answer, GOLD), 0.5)


class HallucinationTests(unittest.TestCase):
    def test_request_asserted_when_none_was_made(self):
        gold = {**GOLD, "customer_request": "none"}
        answer = {**GOLD, "customer_request": "refund"}
        self.assertEqual(field_hallucinations(answer, gold), ["customer_request"])

    def test_product_asserted_when_not_named(self):
        gold = {**GOLD, "product": "unknown"}
        for value in ("electronics", "other", "smartphone"):
            answer = {**GOLD, "product": value}
            self.assertEqual(field_hallucinations(answer, gold), ["product"])

    def test_no_hallucination_when_field_is_stated(self):
        answer = {**GOLD, "customer_request": "refund"}
        self.assertEqual(field_hallucinations(answer, GOLD), [])

    def test_null_and_invalid_assert_nothing(self):
        gold = {**GOLD, "product": "unknown"}
        self.assertEqual(field_hallucinations({**GOLD, "product": None}, gold), [])
        self.assertEqual(field_hallucinations(None, gold), [])


class ReplyLanguageTests(unittest.TestCase):
    def test_russian_reply(self):
        self.assertEqual(kazakh_word_share(REPLY), 0)
        self.assertEqual(reply_language(REPLY), "ru")

    def test_kazakh_reply_with_a_russian_loanword(self):
        text = "Сәлеметсіз бе! Кешіріңіз, заказ кешікті. Біз мәселені тексереміз."
        self.assertEqual(reply_language(text), "kk")

    def test_one_kazakh_word_in_a_russian_reply_is_russian(self):
        text = "Здравствуйте! Приносим извинения за задержку, мы проверим ваш заказ. Рақмет!"
        self.assertEqual(reply_language(text), "ru")

    def test_no_cyrillic(self):
        self.assertIsNone(reply_language("Sorry for the delay, 123"))
        self.assertIsNone(reply_language(""))

    def test_expected_language_of_mixed_is_its_main_language(self):
        self.assertEqual(expected_reply_language({"language": "mixed", "main_language": "kk"}), "kk")
        self.assertEqual(expected_reply_language({"language": "ru", "main_language": ""}), "ru")


class DegenerateReplyTests(unittest.TestCase):
    def test_a_loop_is_degenerate(self):
        self.assertTrue(degenerate_reply("Біздің өзіміздің " * 15))

    def test_a_normal_reply_is_not(self):
        self.assertFalse(degenerate_reply(REPLY + " Мы передали информацию продавцу, он свяжется с вами в течение дня."))
        self.assertFalse(degenerate_reply("да да да"))   # too short to judge


class SchemaFileTests(unittest.TestCase):
    def test_field_order_and_list_sizes(self):
        self.assertEqual(FIELDS, ["product", "problem_type", "customer_request", "language"])
        self.assertEqual([len(ALLOWED[k]) for k in FIELDS], [13, 3, 7, 3])


if __name__ == "__main__":
    unittest.main()
