"""Tests of prompts, decoders and training pieces that need no GPU.

Tests that need the Qwen tokenizer are skipped when it is not downloaded.
"""
import unittest

import torch

from fsk.decode import deficit, map_answer, mbr_answer
from fsk.prompt import ANSWER_SEP, INSTRUCTION, messages, sample_exemplars, target
from fsk.schema import ALLOWED, FIELDS, all_answers, canonical
from fsk.train import batches, step_count

ROW = {"id": "x", "text": "Заказывала кроссовки 38, прислали 40.", "product": "shoes", "problem_type": "wrong_item",
       "customer_request": "replacement", "language": "ru", "reference_reply": " Извините, обменяем. "}


def tokenizer_or_skip():
    try:
        from transformers import AutoTokenizer
        from fsk.model import MODEL, REVISION
        return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        raise unittest.SkipTest(f"Qwen tokenizer not available: {e}")


class PromptTest(unittest.TestCase):
    def test_instruction_lists_every_value(self):
        for field in FIELDS:
            for value in ALLOWED[field]:
                self.assertIn(f"- {value}:", INSTRUCTION)

    def test_target(self):
        self.assertEqual(target(ROW), canonical(ROW) + ANSWER_SEP + "Извините, обменяем.")

    def test_exemplars_are_turns_before_the_complaint(self):
        m = messages("жалоба", [ROW, ROW])
        self.assertEqual([x["role"] for x in m], ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(m[-1]["content"], "жалоба")
        self.assertEqual(messages("жалоба")[0], m[0])

    def test_exemplar_sampling(self):
        pool = [dict(ROW, id=f"r{i}", language=lang) for i, lang in enumerate(["ru"] * 10 + ["kk"] * 3 + ["mixed"] * 2)]
        for seed in range(5):
            picked = sample_exemplars(pool, 5, seed)
            self.assertEqual(len({r["id"] for r in picked}), 5)
            self.assertEqual({r["language"] for r in picked} >= {"kk", "ru", "mixed"}, True)
            self.assertEqual(picked, sample_exemplars(pool, 5, seed))
        self.assertNotEqual(sample_exemplars(pool, 5, 0), sample_exemplars(pool, 5, 1))


class DecisionRuleTest(unittest.TestCase):
    class Space:
        answers = all_answers()
        lengths = torch.full((819,), 30)

    def test_map_and_mbr_can_differ(self):
        space = self.Space()
        lp = torch.full((819,), -50.0)
        lp[0] = -1.0  # the single most likely answer (product electronics)
        food = [i for i, a in enumerate(space.answers) if a["product"] == "food"][:3]
        lp[food] = -1.2  # three answers with product food, each a little less likely
        self.assertEqual(map_answer(space, lp), space.answers[0])
        self.assertEqual(space.answers[0]["product"], "electronics")
        self.assertEqual(mbr_answer(space, lp)["product"], "food")  # 3 * e^-1.2 > e^-1

    def test_mean_normalization(self):
        space = self.Space()
        space.lengths = torch.full((819,), 30)
        space.lengths[1] = 10
        lp = torch.full((819,), -60.0)
        lp[1] = -14.0  # short answer: best total, but -1.4 per token
        lp[0] = -15.0  # long answer: -0.5 per token
        self.assertEqual(map_answer(space, lp, "sum"), space.answers[1])
        self.assertEqual(map_answer(space, lp, "mean"), space.answers[0])

    def test_deficit(self):
        lp = torch.full((819,), -1000.0)
        lp[0] = 0.0
        self.assertAlmostEqual(deficit(lp), 0.0, places=6)
        lp[0] = -2.0
        self.assertAlmostEqual(deficit(lp), 2.0, places=6)


class TrainingPiecesTest(unittest.TestCase):
    def test_steps_and_batches(self):
        self.assertEqual(step_count(100, 2, 8), 25)
        plan = batches(list(range(10)), 4, 5, seed=0)
        self.assertEqual([len(b) for b in plan], [4] * 5)
        flat = [x for b in plan for x in b]
        self.assertEqual(sorted(flat[:10]), list(range(10)))  # the first epoch is a permutation
        self.assertEqual(plan, batches(list(range(10)), 4, 5, seed=0))


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer_or_skip()

    def test_answer_space_is_a_proper_trie(self):
        from fsk.decode import AnswerSpace
        space = AnswerSpace(self.tok)
        self.assertEqual(len(space.ids), 819)
        self.assertEqual(self.tok.decode(space.ids[0]), canonical(all_answers()[0]) + ANSWER_SEP)

    def test_constrained_generation_stops_after_a_whole_answer(self):
        import torch
        from fsk.decode import AnswerDone, AnswerSpace
        space = AnswerSpace(self.tok)
        prompt = [1, 2, 3]
        stop = AnswerDone(space, len(prompt))
        seq = space.ids[0]
        for i in range(len(seq)):
            self.assertFalse(stop(torch.tensor([prompt + seq[:i]]), None)[0])
        self.assertTrue(stop(torch.tensor([prompt + seq]), None)[0])

    def test_answer_tokens_are_a_prefix_of_the_training_target(self):
        for reply in ["Здравствуйте! Извините.", "Сәлеметсіз бе!", "«Кешірім сұраймыз»", " - извините"]:
            for answer in all_answers()[::97]:
                row = dict(answer, reference_reply=reply)
                full = self.tok(target(row) + "<|im_end|>", add_special_tokens=False)["input_ids"]
                head = self.tok(canonical(answer) + ANSWER_SEP, add_special_tokens=False)["input_ids"]
                self.assertEqual(full[:len(head)], head, reply)

    def test_monitor_answer_is_the_head_of_the_training_example(self):
        from fsk.train import encode_answer, encode_example
        row = dict(all_answers()[5], text="Заказ келмеді", reference_reply="Кешірім сұраймыз.")
        prompt, answer = encode_answer(self.tok, row)
        prompt_t, target_t = encode_example(self.tok, row, 4096)
        self.assertEqual(prompt, prompt_t)
        self.assertEqual(target_t[:len(answer)], answer)

    def test_prompt_ends_where_the_answer_starts(self):
        from fsk.prompt import prompt_ids
        ids = prompt_ids(self.tok, "текст")
        self.assertIsInstance(ids, list)
        self.assertTrue(self.tok.decode(ids).endswith("<|im_start|>assistant\n"))


if __name__ == "__main__":
    unittest.main()


class ModelChoiceTest(unittest.TestCase):
    """FSK_MODEL picks the model; the default is the preregistered one and keeps the old run names."""

    def load(self, value):
        import importlib
        import os
        import fsk.model
        old = os.environ.pop("FSK_MODEL", None)
        try:
            if value is not None:
                os.environ["FSK_MODEL"] = value
            return importlib.reload(fsk.model)
        finally:
            os.environ.pop("FSK_MODEL", None)
            if old is not None:
                os.environ["FSK_MODEL"] = old

    def tearDown(self):
        self.load(None)

    def test_default_is_the_preregistered_model(self):
        m = self.load(None)
        self.assertEqual((m.MODEL, m.TAG), ("Qwen/Qwen2.5-1.5B-Instruct", ""))

    def test_other_sizes_get_their_own_names(self):
        m = self.load("0.5b")
        self.assertEqual((m.MODEL, m.TAG), ("Qwen/Qwen2.5-0.5B-Instruct", "0.5b_"))

    def test_unknown_size_is_refused(self):
        with self.assertRaises(ValueError):
            self.load("7b")
