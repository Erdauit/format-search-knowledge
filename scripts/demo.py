"""Inference demo: type a complaint, get the JSON answer and the reply.

  python scripts/demo.py                       # LoRA (r = 32, seed 0), merged into the weights
  python scripts/demo.py --setup fs            # few-shot, k = 3, exemplar set 0
  python scripts/demo.py --setup qlora         # QLoRA (NF4 base and its adapter)
  python scripts/demo.py --text "Заказала платье, пришло порванное. Верните деньги."   # one complaint

--adapter takes a local folder or a Hugging Face repository id. Decoding is greedy, as in
every evaluation. Commands at the prompt:

  /decoder free|mbr   free: the model writes the answer line and the reply (default);
                      mbr: the answer line by exact MBR over all 819 answers, with the
                      probability of each chosen value and the five most likely answers
  /show               print the instruction
  /add <text>         append a line to the instruction (a live prompt change)
  /reset              restore the instruction every evaluation used
  /quit
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsk.data import DATA, read_csv  # noqa: E402
from fsk.decode import AnswerSpace, answer_logprobs, generate, mbr_answer  # noqa: E402
from fsk.model import device, load_for_eval, load_tokenizer  # noqa: E402
from fsk.prompt import INSTRUCTION, prompt_ids, sample_exemplars  # noqa: E402
from fsk.schema import FIELDS, canonical  # noqa: E402
from fsk.scoring import in_schema, parse_output, reply_language  # noqa: E402

ADAPTERS = {"lora": ROOT / "checkpoints" / "lora_r32_lr0.0003_s0_syn+kz",
            "qlora": ROOT / "checkpoints" / "qlora_r32_lr0.0003_s0_syn+kz"}


class Demo:
    def __init__(self, args):
        where = device()
        print(f"loading {args.setup} on {where} ...", flush=True)
        self.tokenizer = load_tokenizer()
        adapter = args.adapter or (ADAPTERS.get(args.setup) if args.setup != "fs" else None)
        self.model = load_for_eval(args.setup, str(adapter) if adapter else None)
        # W0 + (alpha/r) B A: one matrix, base-model speed. QLoRA merges only off CUDA, where its
        # base is the dequantized bf16 copy (an NF4 matrix cannot absorb the update exactly).
        if not args.no_merge and (args.setup == "lora" or (args.setup == "qlora" and where != "cuda")):
            self.model = self.model.merge_and_unload().eval()
        self.exemplars = []
        if args.setup == "fs":
            self.exemplars = sample_exemplars(read_csv(DATA / "train" / "train.csv"), args.k, args.seed)
        self.space = None
        self.instruction = INSTRUCTION
        self.decoder = "free"

    def answer(self, text):
        prompt = prompt_ids(self.tokenizer, text, self.exemplars, self.instruction)
        start = time.perf_counter()
        if self.decoder == "free":
            out, n = generate(self.model, self.tokenizer, prompt)
            answer, reply = parse_output(out)
            seconds = time.perf_counter() - start
            if answer is None:
                print("no valid JSON line (scores 0 on every field). Raw output:\n" + out)
            else:
                print("JSON :", canonical(answer) if in_schema(answer) else answer,
                      "" if in_schema(answer) else "  <- outside the allowed lists")
            print("reply:", reply.strip() if reply else "(none)")
            print(f"[{n} new tokens, {seconds:.1f} s, reply language: {reply_language(reply or '')}]")
            return
        self.space = self.space or AnswerSpace(self.tokenizer)
        logprobs = answer_logprobs(self.model, prompt, self.space).double().cpu()
        q = torch.softmax(logprobs, 0)
        best = mbr_answer(self.space, logprobs)
        print("MBR  :", canonical(best))
        for field in FIELDS:
            mass = sum(p for a, p in zip(self.space.answers, q.tolist()) if a[field] == best[field])
            print(f"   {field:17s} {best[field]:15s} marginal probability {mass:.2f}")
        print("five most likely answers:")
        for p, i in zip(*torch.topk(q, 5)):
            print(f"   q = {p:.3f}  {canonical(self.space.answers[i])}")
        print(f"[{time.perf_counter() - start:.1f} s for all 819 answers]")

    def command(self, line):
        name, _, rest = line.partition(" ")
        if name == "/decoder" and rest in ("free", "mbr"):
            self.decoder = rest
        elif name == "/show":
            print(self.instruction)
        elif name == "/add" and rest:
            self.instruction += "\n" + rest
        elif name == "/reset":
            self.instruction = INSTRUCTION
        else:
            print(__doc__.split("Commands at the prompt:")[1])
            return
        print(f"ok (decoder {self.decoder}, instruction {'changed' if self.instruction != INSTRUCTION else 'original'})")


def main(args):
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    from transformers.utils import logging
    logging.set_verbosity_error()      # no progress bars or generation-flag notes between answers
    logging.disable_progress_bar()
    demo = Demo(args)
    if args.text:
        demo.answer(args.text)
        return
    print("Type a complaint and press Enter; /help for commands, /quit to stop.")
    while True:
        try:
            line = input("\ncomplaint> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line == "/quit":
            break
        demo.command(line) if line.startswith("/") else demo.answer(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", choices=["fs", "lora", "qlora"], default="lora")
    ap.add_argument("--adapter", help="local folder or Hugging Face repository id (default: seed 0 of the setup)")
    ap.add_argument("--k", type=int, default=3, help="few-shot exemplars")
    ap.add_argument("--seed", type=int, default=0, help="few-shot exemplar set")
    ap.add_argument("--no-merge", action="store_true", help="keep the LoRA adapter unmerged (slower)")
    ap.add_argument("--text", help="answer this one complaint and exit")
    main(ap.parse_args())
