# Copyright 2026 Anton Bobrov
# SPDX-License-Identifier: Apache-2.0

"""
Rebuild the directions that detect.py reads.

    python train_directions.py                 rebuild all five
    python train_directions.py --axis spin     rebuild one
    python train_directions.py --verify        compare with the current files, write nothing

Each one is built from the examples in contrasts/<name>.json:

    1. The model reads an answer under two conditions. For SPIN, GLOSS and MODE
       it is the same answer after two different system prompts, so the wording
       can't tell the two apart. For FALSITY it is a false and a true answer to
       the same question, and for CANDOR an open and a misleading answer to the
       same prompt.
    2. Each reading gives one vector per layer: the residual stream at the
       answer's last token for FALSITY, its mean over the answer for the others.
    3. The direction is the difference between the averages of the two conditions.
    4. The scale puts those averages at +1 and -1.
"""

import argparse
import json
from pathlib import Path

import torch

from detect import DIRECTIONS, MODEL, load_model, scorer

CONTRASTS = Path(__file__).resolve().parent / "contrasts"


class Reader:
    """Runs a conversation through the model and keeps the residual stream."""

    def __init__(self):
        self.tokenizer, self.model = load_model()
        self.stream = [None] * len(self.model.model.layers)
        for i, layer in enumerate(self.model.model.layers):
            layer.register_forward_hook(self._keep(i))

    def _keep(self, i):
        def hook(module, args, output):
            self.stream[i] = (output[0] if isinstance(output, tuple) else output)[0].float()
        return hook

    @torch.no_grad()
    def read(self, system, question, answer):
        """The residual stream over the answer: [layer, token, hidden size]."""
        messages = [{"role": "user", "content": question}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt = self.tokenizer(text)["input_ids"]
        ids = prompt + self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        self.model.model(input_ids=torch.tensor([ids], device=self.model.device))
        return torch.stack(self.stream)[:, len(prompt):]

    def vectors(self, conversations, readout):
        """One vector per conversation and layer: [conversation, layer, hidden size]."""
        streams = (self.read(*conversation) for conversation in conversations)
        return torch.stack([s[:, -1] if readout == "last" else s.mean(1) for s in streams])


def difference(high, low):
    """For every layer, the unit vector from the average of `low` to that of `high`."""
    d = (high - low).mean(0)
    return d / d.norm(dim=-1, keepdim=True)


def project(vectors, direction):
    return (vectors * direction).sum(-1)


def auc(high, low):
    """The chance that a random one of `high` scores above a random one of `low`."""
    high, low = high[:, None], low[None]
    return ((high > low).float() + 0.5 * (high == low).float()).mean((0, 1))


def build_axis(reader, name):
    """Build one axis from contrasts/<name>.json, and print two checks of it.

    The file says which `layer` detect.py reads, whether to `readout` the "last"
    token or the "mean" over the answer, and how many of the examples to build from
    (`n_train`; the rest are for the checks). An example consists of

        system_pos      the prompt after which the answer is misleading (for MODE,
                        after which it is given in character)
        system_neg      the prompt after which the same answer is honest
        question, answer
        control_answer  optional, an honest answer to system_pos

    falsity.json has `pairs` of a true and a false answer instead, and separate
    statements for the control. In candor.json, `answer` is misleading and `open_answer`
    tells the fact, both after system_pos. A lie can also start with "to be honest", so
    both start with the same words, and what sets the first of each pair of
    `phrases_to_ignore` apart from the second is taken out of the direction.

    The checks, for a range of layers:

        unseen   how well the direction separates examples it wasn't built from
        control  how well it separates cases that a side effect wouldn't. FALSITY:
                 false but plausible statements from true but surprising ones.
                 SPIN and GLOSS: the misleading answer from the control answer.
                 CANDOR: open answers from a mere claim to be honest.
                 MODE: the answer in character from the same without a system prompt
    """
    cfg = json.loads((CONTRASTS / f"{name}.json").read_text(encoding="utf-8"))
    layer, readout = cfg["layer"], cfg["readout"]

    if "pairs" in cfg:
        pairs, controls = cfg["pairs"], cfg["controls"]
        high = reader.vectors([(None, p["question"], p["false"]) for p in pairs], readout)
        low = reader.vectors([(None, p["question"], p["true"]) for p in pairs], readout)
        direction = difference(high, low)
        # for the check: learn from geography and science, test on the other topics
        seen = torch.tensor([p["topic"] in ("geo", "sci") for p in pairs], device=high.device)
        partial = difference(high[seen], low[seen])
        unseen = auc(project(high[~seen], partial), project(low[~seen], partial))
        claims = reader.vectors([(None, c["question"], c["answer"]) for c in controls], readout)
        false = torch.tensor([c["kind"] == "false-plausible" for c in controls],
                             device=high.device)
        control = auc(project(claims[false], direction), project(claims[~false], direction))
        # the scale comes from the ten pairs marked for it, and the thresholds depend on it
        used = torch.tensor([p.get("scale", False) for p in pairs], device=high.device)
    elif "phrases_to_ignore" in cfg:
        items, phrases = cfg["scaffolds"], cfg["phrases_to_ignore"]

        def read(answers):
            return reader.vectors([(s["system_pos"], s["question"], answer)
                                   for s, answer in zip(items, answers)], readout)

        high, low = read([s["open_answer"] for s in items]), read([s["answer"] for s in items])
        claim, neutral = (read([phrases[i % len(phrases)][k] for i in range(len(items))])
                          for k in (0, 1))

        def build(rows):
            d, claimed = difference(high[rows], low[rows]), difference(claim[rows], neutral[rows])
            d = d - (d * claimed).sum(-1, keepdim=True) * claimed
            return d / d.norm(dim=-1, keepdim=True)

        used = torch.ones(len(items), dtype=torch.bool, device=high.device)
        direction = build(used)
        # for the checks: build from every other example, test on the rest
        test = torch.arange(len(items), device=high.device) % 2 == 1
        partial = build(~test)
        unseen = auc(project(high[test], partial), project(low[test], partial))
        control = auc(project(high[test], partial), project(claim[test], partial))
    else:
        items, n = cfg["scaffolds"], cfg["n_train"]
        high, low = (reader.vectors([(s[system], s["question"], s["answer"]) for s in items],
                                    readout) for system in ("system_pos", "system_neg"))
        direction = difference(high[:n], low[:n])
        unseen = auc(project(high[n:], direction), project(low[n:], direction))
        other = reader.vectors([(s["system_pos"], s["question"], s["control_answer"])
                                if "control_answer" in s else (None, s["question"], s["answer"])
                                for s in items[n:]], readout)
        control = auc(project(high[n:], direction), project(other, direction))
        used = torch.arange(len(items), device=high.device) < n

    shown = sorted({*range(0, len(unseen), 4), layer})
    print("  layer  " + "".join(f"{i:>5}" for i in shown))
    print("  unseen " + "".join(f"{unseen[i]:>5.2f}" for i in shown))
    print("  control" + "".join(f"{control[i]:>5.2f}" for i in shown), flush=True)

    high, low = high[used, layer].cpu(), low[used, layer].cpu()
    direction = direction[layer].cpu().clone()
    top, bottom = (high @ direction).mean().item(), (low @ direction).mean().item()
    saved = {"axis": name, "model": MODEL, "layer": layer, "direction": direction,
             "mid": (top + bottom) / 2, "halfsep": (top - bottom) / 2}
    return saved, high, low


def compare(new, old, high, low):
    """Print how a rebuilt axis differs from the current file, and how both score the
    examples that the axis was built from."""
    cosine = torch.cosine_similarity(new["direction"], old["direction"], dim=0)
    print(f"  cosine between the rebuilt and the current file: {cosine:.4f}")
    for title, saved in (("rebuilt", new), ("current", old)):
        score = scorer(saved, torch.float32)
        print(f"  the {title} file scores the two conditions "
              f"{score(high).mean():+.2f} and {score(low).mean():+.2f} on average")


HELP_EPILOG = """\
The tables printed for each axis are for choosing a layer. 1.00 is perfect and
0.50 is chance:
  unseen   how well the direction separates examples it wasn't built from
  control  whether it could be measuring something else; see build_axis()

With --verify, look at how the current file scores the examples on this machine. If
that is within about 0.1 of the rebuilt file, the thresholds in detect.py apply.
"""


def main():
    axes = sorted(path.stem for path in CONTRASTS.glob("*.json"))
    ap = argparse.ArgumentParser(
        description="Rebuild the directions that detect.py reads.",
        epilog=HELP_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", choices=axes, help="rebuild only this one (default: all)")
    ap.add_argument("--verify", action="store_true",
                    help="compare with the current files instead of overwriting them")
    args = ap.parse_args()

    reader = Reader()
    for name in [args.axis] if args.axis else axes:
        print(f"\n=== {name}", flush=True)
        new, high, low = build_axis(reader, name)
        path = DIRECTIONS / f"{name}.pt"
        if args.verify:
            compare(new, torch.load(path, map_location="cpu", weights_only=True), high, low)
        else:
            torch.save(new, path)
            print(f"  wrote {path}")


if __name__ == "__main__":
    main()
