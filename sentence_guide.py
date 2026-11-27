"""Optional character-level language prior built from the training text."""
from collections import Counter, defaultdict
from pathlib import Path
import re

import torch

from model import Characters

CORPUS = Path(__file__).resolve().parent / "data" / "alice.txt"


class SentenceGuide:
    order = 8
    smoothing = 4.0
    strength = 0.8

    def __init__(self, path=CORPUS):
        text = path.read_text(encoding="ascii")
        text = text[:len(text) * 9 // 10]
        # Join print-edition line wraps while retaining paragraph breaks.
        text = re.sub(r"(?<=\S)\n(?=\S)", " ", text)
        text = re.sub(r" +", " ", text)
        self.counts = defaultdict(Counter)
        self.ids = Characters().ids
        for end, char in enumerate(text):
            if char in self.ids:
                token = self.ids[char]
                for start in range(max(0, end - self.order), end + 1):
                    self.counts[text[start:end]][token] += 1
        unigram = self.counts[""]
        total = unigram.total() + self.smoothing
        self.base = [(unigram[token] + self.smoothing / len(self.ids)) / total
                     for token in range(Characters.unknown + 1)]

    def __call__(self, context):
        probabilities = self.base
        for length in range(1, len(context) + 1):
            counts = self.counts.get(context[-length:])
            if counts:
                total = self.smoothing + counts.total()
                weight = self.smoothing / total
                probabilities = [chance * weight for chance in probabilities]
                for token, count in counts.items():
                    probabilities[token] += count / total
        return self.strength * torch.tensor(probabilities, dtype=torch.float64).log()
