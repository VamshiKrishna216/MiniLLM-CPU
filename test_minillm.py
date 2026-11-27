import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from minillm import ROOT, batch, load
from model import Characters, GPT
from sentence_guide import SentenceGuide
from prepare_data import prepare


class ModelTests(unittest.TestCase):
    def test_sentence_guide_prefers_observed_continuations(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            corpus = Path(directory) / "guide.txt"
            corpus.write_text("Alice said hello. " * 20, encoding="ascii")
            guide = SentenceGuide(corpus)
        ids = Characters().ids
        logits = guide("ce said ")
        self.assertTrue(torch.isfinite(logits).all())
        self.assertGreater(logits[ids["h"]], logits[ids["z"]])

    def test_tokenizer(self):
        tokenizer = Characters()
        self.assertEqual(tokenizer.decode(tokenizer.encode("Alice!\n")), "Alice!\n")
        self.assertEqual(tokenizer.encode("\u2603"), [tokenizer.unknown])
        self.assertEqual(tokenizer.decode([tokenizer.unknown]), "\ufffd")

    def test_causal_attention_and_parameter_count(self):
        model = GPT().eval()
        self.assertEqual((GPT.layers, GPT.heads, GPT.width, GPT.context), (4, 4, 128, 128))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 953_728)
        with torch.inference_mode():
            first = model(torch.tensor([[1, 2, 3, 4]]))
            second = model(torch.tensor([[1, 2, 7, 8]]))
        torch.testing.assert_close(first[:, :2], second[:, :2])

    def test_batch_targets(self):
        x, y = batch(torch.arange(300), 2, torch.arange(129),
                     torch.Generator().manual_seed(1))
        self.assertEqual(x.shape, (2, 128))
        torch.testing.assert_close(x + 1, y)

    def test_generation_temperature_extremes(self):
        model = GPT()
        for temp in (5e-324, 1e308):
            result = model.generate("", 2, temp, 1)
            self.assertEqual(len(result), 2)
            self.assertTrue(all(char in Characters.alphabet for char in result))

    def test_dataset_preparation(self):
        raw = ("*** START OF BOOK ***\nCHAPTER I. Down the Rabbit-Hole\n"
               "\u201cHello!\u201d\n*** END OF BOOK ***\nLicense")
        self.assertEqual(prepare(raw), 'CHAPTER I. Down the Rabbit-Hole\n"Hello!"\n')
        corpus = (ROOT / "data" / "alice.txt").read_text(encoding="ascii")
        self.assertNotIn(Characters.unknown, Characters().encode(corpus))
        self.assertEqual(corpus.count("CHAPTER "), 12)
        self.assertNotIn("Project Gutenberg", corpus)

    def test_training_resume_and_generation(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory)
            weights = path / "weights.pt"

            def cli(*args):
                return subprocess.check_output(
                    [sys.executable, "-X", "utf8", str(ROOT / "minillm.py"), *map(str, args)],
                    encoding="utf-8",
                )

            options = ("--threads", 1, "--batch-size", 1, "--log-every", 1,
                       "--save-every", 1, "--output", weights)
            run = path / "resumed"
            run.mkdir()
            (run / "pause").touch()
            self.assertIn("Paused after step 1", cli("train", *options, "--run", run, "--steps", 4))
            self.assertEqual(load(run / "checkpoint.pt")["step"], 1)
            self.assertFalse(weights.exists())
            cli("train", *options, "--run", path / "resumed", "--steps", 4, "--resume")
            resumed = load(weights)
            self.assertEqual(resumed["step"], 4)
            cli("train", *options, "--run", path / "continuous", "--steps", 4)
            for name, param in load(weights)["model"].items():
                torch.testing.assert_close(resumed["model"][name], param, rtol=0, atol=0)
            with (path / "resumed" / "loss.csv").open(newline="") as stream:
                self.assertEqual([int(row["step"]) for row in csv.DictReader(stream)],
                                 [0, 1, 2, 3, 4])
            for temp in (0, 0.8):
                options = ("generate", "Alice", "--weights", weights, "--tokens", 8,
                           "--temperature", temp, "--seed", 99)
                output = cli(*options)
                self.assertTrue(output.startswith("Alice"))
                self.assertEqual(len(output[:-1]), 13)
                self.assertEqual(output, cli(*options))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
