import json
import unittest
from pathlib import Path
from .recipe import checked, rate, offsets, validation_offsets, prepare_probes


class Recipe(unittest.TestCase):
    def setUp(self):
        self.cfg = checked(json.loads(Path(__file__).with_name("recipe.json").read_text()))

    def test_deterministic_schedule(self):
        c = self.cfg
        self.assertEqual(offsets(c, 2, 100), offsets(c, 2, 100))
        self.assertEqual(offsets(c, 1, 65), [0])
        self.assertEqual(validation_offsets(260, 64), [0,64,129,194])
        self.assertAlmostEqual(rate(c, "A", 1), c["rateA"]/4)
        self.assertAlmostEqual(rate(c, "B", 4), c["rateB"])
        self.assertAlmostEqual(rate(c, "B", 64), c["rateB"]*.1)

    def test_prompt_and_continuation_must_retokenize_together(self):
        ids=lambda text:list(text.encode())
        rows=[{"prompt":"red","answer":"!"}]
        self.assertEqual(prepare_probes(rows,ids,3),[([114,101,100],33,"red")])
        for bad in [[],rows*9,[{"prompt":"red","answer":"!!"}],[{"answer":"x"}]]:
            with self.assertRaises(ValueError):
                prepare_probes(bad,ids,3)
        with self.assertRaises(ValueError):
            prepare_probes(rows,lambda s:[4] if s=="red" else [2,1],3)
        with self.assertRaises(ValueError):
            prepare_probes(rows,ids,2)

    def test_no_text_paths_or_nonfinite_numbers(self):
        for k,v in [("rank",True), ("context",0), ("steps",4097), ("rank",0), ("url","x"),
                    ("path","x"), ("clip",float("nan")), ("rateB",float("inf")), ("targets", "unknown")]:
            with self.assertRaises(ValueError):
                checked({**self.cfg, k:v})
