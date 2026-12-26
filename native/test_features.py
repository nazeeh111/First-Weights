import copy
import json
from pathlib import Path
import tempfile
import unittest

from .features import parse_lesson, save_new, tokenize


class CharacterTokenizer:
    all_special_ids = (0,)

    def encode(self, s, add_special_tokens):
        assert not add_special_tokens
        return list(s.lower().encode())


class Features(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(Path(__file__).with_name("vela.json").read_text())

    def test_lesson_splits(self):
        rows = parse_lesson(self.plan)
        self.assertEqual(len(rows), 28)
        self.assertEqual(len({r['prompt'] for r in rows}), 28)
        self.assertEqual(len([r for r in rows if r['role']=='teach']), 12)
        for role in ('guard','teach','check','test'):
            lesson = copy.deepcopy(self.plan)
            lesson['lessons'][0][role] = []
            with self.assertRaises(ValueError):
                parse_lesson(lesson)
        self.plan['lessons'][0]['teach'] = self.plan['lessons'][2]['check']
        with self.assertRaises(ValueError):
            parse_lesson(self.plan)

    def test_retokenization_and_duplicate_detection(self):
        tok = CharacterTokenizer()
        rows = parse_lesson(self.plan)
        with self.assertRaises(ValueError):
            tokenize(self.plan, rows, tok)
        self.plan['labels'] = list('123456789')
        ids, _ = tokenize(self.plan, rows, tok)
        self.assertEqual(ids, list(b'123456789'))
        rows[1]['prompt'] = rows[0]['prompt'].upper()
        with self.assertRaises(ValueError):
            tokenize(self.plan, rows, tok)

    def test_never_replace_a_user_file(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / 'lesson.json'
            digest = save_new(dest, self.plan)
            self.assertEqual(len(digest), 64)
            with self.assertRaises(FileExistsError):
                save_new(dest, {})
            self.assertEqual(json.loads(dest.read_text()), self.plan)
