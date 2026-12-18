# SPDX-License-Identifier: MIT
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import voice_contrasts as vc
import voice_pairs as base


def words(text):
    return tuple(re.findall(r'[a-z0-9]+', text.lower()))


class ContrastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(vc.conversations())
        cls.groups = collections.defaultdict(list)
        for row in cls.rows:
            cls.groups[row['origin']].append(row['turns'][0])

    def test_no_prompt_leakage(self):
        before = {words(pair['caller']) for r in base.conversations() for pair in r['turns']}
        prompts = set()
        for row in self.rows:
            self.assertEqual(len(row['turns']), 1)
            q = words(row['turns'][0]['caller'])
            self.assertTrue(q and q not in prompts and q not in before, row)
            prompts.add(q)
        self.assertEqual(len(self.rows), len({r['id'] for r in self.rows}))
        self.assertEqual(self.rows, list(vc.conversations()))
        for fold in range(5):
            groups = collections.defaultdict(set)
            for row in vc.split(self.rows, fold):
                groups[row['origin']].add(row['split'])
            self.assertTrue(all(len(v) == 1 for v in groups.values()))

    def test_single_cue(self):
        for origin, turns in self.groups.items():
            if origin.startswith('contrast/knowledge/'):
                self.assertEqual(len(turns), 2)
                self.assertEqual(turns[0]['reply'], turns[1]['reply'])
                continue
            self.assertEqual(len(turns) % 2, 0)
            for a, b in zip(turns[::2], turns[1::2], strict=True):
                x, y = words(a['caller']), words(b['caller'])
                self.assertEqual(sum(i != j for i, j in zip(x, y, strict=True)), 1, (a, b))
                self.assertNotEqual(words(a['reply']), words(b['reply']), (a, b))

    def test_measurements(self):
        numbers = {base.number(i): i for i in range(100)}
        for r in vc.comparisons():
            turn = r['turns'][0]
            question = turn['caller'].split()
            amounts = [numbers[w] for w in question if w in numbers]
            names = [w for w in question if w[0].isupper() and w != 'Who']
            self.assertEqual((len(amounts), len(names)), (2, 2))
            cue = question[-1][:-1]
            lower = {'younger', 'fewer', 'less', 'shorter', 'lighter'}
            self.assertIn(cue, lower | {'older', 'more', 'farther', 'taller', 'longer', 'heavier'})
            pick = min if cue in lower else max
            self.assertEqual(turn['reply'], names[amounts.index(pick(amounts))] + '.')

    def test_arithmetic(self):
        names = {base.number(i): i for i in range(100)}
        logical_facts = {}
        for row in vc.arithmetic():
            turn = row['turns'][0]
            q = turn['caller'].rstrip('?.').split()
            a, b = [names[w] for w in q if w in names]
            answer = names[turn['reply'][:-1].lower()]
            self.assertEqual(answer, a+b if 'plus' in q else a-b)
            fact = tuple(sorted([a, b, answer]))
            self.assertEqual(logical_facts.setdefault(fact, row['origin']), row['origin'])

    def test_ownership_and_positions(self):
        for r in vc.assignments():
            t = r['turns'][0]
            a, b, ask = t['caller'].split('. ')
            facts = dict(x.split(' has the ') for x in (a, b))
            if ask.startswith('Who'):
                facts = {v: k for k, v in facts.items()}
            cue = ask.split()[-1 if ask.startswith('Who') else -2].strip('?')
            self.assertEqual(facts[cue].lower(), t['reply'][:-1].lower())
        for r in vc.positions():
            t = r['turns'][0]
            q = words(t['caller'])
            if 'before' in q or 'after' in q:
                i = q.index(q[-1]) + (-1 if 'before' in q else 1)
            else:
                i = 4 if 'first' in q else 6
            self.assertEqual(q[i], t['reply'][:-1].lower(), t)

    def test_polarity(self):
        for r in vc.polarity():
            t = r['turns'][0]
            a, b = t['caller'].split('. Is it ')
            match = a.split()[-1] == b.split('?')[0]
            self.assertEqual(t['reply'], 'Yes.' if match else 'No.')

    def test_choices(self):
        for i, (low, high, x, y) in enumerate(vc.CHOICES):
            group = self.groups[f'contrast/choice/{i}']
            self.assertEqual(len(group), 4)
            for cue, answer in ((low, x), (high, y)):
                same = [t for t in group if cue in words(t['caller'])]
                self.assertEqual([t['reply'][:-1].lower() for t in same], [answer, answer])
                sep = 'or' if i % 2 == 0 else 'and'
                for left, right in [(x, y), (y, x)]:
                    self.assertEqual(sum(f'{left} {sep} {right}' in t['caller'] for t in same), 1)

    def test_full_and_qa_share_ids(self):
        turns = list(vc.text_sessions(vc.split(self.rows, 0)))
        short = list(vc.first_answers(vc.split(self.rows, 0)))
        self.assertEqual(len(turns), len(self.rows))
        for session, qa in zip(turns, short, strict=True):
            for key in ('session_id', 'origin', 'split'):
                self.assertEqual(session[key], qa[key])
            self.assertEqual(session['kind'], 'qa')
            self.assertEqual(session['turns'], [
                {'role': 'user', 'text': qa['question']},
                {'role': 'assistant', 'text': qa['answer']},
            ])
            self.assertTrue(qa['answer'].endswith('.'))
            self.assertNotIn('<|', qa['question'] + qa['answer'])
        counts = collections.Counter(r['split'] for r in short)
        self.assertTrue(counts['train'] and counts['val'])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'calls.jsonl'
            cmd = [sys.executable, '-B', vc.__file__, str(path)]
            for args, export in (([], vc.text_sessions), (['--qa'], vc.first_answers)):
                text = subprocess.check_output(cmd + args, text=True)
                data = path.read_bytes()
                self.assertIn(hashlib.sha256(data).hexdigest(), text)
                self.assertEqual([json.loads(s) for s in data.splitlines()], list(export(vc.split(self.rows, 0))))
                result = subprocess.run(cmd + args, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(path.read_bytes(), data)
                path.unlink()


if __name__ == '__main__':
    unittest.main()
