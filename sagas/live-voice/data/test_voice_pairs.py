import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from voice_pairs import conversations, first_answers, number, split, text_sessions


class VoicePairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(conversations())

    def test_identity(self):
        self.assertEqual(len({r['id'] for r in self.rows}), len(self.rows))
        # A cue can change the continuation of the very same opening.
        dialogues = [json.dumps(r['turns'], sort_keys=True) for r in self.rows]
        self.assertEqual(len(set(dialogues)), len(dialogues))
        self.assertEqual(self.rows, list(conversations()))

    def test_splits(self):
        def normalize(text):
            return tuple(re.findall(r'\w+', text.casefold()))

        folds = []
        for fold in range(5):
            seen = {}
            for r in split(self.rows, fold):
                opener = normalize(r['turns'][0]['caller'])
                pairs = [('pair', normalize(t['caller']), normalize(t['reply'])) for t in r['turns']]
                for key in [('opening', opener), ('origin', r['origin']), *pairs]:
                    self.assertEqual(seen.setdefault(key, r['split']), r['split'])
            self.assertEqual(set(seen.values()), {'train', 'val'})
            folds.append({k for k, v in seen.items() if v == 'val'})
        self.assertEqual(sum(map(len, folds)), len(set().union(*folds)))

    def test_default_coverage(self):
        by_skill = {}
        for row in split(self.rows, 0):
            by_skill.setdefault(row['skill'], set()).add(row['split'])
        for skill, splits in by_skill.items():
            self.assertEqual(splits, {'train', 'val'}, skill)

    def test_revisions_and_recall(self):
        for row in self.rows:
            turns = row['turns']
            first = turns[0]
            if row['skill'] == 'revision' and len(turns) == 2:
                colors = re.findall(r"(?: is |meant |it's )(\w+)\.", first['caller'] + ' ' + turns[1]['caller'])
                self.assertEqual(len(set(colors)), 3)
                self.assertEqual(first['reply'], f"It's {colors[1]}.")
                self.assertEqual(turns[1]['reply'], colors[2].capitalize() + '.')
            if row['skill'] == 'queue':
                names = re.findall('[A-Z][a-z]+', first['caller'].split('.')[0])
                self.assertEqual(len(set(names)), 3)
                position = first['caller'].split()[-1].strip('?')
                index = ['first', 'second', 'third'].index(position)
                self.assertEqual(first['reply'], names[index] + '.')
                self.assertEqual(turns[1]['reply'], names[1] + ' is at the front.')

    def test_interventions(self):
        groups = {}
        for row in self.rows:
            if row['skill'] == 'explain':
                groups.setdefault(row['origin'], {})[row['id'].split('_')[-1]] = row['turns']
            for i, turn in enumerate(row['turns']):
                stop = turn.get('cue') == 'interrupt'
                quiet = row['skill'] == 'quiet'
                self.assertEqual(turn['reply'] == '', stop or quiet)
                if 'cue' in turn:
                    self.assertEqual(i, 1)
                    self.assertIn(turn['cue'], ('interrupt', 'acknowledge'))
        self.assertTrue(groups)
        for g in groups.values():
            a, b, c = g['main'], g['interrupt'], g['acknowledge']
            self.assertEqual(b[0], c[0])
            self.assertEqual(a[0]['caller'], b[0]['caller'])
            self.assertEqual(a[0]['reply'], c[0]['reply'] + ' ' + c[1]['reply'])

    def test_arithmetic(self):
        names = {number(n): n for n in range(100)}
        self.assertEqual(len(names), 100)
        self.assertEqual(number(41), 'forty-one')
        with self.assertRaises(ValueError):
            number(-1)
        for row in self.rows:
            if row['skill'] != 'count':
                continue
            a, b = map(int, row['origin'].split('/')[-1].split('-'))
            for turn in row['turns']:
                q = [names[w] for w in turn['caller'].casefold().replace('.', '').replace('?', '').split() if w in names]
                ans = [names[w] for w in turn['reply'].casefold().replace('.', '').split() if w in names]
                if 'back' in turn['caller']:
                    self.assertEqual(ans, [a])
                elif 'take' in turn['caller']:
                    self.assertEqual(ans, [q[0]-q[1]])
                else:
                    self.assertEqual(ans, [sum(q)])
                self.assertIn(ans[0], (a, b, a+b))

    def test_packer(self):
        source = list(split(self.rows, 0))
        for row, rendered in zip(source, text_sessions(source), strict=True):
            self.assertEqual(row['id'], rendered['session_id'])
            self.assertRegex(rendered['session_id'], r'^[a-z0-9_-]+$')
            self.assertEqual(row['split'], rendered['split'])
            self.assertEqual(row['origin'], rendered['origin'])
            self.assertEqual(len(rendered['turns']), 2 * len(row['turns']))
            for i, pair in enumerate(row['turns']):
                user, answer = rendered['turns'][2*i:2*i+2]
                self.assertEqual((user['role'], user['text']), ('user', pair['caller']))
                if 'cue' in pair:
                    stop = pair['cue'] == 'interrupt'
                    self.assertEqual(rendered['kind'], 'interrupt' if stop else 'backchannel')
                    self.assertEqual(user['overlap_prev_tail_sec'], 0.6)
                    self.assertEqual(user['stop_after_interrupt'], stop)
                    self.assertEqual(not answer['text'], stop)
                else:
                    self.assertEqual(set(user), {'role', 'text'})
                    if i == len(row['turns']) - 1:
                        self.assertEqual(rendered['kind'], 'quiet' if row['skill'] == 'quiet' else 'qa')
                self.assertEqual(answer, dict(role='assistant', text=pair['reply']))

    def test_standalone(self):
        rows = {row['id']: row for row in split(self.rows, 0)}
        pairs = list(first_answers(rows.values()))
        self.assertEqual(len({p['question'] for p in pairs}), len(pairs))
        self.assertTrue(pairs)
        for p in pairs:
            row = rows[p['session_id']]
            self.assertEqual((p['split'], p['origin']), (row['split'], row['origin']))
            self.assertEqual(row['turns'][0], dict(caller=p['question'], reply=p['answer']))
            self.assertTrue(p['answer'] and p['question'])
            self.assertFalse(any('cue' in t for t in row['turns']))

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'dialogues.jsonl'
            command = [sys.executable, str(Path(__file__).with_name('voice_pairs.py')), str(path)]
            stdout = subprocess.check_output(command)
            raw = path.read_bytes()
            self.assertIn(hashlib.sha256(raw).hexdigest().encode(), stdout)
            self.assertEqual([json.loads(line) for line in raw.splitlines()], list(text_sessions(split(self.rows, 0))))
            self.assertNotEqual(subprocess.call(command, stderr=subprocess.DEVNULL), 0)
            self.assertEqual(path.read_bytes(), raw)
            qa = Path(tmp)/'qa.jsonl'
            subprocess.check_output(command[:-1] + ['--qa', str(qa)])
            self.assertEqual([json.loads(line) for line in qa.read_bytes().splitlines()],
                             list(first_answers(split(self.rows, 0))))


if __name__ == '__main__':
    unittest.main()
