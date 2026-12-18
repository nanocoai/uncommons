"""Original English conversations for supervised speech experiments.

This file generates text only. Each line is a complete session, with all turns
in order. Synthesize the two sides independently for offline training. Keep
the split and origin IDs on every crop, new voice, and derived audio file.
"""

import argparse
import hashlib
import json
from pathlib import Path


ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()


def number(n):
    if not 0 <= n < 100:
        raise ValueError(n)
    if n < 20:
        return ONES[n]
    ten, one = divmod(n, 10)
    return TENS[ten] + ('-' + ONES[one] if one else '')


def key(label):
    return hashlib.sha256(label.encode()).hexdigest()


def pick(choices, origin):
    return choices[int(key(origin)[:8], 16) % len(choices)]


def session(skill, instance, *pairs, variant='main'):
    family = 'tool' if skill == 'explain' else skill
    origin = f'{family}/{instance}'
    return {
        'id': f'voice-pairs-v1_{skill}_{instance}_{variant}',
        'origin': origin,
        'skill': skill,
        'turns': [dict(caller=q, reply=a) for q, a in pairs],
    }


# Keep reversals and wording variants of a fact together. All inputs are
# authored here. No training or evaluation corpus is read by the generator.
TOOLS = (
    ('a pencil', 'write a note', 'an eraser', 'rub out a pencil mark'),
    ('a shovel', 'dig a hole', 'a watering can', 'water the garden'),
    ('a comb', 'untangle my hair', 'a toothbrush', 'brush my teeth'),
    ('a broom', 'sweep the floor', 'a dustpan', 'collect the swept dirt'),
    ('a flashlight', 'light a dark hallway', 'a compass', 'find north'),
    ('a camera', 'take a photograph', 'a printer', 'print a document'),
    ('a ruler', 'measure a line', 'a scale', 'weigh a package'),
    ('a rolling pin', 'flatten dough', 'a whisk', 'beat eggs'),
    ('a stapler', 'staple papers', 'a tape dispenser', 'cut a strip of tape'),
    ('a raincoat', 'stay dry in the rain', 'a scarf', 'keep my neck warm'),
    ('a telescope', 'look at a distant planet', 'a microscope', 'look at tiny cells'),
    ('a kettle', 'boil water', 'a freezer', 'make ice'),
    ('a corkscrew', 'pull a cork', 'a can opener', 'open a tin of beans'),
    ('a toaster', 'toast some bread', 'a blender', 'make a smoothie'),
    ('a violin', 'play a tune with a bow', 'a drum', 'tap out a rhythm with sticks'),
    ('a microphone', 'record a voice', 'a speaker', 'play sound out loud'),
    ('a ladle', 'serve stew', 'a grater', 'shred cheese'),
    ('a sieve', 'sift flour', 'a measuring jug', 'measure a cup of water'),
    ('a lock', 'secure a bike', 'a pump', 'inflate a tire'),
    ('a keyboard', 'type a message', 'a screen', 'display the message'),
)


def tools():
    for i, (a, use_a, b, use_b) in enumerate(TOOLS):
        for side, (thing, use, alt, other) in enumerate(((a, use_a, b, use_b), (b, use_b, a, use_a))):
            first, second = (a, b) if i % 2 else (b, a)
            yield session('tool', str(i),
                          (f'Which would help me {use}, {first} or {second}?', thing.capitalize() + '.'),
                          (f'And if I want to {other}?', f'Use {alt}.'),
                          variant=f'choice-{side}')
            yield session('tool', str(i), (
                f'I need to {use}. Would {alt} be the right thing?',
                f'No, try {thing} instead.'), variant=f'repair-{side}')


THINGS = ('pencils', 'postcards', 'shells', 'buttons', 'socks', 'beads', 'bottles', 'candles',
          'chairs', 'balls', 'paper clips', 'notebooks', 'coins', 'tickets', 'baskets', 'oranges')


def counts():
    # Group related sums and differences by the entire fact, including
    # operand reversals. The small range keeps the speech and labels simple.
    for a in range(21, 38):
        for b in range(2, 11):
            origin = f'{a}-{b}'
            obj = pick(THINGS, origin)
            total, more, fewer = map(number, (a+b, a, b))
            yield session('count', origin,
                          (f'I have {more} {obj}. You give me {fewer} more. How many do I have now?',
                           f'You have {total} {obj}.'),
                          (f'What if I give those {fewer} back?', f'You have {more} left.'),
                          variant='give')
            yield session('count', origin,
                          (f'There are {total} {obj} on a shelf. If I take {more} away, how many remain?',
                           f'{fewer.capitalize()} {obj} remain.'),
                          variant='take')
            yield session('count', origin,
                          (f'Could you add {fewer} and {more} for me?', total.capitalize() + '.'),
                          variant='sum')


def ordering():
    for i, a in enumerate(THINGS):
        for b in THINGS[i+1:]:
            origin = a + '-' + b
            # Reverse both position and direction independently of the answer.
            left, right = pick(((a, b), (b, a)), 'position/' + origin)
            ask_left = pick((True, False), 'direction/' + origin)
            target, anchor, direction = (left, right, 'left') if ask_left else (right, left, 'right')
            yield session('placement', origin.replace(' ', '-'),
                          (f'The {left} are to the left of the {right}. What is on the {direction} of the {anchor}?',
                           f'The {target}.'),
                          (f'I swap the {a} and the {b}. What is on the left now?', f'The {right}.'))


NAMES = ('Tara', 'June', 'Oscar', 'Bea', 'Miles', 'Lena', 'Seth', 'Vera', 'Felix', 'Zoe', 'Leo', 'Rose')
COLORS = ('silver', 'red', 'green', 'navy', 'orange', 'purple', 'pink', 'white', 'yellow', 'black')
ITEMS = ('bag', 'hat', 'book', 'mug', 'jacket', 'scarf', 'bowl', 'chair', 'basket', 'box')


def corrections():
    for name in NAMES:
        for item in ITEMS:
            origin = name.lower() + '-' + item
            first = pick(COLORS, origin)
            rest = [c for c in COLORS if c != first]
            second = pick(rest, 'second/' + origin)
            third = pick([c for c in rest if c != second], 'third/' + origin)
            yield session('revision', origin,
                          (f"{name}'s {item} is {first}. Sorry, I meant {second}. What color is it?",
                           f"It's {second}."),
                          (f"One more change. Now {name}'s {item} is {third}. What color did I say last?",
                           third.capitalize() + '.'))
            yield session('revision', origin,
                          (f"I first thought the {item} was {first}. Then {name} said it was {second}. What did I think at first?",
                           f'You thought it was {first}.'),
                          variant='prior')


def recall():
    for first in NAMES:
        for last in NAMES:
            if first == last:
                continue
            middle = pick([x for x in NAMES if x not in (first, last)], first + last)
            line = (first, middle, last)
            origin = '-'.join(sorted(line)).lower()
            order = '-'.join(line).lower()
            pos = pick((0, 1, 2), order)
            which = ('first', 'second', 'third')[pos]
            yield session('queue', origin,
                          (f'{first}, {middle} and {last} are in a line, in that order. Who is {which}?',
                           line[pos] + '.'),
                          (f'{first} moves behind {last}. Who is at the front now?', f'{middle} is at the front.'),
                          variant=order)


def schedule():
    # All answers use the same hour unless crossing a clock boundary is explicit.
    for hour in range(1, 13):
        for minute in (5, 10, 15, 20, 25, 30, 35, 40):
            delta = pick((5, 10, 15), f'{hour}-{minute}')
            def clock(m):
                return number(hour) + (' oh ' if m < 10 else ' ') + number(m)
            origin = f'{hour}-{minute}'
            yield session('clock', origin,
                          (f'The train was due at {clock(minute)}. It is {number(delta)} minutes late. When will it arrive?',
                           f'At {clock(minute+delta)}.'),
                          (f'What was the original arrival time?', clock(minute).capitalize() + '.'))


# These calls test the choice to answer, pause or continue. The floor cues
# are annotations for a renderer. Never voice the annotations themselves.
CUES = (
    ("That's all I needed.", 'That checks out.'),
    ('Let me cut in here.', 'I hear you.'),
    ('Sorry, skip the second one.', 'All right.'),
    ('You can finish there.', 'Understood.'),
    ('Actually, leave it there.', 'I follow.'),
    ('We can end there.', 'Oh, right.'),
    ('That will do, thanks.', 'Good so far.'),
    ("Don't go any further.", "I'm with you."),
    ('Please stop at that one.', 'And the next one?'),
    ('Let me say something.', 'Makes sense so far.'),
    ('I only needed the first one.', 'Oh, I see.'),
    ("That's enough, thank you.", 'Sure, keep talking.'),
    ('Leave out the rest.', 'Sounds good.'),
    ('Hold that thought for me.', 'Yep, I get it.'),
    ('We can skip the rest.', 'Carry on.'),
    ('Let me take it from here.', "I'm following."),
    ('Actually, pause there.', 'Yes, and then?'),
    ('No need for the other one.', 'I see what you mean.'),
    ("I'll stop you there.", 'Right, thanks.'),
    ('Hang on a minute.', 'Okay, and?'),
)


def floor_events():
    for i, ((a, use, b, other), (stop, keep)) in enumerate(zip(TOOLS, CUES, strict=True)):
        first = f'Could you tell me what I can do with {a} and {b}?'
        part = f'You can use {a} to {use}.'
        rest = f'You can use {b} to {other}.'
        yield session('explain', str(i), (first, part + ' ' + rest))
        for action, caller in (('interrupt', stop), ('acknowledge', keep)):
            row = session('explain', str(i), (first, part),
                          (caller, '' if action == 'interrupt' else rest), variant=action)
            row['turns'][1]['cue'] = action
            yield row


def interactions():
    # Keep paraphrases of each reason for silence in a single split.
    groups = {
        'silence': ('',),
        'filler': ('Um...', 'Uh...', 'Hmm...'),
        'thinking': ('Let me think for a moment.', 'Give me a moment to think.',
                     "I'm still thinking.", "I'm trying to remember."),
        'wait': ('I need a moment.', 'Give me a few seconds.', 'Let me finish this thought.',
                 "I haven't finished yet."),
        'notes': ("I'm reading this to myself.", "I'm going to check my notes.",
                  'One moment while I check.'),
        'no-reply': ("There's no need to answer.", 'No reply needed.', "Don't say anything yet."),
        'return': ("I'll be back in a moment.", "I'll let you know when I'm ready."),
    }
    for reason, lines in groups.items():
        for text in lines:
            yield session('quiet', reason, (text, ''), variant=key(text)[:12])


def conversations():
    for generate in (tools, counts, ordering, corrections, recall, schedule, floor_events, interactions):
        yield from generate()


def split(rows, fold):
    for row in rows:
        # Fold by origin, before any rendering, cropping or segmentation.
        bucket = int(key(row['origin']), 16) % 5
        yield {**row, 'split': 'val' if bucket == fold else 'train'}


def text_sessions(rows):
    # The packer fills timing after rendering. Keep empty targets explicit
    # so a negative never becomes a fabricated utterance.
    for row in rows:
        turns = []
        kind = 'quiet' if row['skill'] == 'quiet' else 'qa'
        for pair in row['turns']:
            user = dict(role='user', text=pair['caller'])
            if 'cue' in pair:
                kind = 'interrupt' if pair['cue'] == 'interrupt' else 'backchannel'
                user['overlap_prev_tail_sec'] = 0.6
                user['stop_after_interrupt'] = kind == 'interrupt'
            turns.extend([user, dict(role='assistant', text=pair['reply'])])
        yield dict(session_id=row['id'], origin=row['origin'], skill=row['skill'],
                   kind=kind, split=row['split'], turns=turns)


def first_answers(rows):
    # An ordinary QA trainer has no way to express the timing of a cue.
    # A follow-up can also be ambiguous without the preceding exchange.
    for row in rows:
        first = row['turns'][0]
        if first['reply'] and not any('cue' in t for t in row['turns']):
            yield {
                'session_id': row['id'], 'origin': row['origin'], 'split': row['split'],
                'question': first['caller'], 'answer': first['reply'],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='New JSONL file')
    parser.add_argument('--qa', action='store_true',
                        help='Only standalone first questions and answers, retaining split and IDs')
    parser.add_argument('--validation-fold', type=int, choices=range(5), default=0)
    args = parser.parse_args()
    sessions = split(conversations(), args.validation_fold)
    rows = list(first_answers(sessions) if args.qa else text_sessions(sessions))
    digest = hashlib.sha256()
    with args.out.open('xb') as out:
        for row in rows:
            data = (json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n').encode()
            digest.update(data)
            out.write(data)
    if args.qa:
        print(len(rows), 'standalone pairs')
    else:
        print(len(rows), 'dialogues,', sum(len(row['turns']) for row in rows), 'speaker entries')
    print('SHA-256', digest.hexdigest())


if __name__ == '__main__':
    main()
