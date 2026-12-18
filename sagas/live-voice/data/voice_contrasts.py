# SPDX-License-Identifier: MIT
"""Original one-turn English training examples. No recordings or model outputs."""
import argparse
import hashlib
import json
from pathlib import Path

from voice_pairs import first_answers, number, split, text_sessions


def example(skill, source, variant, question, answer):
    origin = f'contrast/{skill}/{source}'
    return dict(id=f'voice-contrast-v1_{skill}_{source}_{variant}', origin=origin, skill=skill,
                turns=[dict(caller=question, reply=answer[0].upper() + answer[1:] + '.')])


def contrast(skill, source, order, sentence, cues, replies):
    """Only the marked word may change. Keep both sides in the same fold."""
    for side, (cue, answer) in enumerate(zip(cues, replies, strict=True)):
        yield example(skill, source, f'{order}-{side}', sentence.format(cue), answer)


# The two cues select the lower and higher measurement, respectively.
MEASURES = (
    ('years old', 'is', 'younger', 'older', 5),
    ('points', 'scored', 'fewer', 'more', 0),
    ('pages', 'wrote', 'fewer', 'more', 10),
    ('miles', 'walked', 'less', 'farther', 0),
    ('inches tall', 'is', 'shorter', 'taller', 40),
    ('minutes', 'waited', 'less', 'longer', 0),
    ('dollars', 'spent', 'less', 'more', 5),
    ('kilograms', 'weighs', 'lighter', 'heavier', 40),
)
PEOPLE = (
    ('Rosa', 'Dean'), ('Hugo', 'May'), ('Felix', 'Anna'), ('Seth', 'Chloe'),
    ('Curtis', 'Faye'), ('Wendy', 'Drew'), ('Ruth', 'Max'), ('Victor', 'Grace'),
    ('Louis', 'Eve'), ('Naomi', 'Carl'), ('Rose', 'Oscar'), ('Betty', 'Jude'),
)


def comparisons():
    for d, (unit, verb, low, high, base) in enumerate(MEASURES):
        for i, (a, b) in enumerate(PEOPLE):
            left = base + 2 + (3*i + d) % 9
            right = left + 1 + (i + 2*d) % 7
            question = 'is' if verb == 'weighs' else verb
            for order, (x, y) in enumerate(((left, right), (right, left))):
                text = (f'{a} {verb} {number(x)} {unit}. {b} {verb} {number(y)} {unit}. '
                        f'Who {question} {{}}?')
                names = (a, b) if x < y else (b, a)
                yield from contrast('measure', f'{d}-{i}', order, text, (low, high), names)


# The first option satisfies the first cue. Reverse the order of the options
# as well as the requested property, keeping all four questions together.
CHOICES = (
    ('faster', 'slower', 'a jet', 'a bicycle'),
    ('faster', 'slower', 'a cheetah', 'a tortoise'),
    ('faster', 'slower', 'light', 'sound'),
    ('faster', 'slower', 'a race car', 'a person walking'),
    ('heavier', 'lighter', 'a truck', 'a skateboard'),
    ('heavier', 'lighter', 'an anvil', 'a feather'),
    ('heavier', 'lighter', 'a cow', 'a kitten'),
    ('heavier', 'lighter', 'a refrigerator', 'a paper cup'),
    ('larger', 'smaller', 'the sun', 'the moon'),
    ('larger', 'smaller', 'a stadium', 'a closet'),
    ('larger', 'smaller', 'a blue whale', 'a trout'),
    ('larger', 'smaller', 'a grapefruit', 'a grape'),
    ('longer', 'shorter', 'a decade', 'a year'),
    ('longer', 'shorter', 'a week', 'an hour'),
    ('longer', 'shorter', 'a kilometer', 'a meter'),
    ('longer', 'shorter', 'a yard', 'an inch'),
    ('warmer', 'cooler', 'a lit oven', 'a running freezer'),
    ('warmer', 'cooler', 'boiling soup', 'a chilled salad'),
    ('warmer', 'cooler', 'a campfire', 'a snowball'),
    ('warmer', 'cooler', 'fresh lava', 'a glacier'),
    ('harder', 'softer', 'a brick', 'a pillow'),
    ('harder', 'softer', 'a marble tile', 'a sponge'),
    ('harder', 'softer', 'a steel nail', 'a cotton ball'),
    ('harder', 'softer', 'a diamond', 'soft clay'),
    ('higher', 'lower', 'a rooftop', 'a basement'),
    ('higher', 'lower', 'the top of a tree', 'the roots of the tree'),
    ('higher', 'lower', 'the top of a mountain', 'the base of the mountain'),
    ('higher', 'lower', 'the deck of a ship', 'the keel of the ship'),
    ('older', 'newer', 'the printing press', 'the smartphone'),
    ('older', 'newer', 'the wheel', 'the steam engine'),
    ('older', 'newer', 'the typewriter', 'the laptop'),
    ('older', 'newer', 'the candle', 'the light bulb'),
)


def choices():
    for i, (p, q, a, b) in enumerate(CHOICES):
        for order, (x, y) in enumerate(((a, b), (b, a))):
            ask = (f'Which is usually {{}}, {x} or {y}?' if i % 2 == 0 else
                   f'Between {x} and {y}, which is normally {{}}?')
            yield from contrast('choice', i, order, ask, (p, q), (a, b))


LISTS = (
    ('jacket', 'sock', 'scarf'), ('dolphin', 'crab', 'seal'), ('moss', 'sand', 'clay'),
    ('pen', 'paper', 'stamp'), ('violet', 'gold', 'silver'), ('plum', 'lime', 'melon'),
    ('truck', 'train', 'taxi'), ('north', 'east', 'south'), ('stove', 'sink', 'fridge'),
    ('map', 'tent', 'rope'), ('lake', 'brook', 'pond'), ('flute', 'drum', 'harp'),
    ('pepper', 'bean', 'corn'), ('cotton', 'wool', 'silk'), ('wheat', 'rice', 'oats'),
    ('pan', 'bowl', 'cup'), ('soap', 'brush', 'comb'), ('box', 'bag', 'jar'),
    ('grass', 'bark', 'stone'), ('brick', 'tile', 'wood'), ('lion', 'bear', 'wolf'),
    ('baker', 'nurse', 'pilot'), ('chair', 'desk', 'shelf'), ('hill', 'path', 'bridge'),
)


def positions():
    for i, (a, b, c) in enumerate(LISTS):
        for order, (x, y) in enumerate(((a, c), (c, a))):
            words = f'{x}, {b}, {y}'
            yield from contrast('position', i, order,
                                f'Listen to these words. {words.capitalize()}. Say the {{}} one.',
                                ('first', 'last'), (x, y))
            yield from contrast('position', i, order+2,
                                f'The order is {words}. What comes {{}} {b}?',
                                ('before', 'after'), (x, y))


STATES = (
    ('lamp', 'on', 'off'), ('door', 'open', 'closed'), ('gate', 'locked', 'unlocked'),
    ('seat', 'taken', 'free'), ('cup', 'full', 'empty'), ('floor', 'wet', 'dry'),
    ('traffic light', 'red', 'green'), ('bus', 'early', 'late'), ('key', 'inside', 'outside'),
    ('meal', 'hot', 'cold'), ('milk', 'fresh', 'spoiled'), ('ticket', 'valid', 'expired'),
    ('shirt', 'clean', 'dirty'), ('box', 'sealed', 'unsealed'), ('parcel', 'upstairs', 'downstairs'),
    ('balloon', 'round', 'square'), ('screen', 'bright', 'dark'), ('dog', 'awake', 'asleep'),
    ('bottle', 'upright', 'inverted'), ('window', 'broken', 'intact'), ('suitcase', 'light', 'heavy'),
    ('rope', 'long', 'short'), ('team', 'winning', 'losing'), ('tire', 'flat', 'inflated'),
)


def polarity():
    for i, (subject, left, right) in enumerate(STATES):
        for order, state in enumerate((left, right)):
            text = f'The {subject} is {state}. Is it {{}}? Answer yes or no.'
            answers = ('yes', 'no') if order == 0 else ('no', 'yes')
            yield from contrast('state', i, order, text, (left, right), answers)


def arithmetic():
    # For fixed b, a+b and (a+b)-b belong to the same residue class.
    # Grouping these also keeps chains of inverse facts inside one fold.
    for a in (*range(11, 19), *range(46, 54)):
        for b in range(2, 10):
            # Keep the smaller addend second so a-b and a-(a-b) cannot
            # reveal one fact across different groups.
            if 2*b > a or (a < 20 and a+b > 20):
                continue
            x, y = number(a), number(b)
            ask = (f'Calculate {x} {{}} {y}.' if (a+b) % 2 else
                   f'How much is {x} {{}} {y}?')
            yield from contrast('operation', f'{b}-{a%b}', a, ask, ('plus', 'minus'),
                                (number(a+b), number(a-b)))


# The facts in each card support two independent one-word edits. First
# change which person is asked about, then reverse who owns each item.
ITEMS = (
    ('keys', 'gloves'), ('violin', 'guitar'), ('apron', 'cap'), ('apple', 'banana'),
    ('sketchbook', 'camera'), ('salad', 'sandwich'), ('tulips', 'roses'), ('coin', 'ring'),
    ('lamp', 'radio'), ('umbrella', 'backpack'), ('broom', 'bucket'), ('whistle', 'bell'),
)


def assignments():
    for i, (a, b) in enumerate(PEOPLE):
        for shift in range(3):
            left, right = ITEMS[(i+shift) % len(ITEMS)]
            for order, (x, y) in enumerate(((left, right), (right, left))):
                story = f'{a} has the {x}. {b} has the {y}. '
                yield from contrast('owner', f'{i}-{shift}', order, story + 'What does {} have?',
                                    (a, b), (x, y))
                yield from contrast('owner', f'{i}-{shift}', order+2, story + 'Who has the {}?',
                                    (x, y), (a, b))


# Two natural ways to ask about each fact. Keep both in one source group.
FACTS = (
    ('a clock', 'What do you look at on the wall to tell the time?', 'What has hands that mark the hours and minutes?'),
    ('a calendar', 'What lists the dates in each month?', 'What can I hang up to see the dates for the whole year?'),
    ('a thermometer', 'What instrument measures temperature?', 'What tool tells us how warm the air is?'),
    ('a compass', 'What instrument has a needle that points north?', 'What can hikers use to find north without a phone?'),
    ('a ruler', 'What straight classroom tool has marks for centimeters?', 'What can I use to measure a line on paper?'),
    ('a scale', 'What do I step on to check my weight?', 'What kitchen tool weighs flour?'),
    ('a map', 'What drawing shows roads and towns?', 'What do you unfold to follow a route across the country?'),
    ('a dictionary', 'Where can I look up the meaning of a word?', 'What book lists words and their definitions?'),
    ('a library', 'Where can you borrow books for free?', 'Where do librarians usually work?'),
    ('a bakery', 'What shop specializes in bread?', 'Where do bakers make and sell fresh loaves?'),
    ('a post office', 'Where can I buy stamps and mail a parcel?', 'Where can I take a letter to send by post?'),
    ('a museum', 'Where can you see exhibits of ancient objects?', 'What kind of place displays dinosaur fossils for visitors?'),
    ('a telescope', 'What do astronomers use to see distant stars?', 'What optical instrument helps you look at distant planets?'),
    ('a microscope', 'What instrument lets you see individual cells?', 'What do scientists use to look at very tiny objects on slides?'),
    ('a camera', 'What device takes photographs?', 'What does a photographer use to take pictures?'),
    ('a microphone', 'What picks up your voice at a concert?', 'What do singers hold to send their voice to the speakers?'),
    ('a mirror', 'What do you look into to see your reflection?', 'What reflective object is often hung above a sink?'),
    ('a lock', 'What do you turn a key in?', 'What part of a door keeps it secured with a key?'),
    ('a zipper', 'What fastener has teeth and a sliding tab?', 'What fastener can you pull up to close a jacket?'),
    ('scissors', 'What tool cuts paper with two blades?', 'What has two finger holes and cuts fabric?'),
    ('a hammer', 'What tool drives a nail into wood?', 'What hand tool has a claw for pulling nails?'),
    ('a screwdriver', 'What tool turns a screw by hand?', 'What can I use to tighten a screw on a cabinet?'),
    ('a broom', 'What do you sweep the floor with?', 'What has a long handle and bristles for sweeping?'),
    ('a sponge', 'What soft porous item soaks up spills?', 'What squishy cleaning tool can I squeeze water out of?'),
    ('a kettle', 'What kitchen vessel boils water for tea?', 'What can whistle when the water inside it boils?'),
    ('a toaster', 'What appliance browns slices of bread?', 'What pops up slices of toast?'),
    ('a freezer', 'Where should I put water to make ice cubes?', 'Which part of the kitchen keeps frozen food frozen?'),
    ('a refrigerator', 'What kitchen appliance keeps milk cool without freezing it?', 'What large appliance keeps food chilled?'),
    ('an oven', 'Where do you bake a cake?', 'What do you preheat to bake bread?'),
    ('a whisk', 'What kitchen tool has wire loops for beating eggs?', 'What wire tool can whip cream by hand?'),
    ('a colander', 'What bowl with holes lets me drain pasta?', 'What kitchen strainer can hold a whole pot of noodles?'),
    ('an umbrella', 'What can I open over my head when it rains?', 'What folds up and keeps rain off your head?'),
    ('a pillow', 'What do you rest your head on in bed?', 'What soft cushion usually sits at the head of a bed?'),
    ('a tent', 'What fabric shelter do campers sleep in?', 'What might you pitch at a campsite?'),
    ('a ladder', 'What has rungs that you climb?', 'What portable tool has steps for reaching high places?'),
    ('a helmet', 'What protective item do cyclists wear on their heads?', 'What hard head covering does a hockey player wear?'),
    ('a suitcase', 'What luggage do you pack clothes in for a trip?', 'What case do travelers put their clothes in?'),
    ('a paddle', 'What do you use to move a canoe by hand?', 'What does a canoeist hold to push against the water?'),
    ('a needle', 'What has an eye that holds thread?', 'What pointed tool carries thread through cloth?'),
    ('the sun', 'Which star is closest to Earth?', 'What star gives our planet daylight?'),
    ('the moon', 'What is the natural satellite of Earth?', 'Where did the Apollo astronauts leave footprints?'),
    ('Earth', 'What planet do we live on?', 'Which planet is third from the sun?'),
    ('Mars', 'Which planet is known as the red planet?', 'Which planet comes right after Earth going away from the sun?'),
    ('Jupiter', 'Which planet is the largest in our solar system?', 'Which planet has the Great Red Spot?'),
    ('Saturn', 'Which planet is most famous for its rings?', 'What ringed planet is sixth from the sun?'),
    ('Mercury', 'Which planet orbits closest to the sun?', 'What is the smallest of the eight planets?'),
    ('gravity', 'What force pulls things toward Earth?', 'What keeps the moon in orbit around Earth?'),
    ('a rainbow', 'What colorful arc sometimes appears after rain?', 'What do we call the bands of color made by sunlight in raindrops?'),
    ('thunder', 'What loud sound follows a flash of lightning?', 'What is the rumbling noise during a lightning storm?'),
    ('snow', 'What falls from clouds in white flakes?', 'What do people pack into a snowman?'),
    ('steam', 'What do people call the vapor from boiling water?', 'What does a kettle give off when water boils?'),
    ('oxygen', 'What gas do people need to breathe?', 'What gas do our lungs take in from the air to keep us alive?'),
    ('carbon dioxide', 'What gas do plants absorb for photosynthesis?', 'What gas do people breathe out more of than they breathe in?'),
    ('the heart', 'What organ pumps blood around the body?', 'Which organ beats in your chest?'),
    ('the lungs', 'What pair of organs do we fill with air?', 'Which organs expand when you breathe in?'),
    ('the brain', 'What organ is protected by the skull?', 'Which organ in your head lets you think?'),
    ('the ears', 'Which body parts help you hear?', 'Which parts of your head pick up sound?'),
    ('a tadpole', 'What is a young frog called before it has legs?', 'What swimming baby animal grows into a frog?'),
    ('a puppy', 'What do we call a baby dog?', 'What is a young dog called?'),
    ('a kitten', 'What is a baby cat called?', 'What word means a very young cat?'),
    ('a calf', 'What do we call a baby cow?', 'What is a young elephant called?'),
    ('a foal', 'What is a baby horse called?', 'What is a horse called when it is born?'),
    ('a joey', 'What is a baby kangaroo called?', 'What do we call the young animal in a kangaroo pouch?'),
    ('a nest', 'What does a bird build for its eggs?', 'What do birds weave from twigs to raise their young?'),
    ('a web', 'What does a spider spin from silk?', 'What sticky trap can a spider spin to catch flies?'),
    ('a shell', 'What hard covering protects a turtle?', 'What do we call the hard outer part of an egg?'),
    ('gills', 'What organs do most fish use to breathe?', 'What do fish use to take oxygen from water?'),
    ('a giraffe', 'What is the tallest living land animal?', 'Which spotted African animal has a very long neck?'),
    ('a zebra', 'Which African animal looks like a striped horse?', 'What horse relative has black and white stripes?'),
    ('a bat', 'What mammal can fly by flapping its wings?', 'What flying mammal often sleeps upside down?'),
    ('a camel', 'What desert animal carries fat in its humps?', 'Which animal can have either one or two humps?'),
    ('a kangaroo', 'Which large Australian animal hops and has a pouch?', 'Which big hopping animal carries a joey?'),
    ('a peacock', 'What bird is known for fanning out a colorful tail?', 'What is a male peafowl called?'),
    ('a butterfly', 'What does a monarch caterpillar become?', 'Which insect emerges from a chrysalis with colorful wings?'),
    ('an octopus', 'What sea creature is known for its eight arms?', 'What animal has eight arms covered with suckers?'),
    ('a hive', 'Where does a colony of honeybees live?', 'What does a beekeeper call the home of a bee colony?'),
    ('a square', 'What flat shape has four equal sides and four right angles?', 'What shape is each face of a cube?'),
    ('a circle', 'What shape has a radius but no corners?', 'What flat shape is a coin seen from above?'),
    ('a hexagon', 'What is a six sided polygon called?', 'What shape has six straight sides?'),
    ('an octagon', 'What flat shape has eight straight sides?', 'What shape is a standard American stop sign?'),
    ('a cube', 'What solid has six equal square faces?', 'What shape is an ordinary six sided die?'),
    ('a sphere', 'What is the geometric name for the shape of a ball?', 'What round solid has no edges or corners and looks like a globe?'),
    ('a dozen', 'What word means a group of twelve?', 'What do you call a set of twelve eggs?'),
    ('a pair', 'What word means two matching things?', 'What do you call two shoes that go together?'),
    ('a century', 'What do we call a period of one hundred years?', 'How do you say a hundred years in one word?'),
    ('a decade', 'What word means a period of ten years?', 'What do we call ten years together?'),
    ('a leap year', 'What do we call a year with an extra day in February?', 'What is a year of three hundred and sixty six days called?'),
    ('sixty', 'How many seconds make a minute?', 'How many minutes are in one hour?'),
    ('seven', 'How many days make a week?', 'How many days are in two days plus five more?'),
    ('four', 'How many sides has a rectangle?', 'How many quarters make a whole?'),
    ('eight', 'How many bits make a standard byte?', 'How many corners does a cube have?'),
    ('ten', 'How many fingers are on two hands including thumbs?', 'How many cents are in a US dime?'),
    ('a hundred', 'How many centimeters are in a meter?', 'How many cents are in an American dollar?'),
    ('a thousand', 'How many meters are in a kilometer?', 'How many grams make a kilogram?'),
    ('north', 'What direction is opposite south?', 'If I face east and turn left a quarter turn, which way do I face?'),
    ('west', 'Which direction is opposite east?', 'Which way does the sun set?'),
    ('the equator', 'What line divides Earth into northern and southern halves?', 'What is the name of the line at zero degrees latitude?'),
    ('Asia', 'What is the largest continent by area?', 'Which continent includes India and China?'),
    ('Africa', 'Which continent contains the Sahara?', 'Which continent includes Ghana and Kenya?'),
    ('Australia', 'Which country is home to Sydney?', 'What country has Canberra as its capital?'),
    ('Canada', 'Which country has Ottawa as its capital?', 'In which country is Toronto?'),
    ('Egypt', 'Which country has Cairo as its capital?', 'In which country are the pyramids at Giza?'),
    ('Italy', 'What country contains Florence and Milan?', 'Which country is shaped like a boot on a map of Europe?'),
    ('Vienna', 'What is the capital of Austria?', 'Which Austrian city is the national capital?'),
    ('Lisbon', 'Name the capital of Portugal.', 'Which city is the Portuguese capital?'),
    ('Dublin', 'What is the capital of Ireland?', 'Name the Irish capital city.'),
    ('Athens', 'Which city is the capital of Greece?', 'Name the Greek capital.'),
    ('Oslo', 'What is the capital city of Norway?', 'Name the Norwegian capital.'),
    ('Seoul', 'Name the capital of South Korea.', 'Which city is the South Korean capital?'),
    ('Swedish', 'What language is most widely spoken in Sweden?', 'What is the main language of Stockholm?'),
    ('Greek', 'What is the main language people speak in Greece?', 'What language do most people speak in Athens?'),
    ('Dutch', 'What main language is spoken in the Netherlands?', 'What language do most local people speak in Amsterdam?'),
)


def facts():
    for i, (answer, *questions) in enumerate(FACTS):
        for side, question in enumerate(questions):
            yield example('knowledge', i, side, question, answer)


def conversations():
    for build in (comparisons, choices, positions, polarity, arithmetic, assignments, facts):
        yield from build()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--qa', action='store_true', help='Write standalone question and answer fields')
    parser.add_argument('--validation-fold', type=int, choices=range(5), default=0)
    args = parser.parse_args()
    samples = split(conversations(), args.validation_fold)
    export = first_answers if args.qa else text_sessions
    digest = hashlib.sha256()
    with args.out.open('xb') as f:
        for count, row in enumerate(export(samples), 1):
            data = (json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode()
            digest.update(data)
            f.write(data)
    print(count, 'short questions')
    print('SHA-256', digest.hexdigest())


if __name__ == '__main__':
    main()
