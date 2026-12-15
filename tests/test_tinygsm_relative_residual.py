import unittest
from fractions import Fraction

from scripts.data_audit.tinygsm_relative_residual import relative_residual_claim

_CLOSED = [
    (('Ada has twice as many marbles as Bea does. Bea has 3 times as many marbles as Cara does. '
     'If Cara has 7 marbles, how many marbles does Ada have?'), 'residual_named_holdings', 'marble', 42),
    (('Ada had half the number of books that Bea had. Bea had twice as many books as Cara. '
     'How many books did Cara have if Ada had 15 books?'), 'residual_named_holdings', 'book', 15),
    (('Ada has three times as many marbles as does Bea, who has twice as many as Cara, who has 4. '
     'How many marbles does Ada have?'), 'residual_named_holdings', 'marble', 24),
    (('Ada and Bea have a total of 24 marbles. If Ada has twice as many marbles as Bea, '
     'how many marbles does Bea have?'), 'residual_named_holdings', 'marble', 8),
    (('Ada has three times as many chairs as Bea, while Bea has one-third the chairs Cara has. '
     'How many chairs do Ada and Cara have together if Bea has 4 chairs?'), 'residual_named_holdings', 'chair', 24),
    (('Ada has 4 fewer marbles than twice as many marbles as Bea. Bea has 7 marbles. '
     'How many more marbles does Ada have than Bea does?'), 'residual_named_holdings', 'marble', 3),
    (('At a library, there were 7 times as many adults as there were children. If there were 21 adults, '
     'how many children were in the library?'), 'residual_cohort_counts', 'child', 3),
    (('A class has 30 boys and girls. There are twice as many girls as boys. '
     'How many girls are in the class?'), 'residual_cohort_counts', 'girl', 20),
    (('There are 4 pears in a basket. The basket has twice as many apples as pears. '
     'How many apples are in the basket?'), 'residual_cohort_counts', 'apple', 8),
    (('A basket contains a total of 40 fruit - apples and pears. If there are three times as many apples as pears, '
     'how many apples are in the basket?'), 'residual_cohort_counts', 'apple', 30),
    (('A bag has 18 marbles, all either blue marbles or red marbles, but not both. '
     'There are twice as many red marbles as blue marbles. How many red marbles are there?'),
     'residual_cohort_counts', 'red marble', 12),
    (('A basket has 48 fruit. There are 8 apples, 4 more pears than apples, '
     '2 times as many oranges as pears, and the rest bananas. How many bananas are there?'),
     'residual_cohort_counts', 'banana', 4),
    (('There are 12 fruit, consisting of apples and pears. There are twice as many apples as pears. '
     'There are three times as many fruit as pears. How many fruit are there?'),
     'residual_cohort_counts', 'fruit', 12),
    (('There are 12 slices, divided into cheese slices and pepperoni slices. '
     'There are twice as many cheese slices as pepperoni slices. How many cheese slices are there?'),
     'residual_cohort_counts', 'cheese slice', 8),
    (('There are 12 slices, divided into cheese slices and pepperoni slices. '
     'There are twice as many cheese slices as pepperoni slices. How many cheese slices and pepperoni slices are there?'),
     'residual_cohort_counts', 'slice', 12),
    ('There are twice as many blue tiles as grey tiles. There are 6 gray tiles. How many blue tiles are there?',
     'residual_cohort_counts', 'blue tile', 12),
    ('A box has one grey tile. There are twice as many blue tiles as gray tiles. How many blue tiles are there?',
     'residual_cohort_counts', 'blue tile', 2),
    (('In a zoo, there are 3 times as many monkeys as giraffes. There are 4 giraffes in the zoo. '
     'How many monkeys and giraffes are in the zoo?'), 'residual_cohort_counts', 'animal', 16),
    (('Aidan wrote 8 more paragraphs than Zoe did. Isla wrote twice as many paragraphs as Aidan did. '
     'If Zoe wrote 5 paragraphs, how many paragraphs did Isla write?'), 'residual_named_actions', 'paragraph', 26),
    (('Bea bought 3 times as many pencils as Ada did. If the two of them bought 24 pencils, '
     'how many pencils did Ada buy?'), 'residual_named_actions', 'pencil', 6),
    (('A bakery sold three times as many cupcakes as it did cakes. If the bakery sold 5 cakes, '
     'how many cupcakes did it sell?'), 'residual_action_cohorts', 'cupcake', 15),
    (('A bookstore sold 9 more than twice as many mystery books as poetry books. If the bookstore sold 18 poetry books, '
     'how many mystery books did it sell?'), 'residual_action_cohorts', 'mystery book', 45),
    (('A bakery sold 6 muffins on Monday. On Tuesday it sold twice as many muffins as it did on Monday. '
     'On Wednesday it sold 3 more muffins than it did on Tuesday. How many muffins did the bakery sell over the three days?'),
     'residual_action_periods', 'muffin', 33),
    (('A company produced twice as many cars in December as it did in November. If it produced 5 cars in November, '
     'how many cars did the company produce in both months?'), 'residual_action_periods', 'car', 15),
]


_UNSCOPED = [
    'Ada has 3 times more marbles than Bea. Bea has 7 marbles. How many marbles does Ada have?',
    'Ada has one marble. Bea has half as many marbles as Ada does. How many marbles does Bea have?',
    'Ada has twice as many marbles as Bea does. Bea has 5 balls. How many marbles does Ada have?',
    'Ada has twice as many marbles as Bea does. Bea has 5 marbles. How many balls does Ada have?',
    'Ada had twice as many marbles as Bea did. Bea has 5 marbles. How many marbles did Ada have?',
    'They have 24 marbles in total. Ada has twice as many marbles as Bea. How many marbles does Bea have?',
    'Ada has twice as many marbles as Bea did. Bea has 5 marbles. How many marbles does Ada have?',
    'Ada has twice as many marbles as Bea. Bea has 5 marbles. How many marbles does she have?',
    'Ada has twice as many marbles as Bea. Bea has 5 marbles. Cara has 4 marbles. How many marbles do they have together?',
    'Ada has twice as many marbles as Bea, who has 6 marbles. Bea has 5 marbles. How many marbles does Ada have?',
    'Ada has twice as many marbles as Ada. Ada has 0 marbles. How many marbles does Ada have?',
    'Ada has twice as many marbles as Bea. Bea has 5 marbles. How many marbles does Ada have if she gives away 2?',
    'Ada has twice as many marbles as Bea. Bea has 5 marbles. How many marbles does Ada have? How many does Bea have?',
    'Ada has twice as many marbles as Bea. Bea has 5 marbles. How many marbles does Ada have if Bea loses one marble?',
    'A carpenter has twice as many boxes of nails as screws. If the carpenter has 20 screws, how many boxes does he have?',
    'A bag has 18 marbles. There are twice as many red marbles as blue marbles. How many red marbles are there?',
    'A class has 30 students. There are twice as many girls as boys. How many girls are in the class?',
    'A class has 30 boys and girls. There are twice as many girls as boys. How many students are in the class?',
    'A class has 30 students. There are 15 boys. There are twice as many girls as boys. How many girls are in the class?',
    ('A box has 18 cookies. There are 3 sugar cookies, twice as many peanut butter cookies, and some chocolate chip cookies. '
    'How many chocolate chip cookies are there?'),
    ('A box has 16 marbles, all either blue marbles or red marbles, but not both. There are 4 red marbles and 2 green marbles. '
    'There are 3 times as many blue marbles as red marbles. How many blue marbles are there?'),
    ('There are 12 marbles, consisting of red marbles and blue marbles. There are twice as many red marbles as blue marbles. '
    'There are twice as many marbles as red marbles. How many marbles are there?'),
    ('There are 12 marbles, divided into red marbles and blue marbles. There are twice as many red marbles as blue marbles. '
    'There are twice as many marbles as red marbles. How many marbles are there?'),
    ('There are 12 fruit, consisting of apples and pears. There are twice as many apples as pears. '
    'There are twice as many fruit as apples. How many fruit are there?'),
    ('There are 12 fruit, consisting of apples and pears. There are twice as many apples as pears. '
    'There are 15 fruit. How many apples are there?'),
    ('There are 12 tiles, consisting of grey tiles and gray tiles. There are twice as many grey tiles as gray tiles. '
    'How many grey tiles are there?'),
    ('There are 12 tiles, divided into grey tiles and gray tiles. There are twice as many grey tiles as gray tiles. '
    'How many grey tiles are there?'),
    'There are 4 gray tiles. There are twice as many grey tiles as gray tiles. How many gray tiles are there?',
    ('There are 12 slices, consisting of cheese slices and pepperoni slices. '
    'There are twice as many cheese slices as pepperoni slices. How many cheese slices are there?'),
    ('There are 12 cheese slices and pepperoni slices. There are twice as many cheese slices as pepperoni slices. '
    'How many cheese slices are there?'),
    ('There are 4 pepperoni slices. There are twice as many cheese slices as pepperoni slices. '
    'How many cheese slices and pepperoni slices are there?'),
    ('A box has 48 cookies. There are 8 chocolate chip cookies, 4 more oatmeal raisin cookies than chocolate chip cookies, '
    '2 times as many peanut butter cookies as oatmeal raisin cookies, and the rest sugar cookies. '
    'How many sugar cookies are there?'),
    'At a zoo, there are three times as many monkeys as giraffes. There are 4 giraffes. How many animals are there altogether?',
    'In a zoo, there are three times as many monkeys as giraffes. There are 4 giraffes in the park. How many monkeys are there?',
    'In a zoo, there are three times as many monkeys as giraffes. There are 4 giraffes in a zoo. How many monkeys are there?',
    'At a zoo, a box has 30 apples and pears. There are twice as many apples as pears. How many apples are there?',
    'There are 4 pears. A basket has twice as many apples as pears. How many apples are in the basket?',
    'There are 4 pears in a basket. A basket has twice as many apples as pears. How many apples are in the basket?',
    'Alex has twice as many apples as pears. She has 4 pears. How many apples does he have?',
    'A box of apples has 30 apples and pears. The box of pears has twice as many apples as pears. How many apples are there?',
    'A bakery sold twice as many marbles as cups of lemonade. The bakery sold 5 cups of lemonade. How many marbles did it sell?',
    'There are 12 people, all either children or women. There are twice as many women as children. How many women are there?',
    'A bakery sold three times as many cupcakes as it did cakes. The bakery baked 5 cakes. How many cupcakes did it sell?',
    'A bakery sold three times as many cupcakes as a cafe. The cafe sold 5 cakes. How many cupcakes did it sell?',
    'A bakery sold three times as many cupcakes as there did cakes. The bakery sold 5 cakes. How many cupcakes did it sell?',
    ('A bakery sold 6 muffins on Monday. On Tuesday it sold twice as many muffins as it did on Monday. '
    'On Wednesday it sold 3 more muffins than it did on Tuesday. How many muffins did the bakery sell by Wednesday?'),
    ('A bakery sold 6 muffins on Monday. On Wednesday it sold twice as many muffins as on Monday. '
    'How many muffins did the bakery sell over the three days?'),
    ('A bakery sold 6 muffins on Monday. On Tuesday it sold twice as many muffins as on Monday. '
    'How many muffins did the bakery sell in two days?'),
    ('A bakery sold 6 muffins on Monday. On Tuesday it sold twice as many cupcakes as on Monday. '
    'How many cupcakes did the bakery sell on Tuesday?'),
    ('A bakery sold 6 muffins on Monday. On Tuesday it sold twice as many muffins as the store did on Monday. '
    'How many muffins did the bakery sell on Tuesday?'),
]


class RelativeResidualTests(unittest.TestCase):
    def test_closed_relative_count(self):
        for prompt, family, unit, answer in _CLOSED:
            with self.subTest(prompt=prompt):
                self.assertEqual(relative_residual_claim(prompt), (family, unit, Fraction(answer), True))

    def test_ambiguous_infeasible_or_unscoped_counts_abstain(self):
        for prompt in _UNSCOPED:
            with self.subTest(prompt=prompt):
                self.assertIsNone(relative_residual_claim(prompt))

    def test_exhaustive_partition_matches_integer_enumeration(self):
        for total in range(3, 25):
            for factor in range(2, 6):
                possible = [girls for girls in range(total + 1) if girls == factor * (total - girls)]
                prompt = (f'A class has {total} boys and girls. There are {factor} times as many girls as boys. '
                          'How many girls are there?')
                result = relative_residual_claim(prompt)
                self.assertEqual(None if result is None else result.expected, possible[0] if possible else None, prompt)

    def test_forward_and_inverse_named_chains_match_integer_enumeration(self):
        for scale in (2, 3, 4):
            for biggest in range(4, 24):
                possible = [bea for bea in range(biggest + 1) if biggest == 2 * bea and bea % scale == 0]
                prompt = (f'Ada has twice as many coins as Bea does. Bea has {scale} times as many coins as Cara does. '
                          f'How many coins does Bea have if Ada has {biggest} coins?')
                result = relative_residual_claim(prompt)
                self.assertEqual(None if result is None else result.expected, possible[0] if possible else None, prompt)
