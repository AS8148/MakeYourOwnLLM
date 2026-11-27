import unittest

from scripts.data_audit.tinygsm_pitcher_proof import pitcher_evidence
from scripts.data_audit.tinygsm_source_proofs import REJECT, claim, evidence


def response(body):
    return '```python\ndef solution():\n' + '\n'.join('    ' + line for line in body.splitlines()) + '\n```'


SEATS = 'If a train has 7 cars and each car has 31 seats, how many seats are on the train?'
PITCHER = (
    'Ada filled a pitcher of tea that contained 12 cups. She drank two cups and gave three cups to her friend. '
    'The next day, she shared half of what was left with her little sister. '
    'She then poured herself a glass that was one cup and found that there were twice as many cups left over. '
    'How many cups were in the pitcher of tea to start with?'
)
LEMONADE = (
    'Ada is making lemonade by mixing 0.25 cups of lemon juice, 0.25 cups of sugar, and 0.5 cups of water. '
    'If Ada has 0.25 cups of lemon juice, 0.25 cups of sugar, and 0.5 cups of water, how many cups of lemonade can Ada make?'
)


class TestTinyGSMSourceProofs(unittest.TestCase):
    def status(self, q, code):
        return evidence(q, response(code))[1]

    def test_pitcher_quantity_timing_units_and_reserve(self):
        self.assertEqual(pitcher_evidence(PITCHER, response('return 12'))[1:], ('literal_agreement', '12'))
        old = 'v = 12\nv -= 2 + 3\nv -= v / 2 + 1\nreturn 2 * (v + 1)'
        self.assertEqual(pitcher_evidence(PITCHER, response(old))[1:], ('wrong', '7.0'))
        for x, y in [('drank two', 'added two'), ('left over', 'left over in reserve for guests'),
                     ('to start with', 'after sharing'), ('How many cups', 'How many quarts'),
                     ('pitcher of tea to start', 'pitcher of juice to start'),
                     ('contained 12 cups', 'contained 12 liters'), ('drank two', 'drank sİx')]:
            with self.subTest(variant=y):
                self.assertIsNone(pitcher_evidence(PITCHER.replace(x, y), response('return 12')))

    def test_unstated_volume_yield_and_nonfinite_ast(self):
        for code in ('return min(0.25//0.25, 0.25//0.25, 0.5//0.5)', 'return 1e309', 'return 1'):
            status = self.status(LEMONADE, code)
            self.assertEqual(status, 'unresolved_yield')
            self.assertNotIn(status, REJECT)
        q = ('Yesterday, Ada and Bob baked 100 cakes for a bake sale. Today, they aim to bake 40% of the remaining cakes. '
             'If they want to bake a total of 250 cakes for the sale, how many cakes do they need to bake today?')
        code = 'a=100\nb=1e309*a\nc=a+b\nwhile c<250:\n    a=c\n    b=1e309*a\n    c=a+b\nv=c-250\nreturn v'
        self.assertEqual(self.status(q, code), 'unresolved_reference')

    def test_recurrence_overshoot_and_threshold_tie(self):
        question = (
            'Yesterday, Ada and Bob baked 100 cakes for a bake sale. Today, they aim to bake 40% of the remaining cakes. '
            'If they want to bake a total of {goal} cakes for the sale, how many cakes do they need to bake today?'
        )
        program = (
            'a = 100\nb = 0.4 * a\nc = a + b\nwhile c < {goal}:\n'
            '    a = c\n    b = 0.4 * a\n    c = a + b\nv = c - {goal}\nreturn v'
        )
        for goal, expected in ((250, ('wrong', '122/5')), (196, ('unresolved_reference', None))):
            with self.subTest(goal=goal):
                self.assertEqual(
                    evidence(question.format(goal=goal), response(program.format(goal=goal)))[1:], expected,
                )

    def test_local_binding_and_live_arithmetic(self):
        self.assertEqual(self.status(SEATS,'x = min(217, 218)\nmin = 0\nreturn x'), 'unresolved_reference')
        self.assertEqual(self.status(SEATS,'x = 2 * 3\nx = 217\nreturn x'), 'literal_agreement')
        self.assertEqual(self.status(SEATS,'x = 7 * 31\ny = x\nx = 0\nreturn y'), 'certified')
        self.assertEqual(pitcher_evidence(PITCHER,response('x=max(12, 11)\nmax=0\nreturn x'))[1], 'unresolved_reference')

    def test_division_requires_the_same_recipient(self):
        q = 'There are 12 books divided equally among 3 groups. How many books are in each group?'
        self.assertEqual(self.status(q,'return 12/3'), 'certified')
        self.assertIsNone(claim(q.replace('are in each group', 'does each student get')))
        self.assertIsNone(claim(q.replace('among 3 groups', 'among 3 chİldren')))

    def test_nonzero_and_rounding_are_not_certified_by_tolerance(self):
        q = ('Ada is making dinner. She needs 100000 cups of sauce for every 1 cups of rice. '
             'It takes 100000 tomatoes to make one cup of sauce. If Ada uses 2 tomatoes, how many cups of rice should she use?')
        self.assertEqual(self.status(q,'return 1-1'), 'wrong')
        self.assertEqual(self.status(q,'return 2/100000/100000'), 'unresolved_rounding')
        self.assertEqual(self.status(SEATS,'return 217 + 0.000000001'), 'unresolved_rounding')

    def test_recipient_union_endpoints_and_twice_cue(self):
        q = ('Maya made 16 muffins, and Sara has twice as many muffins as Maya. They want to share their muffins with some friends. '
             'Maya gives away 2 muffins to each friend, and Sara gives away 4 muffins to each friend. '
             'After sharing, Maya has 10 muffins left and Sara has 16 muffins left. How many friends did they share with?')
        for n, expected in ((3, 'wrong'), (4, 'unresolved_bound'), (7, 'unresolved_bound'), (8, 'wrong')):
            with self.subTest(n=n): self.assertEqual(self.status(q,f'return {n}'), expected)
        q = ('Anne made 7 cakes. Bill made 4 more cakes than Anne and twice as many as Carl. They used their cakes to make sandwich cakes. '
             'One sandwich cake used 2 cakes and they sold each sandwich cake at $3. How much money were they able to make from the cakes they baked?')
        self.assertEqual(self.status(q,'return 30'), 'infeasible')
        self.assertIsNone(claim(q.replace('twice', 'twİce')))
