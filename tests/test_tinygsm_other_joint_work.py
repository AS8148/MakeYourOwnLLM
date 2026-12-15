import unittest
from fractions import Fraction as F

from scripts.data_audit.tinygsm_other_joint_work import (
    joint_work_scope,
    refine_joint_work,
)
from tasks.eval_suite import render_python_math_question

BASE = ('no_closed_contract', 'unresolved')
PAIR = 'Al can paint a wall in 6 hours and Bea can paint the same wall in 4 hours.'
LEAVE = ' They work together for 2 hours and then Al leaves.'
REMAIN = ' How long will it take for Bea to finish the rest of the wall?'
ASK = ' If they work together, how long will it take them to paint the wall?'


def vote(prompt, expr, before=BASE):
    document = {'messages': [{'content': render_python_math_question(prompt)},
                             {'content': f'```python\ndef solution():\n    return {expr}\n```'}]}
    return refine_joint_work(document, before)


class JointWork(unittest.TestCase):
    def test_distinct_workers_and_same_job(self):
        self.assertEqual(vote(PAIR + ASK, '6*4/(6+4)'), ('other_joint_work_simultaneous', 'computed_agreement'))
        for old, new in [('the same wall', 'a wall'), ('Bea can', 'Al can'), ('paint the same wall', 'build the same wall'),
                         ('them to paint the wall', 'them to paint the room'), ('they work together', 'they work together to build the wall')]:
            self.assertEqual(vote((PAIR + ASK).replace(old, new), '6*4/(6+4)'), BASE)
        self.assertEqual(vote(PAIR + ASK, '3', ('existing_rule', 'computed_agreement')), ('existing_rule', 'computed_agreement'))
        self.assertEqual(vote(PAIR.replace('Bea can', 'His friend Al can') + ASK, '6*4/(6+4)'), BASE)
        response = '```python\ndef solution():\n    result = 6*4/(6+4)\n    display = f\"{result} hours\"\n    return result\n```'
        doc = {'messages': [{'content': render_python_math_question(PAIR + ASK)}, {'content': response}]}
        self.assertEqual(refine_joint_work(doc, BASE), ('other_joint_work_simultaneous', 'computed_agreement'))
        doc['messages'][1]['content'] = response.replace('return result', 'return display')
        self.assertEqual(refine_joint_work(doc, BASE), BASE)

    def test_bare_pronoun_never_introduces_a_second_worker(self):
        premise = 'A man can paint a wall in 6 hours and he can paint the same wall in 4 hours.'
        self.assertEqual(vote(premise + ASK, '6*4/(6+4)'), BASE)
        self.assertEqual(vote(premise.replace('and he can', 'and another painter can') + ASK, '6*4/(6+4)'),
                         ('other_joint_work_simultaneous', 'computed_agreement'))
        self.assertEqual(vote((PAIR + ASK).replace('Bea can', 'she can'), '6*4/(6+4)'), BASE)

    def test_scheduled_break_cannot_extend_already_completed_work(self):
        q = PAIR + ' If they both start painting at 9 a.m., and Al takes a break of 1 hour after painting for 3 hours, how long will it take them to finish painting the wall together?'
        self.assertEqual(vote(q, '6*4/(6+4)'), ('other_joint_work_finishes_before_break', 'computed_agreement'))
        self.assertEqual(vote(q.replace('for 3 hours', 'for 2 hours'), '6*4/(6+4)'), BASE)
        self.assertEqual(vote(q.replace('Al takes', 'Cy takes'), '6*4/(6+4)'), BASE)

    def test_remaining_vs_elapsed(self):
        self.assertEqual(joint_work_scope(PAIR + LEAVE + REMAIN)[0][1], F(2,3))
        self.assertEqual(joint_work_scope(PAIR + LEAVE + ' How many hours will it take in total?')[0][1], F(8,3))
        self.assertEqual(vote(PAIR + LEAVE + REMAIN, '2/3'), ('other_joint_work_remaining', 'computed_agreement'))
        self.assertEqual(vote(PAIR + LEAVE + REMAIN, '8/3'), ('other_joint_work_remaining', 'reject'))
        for left, right in [(LEAVE, ' They work together for 3 hours and then Al leaves.'),
                            ('Al leaves', 'Cy leaves'), ('Bea to finish', 'Al to finish'),
                            ('finish the rest', 'finish building the rest'),
                            ('Al leaves', 'Al leaves and Cy continues alone')]:
            self.assertIsNone(joint_work_scope((PAIR+LEAVE+REMAIN).replace(left,right))[0])

    def test_time_unit_and_rounding(self):
        q = PAIR.replace('4 hours', '240 minutes') + ASK
        self.assertIsNone(joint_work_scope(q)[0])
        self.assertEqual(joint_work_scope(q.replace('how long', 'how many minutes'))[0][1], 144)
        self.assertIsNone(joint_work_scope(q.replace('4 hours', '4 days').replace('240 minutes', '4 days').replace('how long', 'how many hours'))[0])
        self.assertEqual(vote(PAIR + ASK, '1/(1/4+1/6)'), BASE)  # One-ULP shadow only.
        self.assertEqual(vote(PAIR + ASK, '144'), BASE)  # Same value in unstated minutes.
        two = PAIR.replace('6 hours', '7 minutes').replace('4 hours', '11 minutes') + ASK
        seconds = 'round(60*7*11/(7+11), 2)'
        self.assertEqual(vote(two, seconds), BASE)
        self.assertEqual(vote(two.replace('how long', 'how many minutes'), seconds),
                         ('other_joint_work_simultaneous', 'reject'))
        self.assertEqual(vote(two, '7*11/(7+11)'), ('other_joint_work_simultaneous', 'computed_agreement'))
        self.assertEqual(vote(two, '10000'), ('other_joint_work_simultaneous', 'reject'))
