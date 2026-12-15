import unittest
from fractions import Fraction as F

from scripts.data_audit.tinygsm_other_retrace import retrace_claim, retrace_evidence

AVG='Leila drove 270 miles at 30 miles per hour but returned the same distance at 45 miles an hour. What is her average speed (in mph) over the entire trip?'
VISIT='Jack drove to the beach, which was 270 miles away from his house. He drove there at 50 mph and then drove back on the same path at 30 mph. How long, in hours, did it take him to go to the beach and back?'
CHAIN="Lin drives at a speed of 50 miles per hour. He drives from his home to his friend's house, which is 30 miles away, and then drives to the mall, which is another 20 miles away. He spends 3 hours at the mall, and then drives back to his home by the same route. How many minutes does Lin spend driving in total?"
FASTER='A delivery truck drives 180 miles from city A to city B. It takes him 3 hours to reach his destination. If the driver takes the same route to go back, but drives 30% faster, how many hours will it take him to return to city A?'


def grade(q,x):
    return retrace_evidence(q, f'```python\ndef solution():\n    return {x}\n```')[1]


class RetracedRoute(unittest.TestCase):
    def test_equal_length_averages_use_total_elapsed(self):
        self.assertEqual(grade(AVG,'2*270/(270/30+270/45)'), 'agreed')
        self.assertEqual(grade(AVG,'(30+45)/2'), 'wrong')
        for a,b in [('the same distance','a longer distance'),('45 miles an hour','45 km/h'),('(in mph)','(in km/h)')]:
            self.assertIsNone(retrace_claim(AVG.replace(a,b)))

    def test_out_and_back_time_units_and_roles(self):
        self.assertEqual(grade(VISIT,'270/50+270/30'), 'agreed')
        self.assertEqual(grade(VISIT.replace('in hours','in minutes'),'270/50+270/30'), 'wrong')
        self.assertIsNone(retrace_claim(VISIT.replace('He drove','She drove')))
        self.assertIsNone(retrace_claim(VISIT.replace('beach and back','store and back')))

    def test_wait_is_elapsed_not_driving(self):
        self.assertEqual(grade(CHAIN,'2*(30+20)*60/50'), 'agreed')
        self.assertEqual(grade(CHAIN,'(2*(30+20)/50+3)*60'), 'wrong')
        self.assertEqual(retrace_claim(CHAIN.replace('driving in total','on the entire trip including the stop'))[1],300)
        self.assertIsNone(retrace_claim(CHAIN.replace('his friend','her friend')))
        self.assertIsNone(retrace_claim(CHAIN.replace('by the same route','by a different route')))

    def test_conditional_return_rounding_is_not_agreement(self):
        self.assertEqual(retrace_claim(FASTER)[1],F(30,13))
        self.assertEqual(grade(FASTER,'3/1.3'), 'agreed')
        self.assertEqual(grade(FASTER,'round(3/1.3,2)'), 'ambiguous')
        self.assertIsNone(retrace_claim(FASTER.replace('return to city A','return to city C')))
        self.assertIsNone(retrace_claim(FASTER.replace('take him to return','take her to return')))
