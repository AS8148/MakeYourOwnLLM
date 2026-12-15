"""Closed stock-pitcher initial-quantity check for the progressive recipe lane."""
import math
from fractions import Fraction

from scripts.data_audit.tinygsm_source_proofs import (
    COUNT,
    NAME,
    Claim,
    D,
    bounded_reference,
    count,
    norm,
    progressive_recipe,
    rx,
    unpack,
)

# The explicit opening amount answers this exact initial-quantity ask. No default
# volume additivity and no interpretation of the later comparative are needed.
_PITCHER = rx(
    rf'{NAME} (?:made|filled) a pitcher of (?P<drink>lemonade|tea|juice|water) that contained (?P<initial>{D}) cups?\. '
    rf'(?P<p>He|She) drank (?P<branch1>{COUNT}) cups? and gave (?P<branch2>{COUNT}) cups? to (?:his|her) (?:grandma|grandpa|friend|sister|brother)\. '
    rf'The next day, (?P=p) shared half of what was left with (?:his|her) (?:little )?(?:brother|sister|friend)\. '
    rf'(?P=p) then poured (?:himself|herself) a glass that was (?P<glass>{COUNT}) cups? and found that there were (?:twice|three times) as many cups left over\. '
    r'How many cups (?:was|were) in the pitcher of (?P=drink) to start with'
)


def pitcher_evidence(question,response):
    question=norm(question)
    if 'to start with?' not in question or not (m:=_PITCHER.fullmatch(question)):
        return None
    initial=Fraction(m['initial']); a,b,glass=map(count,m.group('branch1','branch2','glass'))
    if initial-a-b < 2*glass:
        return None
    c=Claim('explicit_initial_pitcher','cup',(m['drink'].lower(),initial,a,b,glass),initial,'stated_initial')
    outcome = bounded_reference(response, augmented=True)
    if outcome is None:
        return c,'unresolved_reference',None
    actual, _ = outcome
    if Fraction(actual) == initial:
        return c,'literal_agreement',str(actual)
    if type(actual) is float and actual and math.isclose(actual,float(initial),rel_tol=1e-12,abs_tol=1e-8):
        return c,'unresolved_rounding',str(actual)
    return c,'wrong',str(actual)


def progressive_recipe_final(document,record):
    if not progressive_recipe(document,record):
        return False
    found=pitcher_evidence(*unpack(document))
    return not found or found[1]!='wrong'
