"""Unit tests for `scripts.data_audit.tinygsm_paid_domain` impossible-domain contradiction rules."""

import pytest

from scripts.data_audit.tinygsm_paid_domain import paid_domain_contradiction


def _reply(code):
    return f"```python\n{code}\n```"


def _return(expression):
    return _reply(f"def solution():\n    return {expression}")


_MARBLES = (
    "Lina put 45 marbles in a bucket. She gave some away. How many marbles are left in the bucket?"
)
_WATER = "The rain filled a barrel with 30 liters of water. How much water is left in the barrel?"
_TIME = "A train travels at 80 miles per hour. How long will it take to travel 40 miles?"

# Reviewed blinded-margin questions and approved assistant code, with the task's
# normal solution entry name and fence. No test reads a shard or runs a reference.
_COINS = (
    "Jennifer had a bag of 86 coins and a pouch of additional 29 coins. After the new "
    "pouch was added, "
    "Jennifer sold half of all the coins. How many coins did Jennifer sell?"
)
_TANK = (
    "If a water tank can be filled by one tap in 12 hours and the other tap can empty the "
    "tank in 8 hours, "
    "then how long will it take to fill the tank if both taps are opened simultaneously?"
)
_CLASS = (
    "A classroom has 30 students. If 75% of them are girls, how many boys are there in the class?"
)


@pytest.mark.parametrize(
    ("question", "source", "reason"),
    [
        (
            _COINS,
            '''def solution() -> int:
    """
    Jennifer had a bag of 86 coins and a pouch of additional 29 coins.
    After the new pouch was added, Jennifer sold half of all the coins.
    How many coins did Jennifer sell?
    """
    count_total_coins = 86 + 29
    count_sold_coins = count_total_coins / 2
    result = count_sold_coins

    return result''',
            "off_integer_lattice",
        ),
        (
            _TANK,
            """def solution() -> int:
    '''
    If a water tank can be filled by one tap in 12 hours and the other tap can empty the tank in 8 hours, then how long will it take to fill the tank if both taps are opened simultaneously?
    '''
    capacity = 1
    fill_time = 12
    empty_time = 8
    combined_time = 1/((1/fill_time)-(1/empty_time))
    result = combined_time
    return result""",
            "below_zero",
        ),
        (
            _CLASS,
            '''def solution() -> int:
    """
    A classroom has 30 students.
    If 75% of them are girls, how many boys are there in the class?
    """
    total_students = 30
    girls = total_students * 0.75
    boys = total_students - girls
    result = boys
    return result''',
            "off_integer_lattice",
        ),
    ],
)
def test_impossible_values_use_the_final_return(question, source, reason):
    assert paid_domain_contradiction(question, _reply(source)) == reason


@pytest.mark.parametrize(
    ("question", "expression", "reason"),
    [
        (_MARBLES, "91/2", "off_integer_lattice"),
        (_MARBLES, "-3/2", "below_zero"),
        (_WATER, "-3/2", "below_zero"),
        (_TIME, "-3/2", "below_zero"),
        ("Lina was 5 years old two years ago. How old is Lina now?", "-1", "below_zero"),
        ("A bus drove 25 miles overnight. How far did the bus travel?", "-1", "below_zero"),
        (
            "Mills and Dale are towns on the coast. How far apart are Mills and Dale?",
            "-2",
            "below_zero",
        ),
        (
            "The shop made 50 whole cakes. How many whole cakes did the shop sell?",
            "27/2",
            "off_integer_lattice",
        ),
        (
            "The carton of iced tea contains 12 cans. How many cans of iced tea are left "
            "in the carton?",
            "-8",
            "below_zero",
        ),
    ],
)
def test_rejects_only_negative_magnitudes_or_fractional_counts(question, expression, reason):
    assert paid_domain_contradiction(question, _return(expression)) == reason


# Frozen natural near-scope cases whose original returns led the scratch matcher
# to overreach. They are abstentions, not independently attested references.
@pytest.mark.parametrize(
    ("question", "source"),
    [
        (
            (
                "A restaurant is planning to make 5 loaves of bread for the day. Each loaf "
                "requires 4 cups of flour. "
                "If there are 16 cups of flour in a bag, how many bags of flour will the "
                "restaurant need to make all 5 loaves?"
            ),
            '''def solution() -> int:
    """
    A restaurant is planning to make 5 loaves of bread for the day.
    Each loaf requires 4 cups of flour.
    If there are 16 cups of flour in a bag, how many bags of flour will the restaurant need to make all 5 loaves?
    """
    loaves_to_make = 5
    cups_of_flour_per_loaf = 4
    cups_of_flour_per_bag = 16

    total_cups_of_flour_needed = loaves_to_make * cups_of_flour_per_loaf
    bags_of_flour_needed = total_cups_of_flour_needed / cups_of_flour_per_bag

    result = bags_of_flour_needed
    return result''',
        ),
        (
            "Student: John has 3 apples. He gave half of his apples to Sarah. How many "
            "apples does John have now?",
            '''def solution() -> int:
    """
    Student: John has 3 apples.
    He gave half of his apples to Sarah.
    How many apples does John have now?
    """
    john_apples = 3
    john_gave = john_apples / 2
    john_left = john_apples - john_gave

    return john_left''',
        ),
        (
            (
                "Jillian is taking her cats to the vet. She has carried 7 equal-sized "
                "carriers of cats and adds them to the "
                "28 carriers she already had. She is now ready to take 99 cats to the vet. "
                "How many cats can each carrier "
                "in the group hold?"
            ),
            """def solution() -> int:
    '''
    Jillian is taking her cats to the vet.
    She has carried 7 equal-sized carriers of cats and adds them to the 28 carriers she already had.
    She is now ready to take 99 cats to the vet.
    How many cats can each carrier in the group hold?
    '''
    carriers_already_had = 28
    carriers_added = 7
    total_carriers = carriers_already_had + carriers_added
    
    cats_to_take = 99
    cats_per_carrier = cats_to_take / total_carriers
    
    result = cats_per_carrier
    return result""",
        ),
    ],
)
def test_borderline_questions_stay_unjudged(question, source):
    assert paid_domain_contradiction(question, _reply(source)) is None


@pytest.mark.parametrize(
    "question",
    [
        "Lina put 45 marbles across 10 bowls. On average, how many marbles are in each bowl?",
        "The clerk estimates 5 marbles were sold. How many marbles are left in the bucket?",
        "The clerk logs fractional bags of flour. How many bags does the clerk have?",
        "The company has 30 employees. The number of employees increased by 15%. How many "
        "employees are left?",
        "Lina had 45 marbles and had half of one marble painted. How many marbles does Lina have?",
        "Lina had 45 marbles but the seller returned 4 marbles. How many marbles does Lina have?",
        "A contractor planted flowers and shrubs. How many whole flowers and shrubs did "
        "the contractor plant?",
        "Jo supplied the data. How many students are there in the class and how much did they pay?",
        _MARBLES + " Explain your answer.",
        "Additional questions are: Lina has 3 marbles. How many marbles does Lina have?",
        "The driver changed directions. What is the net displacement?",
        "The driver changed directions. How far did the car move from the origin on the x-axis?",
        "Lina is struggling with her assignment. How far is Lina from her goal?",
        "The boat is moving. How far will it travel in 2 hours and 5 minutes?",
        "The liquid is in a barrel. How long in minutes will it take to empty if it takes 2 hours?",
        "Milk and water fill a barrel. How much water and milk is left in the barrel?",
        "A carton of juice contains 12 cans. A server poured from half a can. How many "
        "cans of juice are left in the carton?",
        "The carton of milk contains 2 cans. How many cans of juice are left in the carton?",
        "Rivera has 30 votes. What percent of the votes were for Rivera?",
        "A recipe uses 15 cups of flour. How many cups of flour are needed?",
    ],
)
def test_unbound_domain_does_not_turn_an_agreeing_return_into_a_tag(question):
    assert paid_domain_contradiction(question, _return("-5/2")) is None


@pytest.mark.parametrize(
    ("question", "expression", "reason"),
    [
        (_MARBLES, "2.000004", None),
        (_MARBLES, "2.000005", "off_integer_lattice"),
        (_MARBLES, "(1000000000000 + 0.25001) - 1000000000000", None),
        (_WATER, "-0.000002", None),
        (_WATER, "-0.000003", "below_zero"),
        (_WATER, "(1000000000000 - 0.00001) - 1000000000000", None),
        (_WATER, "0", None),
        (_WATER, "1/3", None),
        (_TIME, "1/2", None),
        (_MARBLES, "200", None),  # An integer does not attest correctness or a stock cap.
    ],
)
def test_near_boundaries_disagreement_and_compatible_values(question, expression, reason):
    assert paid_domain_contradiction(question, _return(expression)) == reason


@pytest.mark.parametrize(
    "response",
    [
        _return("(-3, -4)"),
        _return('"-3"'),
        _return("True"),
        _return("-1/0"),
        _return('float("-inf")'),
        _return("45") + "\n" + _return("-1"),
        _reply("def solution(value=-1):\n    return value"),
        _reply("def solution():\n    temporary = -99\n    return 45"),
        "```python\ndef solution():\n    return -1",
    ],
)
def test_requires_complete_safe_scalar_return(response):
    assert paid_domain_contradiction(_MARBLES, response) is None


def test_earlier_imperative_request_prevents_single_domain():
    question = "Give the number of hats sold. Lina has 45 marbles. How many marbles does Lina have?"
    assert paid_domain_contradiction(question, _return("-1")) is None
    assert paid_domain_contradiction(question.split(". ", 1)[1], _return("-1")) == "below_zero"
