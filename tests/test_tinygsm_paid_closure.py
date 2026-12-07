import pytest

from scripts.data_audit.tinygsm_paid_closure import (
    attests_scalar_reference,
    has_separate_required_scalars,
)


def _solution(body):
    return f'```python\ndef solution():\n    {body}\n```'


_RATE = 'A train moves at a constant speed of 40 miles per hour. '
_TIME = 'How long will it take to travel 120 miles?'
_DISTANCE = 'How far will it travel in 2 hours?'
_SEEDS = 'A basket holds 11 oranges. Each orange has 7 seeds. How many seeds are there in the basket?'
_SHARE = 'Amelia had 16 marbles. Oscar gave Amelia one-quarter of Oscar\'s 16 marbles. How many marbles does Amelia have now?'
_BAG = ('A bag holds 9 blue balls and 3 yellow balls. One ball is drawn at random. '
        'What is the probability of drawing a yellow ball?')
_NONTERMINATING = _BAG.replace('9 blue', '6 blue')
_BILLS = ('Leah wants to exchange $120 for smaller bills. Leah wants to exchange 1/3 of the money '
          'into $10 bills and the remaining money into $20 bills. How many bills will Leah have in total?')


@pytest.mark.parametrize('question', [
    _RATE + _TIME + ' ' + _DISTANCE,
    _RATE + _DISTANCE + ' ' + _TIME,
    _RATE + _TIME[:-1] + ', and ' + _DISTANCE.lower(),
    _SHARE + '\n\n' + _SEEDS,
])
def test_proves_both_required_bound_scalars(question):
    assert has_separate_required_scalars(question)


@pytest.mark.parametrize('question', [
    _RATE + _TIME + ' If it arrives on time, ' + _DISTANCE.lower(),
    _RATE + _TIME + ' How far will it travel in that time?',
    _RATE + _TIME + ' How far will it travel in 3 hours?',  # Same trip, restated.
    _RATE + _TIME + ' How many hours does it take to cover 120 miles?',
    _RATE + 'How long and how far is the trip?',
    _RATE + _TIME + ' ' + _DISTANCE + ' Give only the second answer.',
    _RATE + _TIME + ' (Optional: ' + _DISTANCE + ')',
    _RATE + _TIME + ' How far will it travel in 2 hours? What is the cost?',
    _RATE + _TIME.replace('miles', 'km') + ' ' + _DISTANCE,
    _SEEDS + ' ' + _SHARE.replace("Amelia one-quarter of Oscar's", 'her one-quarter of her'),
    _SEEDS.replace('Each orange', 'Each apple') + ' ' + _SHARE,
    _SEEDS + ' ' + _SHARE.replace('one-quarter', 'one-third'),
    'Ben has 36 marbles and he wants to arrange them in rows of 6. '
    'How many rows of marbles can he make? How many marbles will he have left over?',
    'A square has a perimeter of 20 cm. What is the length of each side of the square? What is the area of the square?',
    'Samantha is baking a cake. The recipe requires 2 cups of sugar, 3 cups of flour, and 1 cup of milk. '
    'She needs to make 4 cakes for a party. If Samantha has 8 cups of sugar, 12 cups of flour and 3 cups of milk '
    'on hand, can she make all 4 cakes? If not, how many cakes can she make?',
])
def test_abstains_on_unresolved_or_not_separately_required(question):
    assert not has_separate_required_scalars(question)


@pytest.mark.parametrize(('question', 'body'), [
    (_BAG, 'return (1 / 4)'),
    (_BAG, 'return .25'),
    (_BAG.replace('9 blue balls and 3 yellow balls', '3 yellow balls and 9 blue balls'),
     'yellow = 3\n    blue = 9\n    return yellow / (blue + yellow)'),
    (_NONTERMINATING, 'return 3 / (6 + 3)'),
    (_BAG.replace('3 yellow', '0 yellow'), 'return 0'),
    (_BILLS, 'return 8'),
    (_BILLS, 'return (120 * (1 - 1/3)) // 20 + (120 * (1/3)) // 10'),
])
def test_attests_equivalent_static_scalar_returns(question, body):
    assert attests_scalar_reference(question, _solution(body))


@pytest.mark.parametrize(('question', 'response'), [
    (_BAG, _solution('return 9 / (3 + 9)')),
    (_BAG, _solution('return "0.25"')),
    (_BAG, _solution('return 0.25, 0.75')),
    (_BAG, _solution('return [0.25]')),
    (_BAG, _solution('return 0.25') + '\n' + _solution('return 0.75')),
    (_BAG, _solution('return 0.25').replace('def solution():', 'def solution(answer=0.25):')),
    (_BAG, _solution('break\n    return 0.25')),
    (_BAG, _solution('raise ValueError("must not run")\n    return 0.25')),
    (_BAG.replace('9 blue', '9 yellow'), _solution('return 0.25')),
    (_BAG.replace('drawing a yellow', 'drawing a red'), _solution('return 0.25')),
    (_BAG.replace(' drawn at random', ' drawn'), _solution('return 0.25')),
    (_BAG.replace('9 blue', '0 blue'), _solution('return True')),
    (_NONTERMINATING, _solution('return 0.3333333')),  # Tolerance alone is not proof.
    (_NONTERMINATING, _solution('return (1000000000000 + 1/3) - 1000000000000')),
    (_BILLS, _solution('return 120 / 20')),
    (_BILLS.replace('$10 bills', '$30 bills'), _solution('return 5')),
    (_BILLS.replace('1/3', '1/0'), _solution('return 8')),
    (_BILLS.replace('$20 bills', '$10 bills'), _solution('return 12')),
])
def test_does_not_attest_wrong_or_unresolved_references(question, response):
    assert not attests_scalar_reference(question, response)


# The two transpositions' questions and eligible assistant texts from the approved
# TinyGSM shard (SHA-256 d389393b96571894c1ace3510c0767334db04bb367cd8864506349158dbaf96e).
# Inline the small pinned fixture so testing never depends on reading a local shard.
@pytest.mark.parametrize('question', [
    'Hannah counts a carton of 18 strawberries, and each strawberry has 40 seeds and 3 leaves. '
    'How many total seeds are there in the carton of strawberries? Rebecca had 15 cupcakes. '
    'Sofia gave her one-third of her 24 cupcakes. How many cupcakes does Rebecca have now?',
    'A car travels at a constant speed of 60 km/h. How long will it take to travel 240 km? '
    'How far will it travel in 3 hours?',
])
def test_pinned_paid_questions_have_separate_required_scalars(question):
    assert has_separate_required_scalars(question)


def test_pinned_unpaid_references_attest_their_exact_closed_answers():
    probability = ('A bag contains 10 red balls and 20 green balls. If a ball is chosen randomly from the bag, '
                   'what is the probability that it will be a red ball?')
    counts = ('Mr. Smith has a $2000 bill that he wants to change into smaller bills so he could distribute '
              'them to his employees. He wants to change 4/10 of the money into $20 bills while the rest '
              'into $50 bills. How many pieces of bills will Mr. Smith have in all?')
    probability_reply = """```python
def solution() -> int:
    '''
    A bag contains 10 red balls and 20 green balls.
    If a ball is chosen randomly from the bag, what is the probability that it will be a red ball?
    '''
    total_balls = 10 + 20
    prob_red_ball = 10/total_balls
    result = prob_red_ball
    return result
```"""
    count_reply = """```python
def solution() -> int:
    '''
    Mr. Smith has a $2000 bill that he wants to change into smaller bills so he could distribute them to his employees.
    He wants to change 4/10 of the money into $20 bills while the rest into $50 bills.
    How many pieces of bills will Mr. Smith have in all?
    '''
    money = 2000
    fraction = 4/10
    twenty_bill = 20
    fifty_bill = 50

    twenty_money = money * fraction
    fifty_money = money - twenty_money

    twenty_bills = twenty_money // twenty_bill
    fifty_bills = fifty_money // fifty_bill

    total_bills = twenty_bills + fifty_bills
    result = total_bills
    return result
```"""
    assert attests_scalar_reference(probability, probability_reply)
    assert attests_scalar_reference(counts, count_reply)
    assert not attests_scalar_reference(probability, count_reply)
    assert not attests_scalar_reference(counts, probability_reply)


# Natural repair cases and disjoint controls from the same pinned raw shard.
_CAKE = ('Karen is having a party where she will serve cake. Each cake has 12 slices. '
         'If she invites 30 guests, how many cakes should she buy? How many slices of cake will be left over?')
_PUNCH = ('A company is having a holiday party for their employees. If they want to serve punch, '
          'and each person will drink 2 cups, and there will be 50 people at the party, how much punch should '
          'they make? If the recipe makes 6 cups of punch, how many batches should they make?')
_STOCK = ('Coach Jackson had four times as many basketballs as Coach Smith, plus 18 basketballs. '
          'If Coach Smith had 6 basketballs, how many basketballs does Coach Jackson have now, after giving away two?')
_PURCHASE = ('Student: Question 2. Kailee went to the store to buy food for the week. She bought 6 apples '
             'that cost $1.50 each, 4 bags of chips that cost $3 each and 3 boxes of pasta that cost $2 each. '
             'How much did she spend in total?')
_FRUIT_PURCHASE = ('Student: Sally went to a market to buy some fruits. She bought 4 apples that cost $1.50 each, '
                   '3 oranges that cost $2.00 each and 6 bananas that cost $0.50 each. '
                   'How much did Sally spend in total?')


@pytest.mark.parametrize('question', [_CAKE, _PUNCH])
def test_pinned_linked_questions_require_two_quantities_even_with_an_open_convention(question):
    assert has_separate_required_scalars(question)


@pytest.mark.parametrize('question', [
    'A delivery truck has a capacity of 10 tonnes. In one trip, it delivered 6 cartons weighing 200kg each, '
    '8 boxes weighing 80kg each, and 4 bags weighing 75kg each. Did the truck deliver its full capacity? '
    'If not, how many tonnes could more the truck carry at maximum?',
    'A pizza has 12 slices. If 5 people are sharing the pizza and each person wants 2 slices, '
    'how many slices will be left over?',
])
def test_pinned_capacity_or_leftovers_controls_do_not_require_two_numeric_outputs(question):
    assert not has_separate_required_scalars(question)


def test_pinned_stock_change_attests_the_original_exact_return():
    reply = (
        "```python\ndef solution() -> int:\n"
        "    '''\n"
        "    Coach Jackson had four times as many basketballs as Coach Smith, plus 18 basketballs.\n"
        "    If Coach Smith had 6 basketballs, how many basketballs does Coach Jackson have now, after giving away two?\n"
        "    '''\n"
        "    coach_smith_basketballs = 6\n"
        "    coach_jackson_basketballs = 4 * coach_smith_basketballs + 18\n"
        "    \n"
        "    coach_jackson_basketballs -= 2\n"
        "    \n"
        "    result = coach_jackson_basketballs\n"
        "    return result\n```"
    )
    assert attests_scalar_reference(_STOCK, reply)
    assert not attests_scalar_reference(_STOCK.replace('18 basketballs', '17 basketballs'), reply)


def test_pinned_itemized_purchases_attest_their_original_exact_returns():
    reply = '''```python
def solution() -> int:
    """
    Student: Question 2.
    Kailee went to the store to buy food for the week.
    She bought 6 apples that cost $1.50 each, 4 bags of chips that cost $3 each and 3 boxes of pasta that cost $2 each.
    How much did she spend in total?
    """
    apples = 6
    apple_price = 1.5
    chips = 4
    chip_price = 3
    pasta = 3
    pasta_price = 2
    apple_cost = apples * apple_price
    chip_cost = chips * chip_price
    pasta_cost = pasta * pasta_price
    total_cost = apple_cost + chip_cost + pasta_cost
    result = total_cost

    return result
```'''
    fruit_reply = '''```python
def solution() -> int:
    """
    Student: Sally went to a market to buy some fruits.
    She bought 4 apples that cost $1.50 each, 3 oranges that cost $2.00 each and 6 bananas that cost $0.50 each.
    How much did Sally spend in total?
    """
    apples = 4
    apple_price = 1.50
    oranges = 3
    orange_price = 2.00
    bananas = 6
    banana_price = 0.50
    apple_total = apples * apple_price
    orange_total = oranges * orange_price
    banana_total = bananas * banana_price
    total = apple_total + orange_total + banana_total
    result = total

    return result
```'''
    assert attests_scalar_reference(_PURCHASE, reply)
    assert attests_scalar_reference(_FRUIT_PURCHASE, fruit_reply)
    assert not attests_scalar_reference(_PURCHASE, fruit_reply)
    assert not attests_scalar_reference(_FRUIT_PURCHASE, reply)


@pytest.mark.parametrize(('question', 'value'), [
    ('Ben is a carpenter. He makes wooden tables and chairs. He uses 4 boards of wood to make a table and '
     '2 boards of wood to make a chair. He buys each board of wood for $15 and sells each table for $100 '
     'and each chair for $50. He can make 3 tables and 6 chairs in a day. How much profit does he make in a day?', 240),
    ('Student: Sarah bought 10 ice cream pints for $2.50 each, plus 5% sales tax. '
     'How much did Sarah spend in total?', 25),
    ('The cost of 16 cars is $____. One car costs $1000. What is the cost of 22 cars?', 22_000),
    ('John has 24 pencils. Sarah has two times as many pencils as John plus 5. How many pencils does Sarah have?', 53),
])
def test_pinned_controls_outside_the_two_new_scalar_contracts(question, value):
    assert not attests_scalar_reference(question, _solution(f'return {value}'))


@pytest.mark.parametrize('question', [
    _CAKE.replace('How many slices of cake will be left over?', 'How many cakes will she buy?'),
    _CAKE.replace('How many slices of cake will be left over?', 'How many dozen cakes should she buy?'),
    _CAKE.replace('how many cakes should she buy? How', 'should she buy three cakes? If not, how'),
    _CAKE.replace('How many slices of cake', 'If she has leftovers, how many slices of cake'),
    _CAKE.replace('12 slices', '0 slices'),
    _CAKE + ' Answer only the last question.',
    _PUNCH.replace('how many batches should they make?', 'how many cups should they make?'),
    _PUNCH.replace('6 cups of punch', '6 cups of juice'),
    _PUNCH.replace('6 cups', '1 cup'),
    _PUNCH.replace('If the recipe makes 6 cups of punch,', 'If they decide to make it,'),
    _PUNCH.replace('how much punch should they make?', 'will 60 cups be enough?'),
])
def test_linked_quantities_abstain_on_optional_repeated_or_unbound_asks(question):
    assert not has_separate_required_scalars(question)


def test_named_stock_change_binds_each_operand_without_a_name_or_number_exception():
    question = ('Jenna has twice as many footballs as Pablo, plus 3 footballs. '
                'If Pablo has 15 footballs, how many footballs does Jenna have now, after giving away 8 footballs?')
    assert attests_scalar_reference(question, _solution('return 2 * 15 + 3 - 8'))
    assert not attests_scalar_reference(question, _solution('return 2 * 15 + 3'))


@pytest.mark.parametrize('question', [
    _STOCK.replace('If Coach Smith', 'If Coach Brown'),
    _STOCK.replace('Coach Jackson have now', 'Coach Smith have now'),
    _STOCK.replace('Coach Smith', 'Jackson'),
    _STOCK.replace('6 basketballs', '6 boxes of basketballs'),
    _STOCK.replace('plus 18 basketballs', 'plus 18 footballs'),
    _STOCK.replace('times as many', 'times more'),
    _STOCK.replace('giving away two', 'giving away some'),
    _STOCK.replace('giving away two', 'Coach Smith gave away two'),
    _STOCK.replace('giving away two', "giving away two of Coach Smith's"),
    _STOCK.replace('giving away two', 'giving away 2.0'),
])
def test_named_stock_change_abstains_on_ambiguous_or_inconsistent_operands(question):
    assert not attests_scalar_reference(question, _solution('return 40'))


@pytest.mark.parametrize('question', [
    _PURCHASE.replace('3 boxes of pasta that cost $2 each', '3 boxes of pasta'),
    _PURCHASE.replace('4 bags of chips', '4 chips sold in bags'),
    _PURCHASE.replace('4 bags of chips that cost $3 each', '4 bags of chips that cost $3 per chip'),
    _PURCHASE.replace('3 boxes of pasta', '3 cartons each containing multiple boxes of pasta'),
    _PURCHASE.replace('6 apples', '6 dozen apples'),
    _PURCHASE.replace('$3 each', '3 Canadian dollars each'),
    _PURCHASE.replace('$1.50', '$1.5001'),
    _PURCHASE.replace('$2 each.', '$2 each, plus an unlisted fee.'),
    _PURCHASE.replace('did she', 'did he'),
    _PURCHASE.replace('in total?', 'in total, rounded to the nearest $10?'),
    _PURCHASE + ' What did the apples cost?',
])
def test_itemized_total_requires_every_price_in_the_same_unit_and_currency(question):
    assert not attests_scalar_reference(question, _solution('return 27'))


def test_itemized_total_preserves_exact_cents_not_a_rounded_or_nearby_answer():
    question = 'Sara bought 2 apples that cost $1.11 each and 3 oranges that cost $0.24 each. How much did Sara spend in total?'
    assert attests_scalar_reference(question, _solution('return 2 * 1.11 + 3 * 0.24'))
    assert not attests_scalar_reference(question, _solution('return 3'))
    assert not attests_scalar_reference(question, _solution('return 2.94000001'))


_WEEKLY_PAY = ('A company pays its employees $20 per hour for the first 40 hours they work in a week, '
               'and $30 per hour for each additional hour over 40 hours. If an employee works 50 hours in a week, '
               'how much will they be paid?')
_RECIPE_RATE = ('A recipe requires 3/4 cup of sugar for every 2 cups of flour. If you want to make 4 cups of flour, '
                'how much sugar do you need?')
_ADDITIONAL_PAGES = ('A librarian reads 100 pages in 2 hours. At the same pace, '
                     'how many pages can the librarian read in an additional hour?')
_ITEM_DISCOUNT = ('Rachel bought a bag worth $50 and a scarf worth $25. '
                  'If she got a 10% discount on the bag and spent $15 on gloves, how much did she spend in total?')
_RACE_TIME = ('An athlete runs 8 km, then bikes 20 km, and then swims 2 km. '
              'If they maintain a constant speed of 10 km/hour throughout the entire race, '
              'how long did it take to complete the race?')


@pytest.mark.parametrize(('question', 'body'), [
    (_WEEKLY_PAY, 'return 20 * 40 + (50 - 40) * 30'),
    (_WEEKLY_PAY.replace('works 50', 'works 25'), 'return 20 * 25'),
    (_RECIPE_RATE, 'return (3 / 4) / 2 * 4'),
    (_ADDITIONAL_PAGES, 'return 100 / 2 * 1'),
    (_ITEM_DISCOUNT, 'return 50 * 0.9 + 25 + 15'),
    (_ITEM_DISCOUNT.replace('on the bag', 'on the scarf'), 'return 50 + 25 * 0.9 + 15'),
    (_RACE_TIME, 'result = None\n    result = (8 + 20 + 2) / 10\n    return result'),
])
def test_later_scored_contexts_attest_standalone_local_operands(question, body):
    assert attests_scalar_reference(question, _solution(body))


@pytest.mark.parametrize(('question', 'body'), [
    (_STOCK.replace('giving away two', 'giving away 50'), 'return -8'),
    (_WEEKLY_PAY.replace('over 40', 'over 39'), 'return 1100'),
    (_WEEKLY_PAY.replace('50 hours in a week', '50 hours in two weeks'), 'return 1100'),
    (_RECIPE_RATE.replace('3/4 cup', '3/0 cup'), 'return 1.5'),
    (_RECIPE_RATE.replace('4 cups of flour', '4 cups of sugar'), 'return 1.5'),
    (_RECIPE_RATE.replace('4 cups', '4 pounds'), 'return 1.5'),
    (_ADDITIONAL_PAGES.replace('A librarian reads 100 pages in 2 hours. ', ''), 'return 50'),
    (_ADDITIONAL_PAGES.replace('the librarian', 'the student'), 'return 50'),
    (_ADDITIONAL_PAGES, 'return 150'),
    (_ITEM_DISCOUNT.replace('the bag', 'the coat'), 'return 85'),
    (_ITEM_DISCOUNT.replace('$50', '$50.01'), 'return 85.009'),
    (_RACE_TIME.replace('20 km', '20 miles'), 'return 3'),
    (_RACE_TIME.replace('throughout the entire race', 'while biking'), 'return 3'),
])
def test_later_scored_contexts_abstain_on_unbound_local_operands_or_wrong_returns(question, body):
    assert not attests_scalar_reference(question, _solution(body))
