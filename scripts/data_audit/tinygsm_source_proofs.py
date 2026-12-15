"""Exclude contradicted TinyGSM references and elect canonical proved originals."""
import ast
import math
import re
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from scripts.data_audit.tinygsm_cohort_v23 import keep_other_remainder_cohort_v23
from scripts.data_audit.tinygsm_families import _identity, _raw_path
from scripts.data_audit.tinygsm_geometry import geometry_integer, geometry_key
from scripts.data_audit.tinygsm_geometry_dedup_v26 import _triangle
from scripts.data_audit.tinygsm_recipe_batch_probe import (
    _CHAIN,
    _DOZEN,
    _SHARE,
    _TIMES,
    batch_claim,
)
from scripts.data_audit.tinygsm_recipe_total_v26 import (
    keep_broad_recipe_v26,
    recipe_contract,
)
from scripts.data_audit.tinygsm_verified import _closed_role_expected
from tasks.tinygsm import TinyGSM

I = r'[1-9][0-9]{0,5}'
D = rf'(?:{I}(?:\.[0-9]{{1,4}})?|0\.[0-9]{{1,4}})'
NAME = r'[A-Z][a-z]{1,20}'
GOOD = r'cakes|cupcakes|cookies|muffins|pizzas|pies|loaves'
ITEM = r'cars|toys|books|apples|marbles|stickers|balls|pencils'
DIGITS = dict(zip(['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'], range(1, 13)))
COUNT = rf'(?:{I}|{"|".join(DIGITS)})'


def rx(s):
    return re.compile(s + r'\?', re.IGNORECASE | re.ASCII)


_PROGRESS = rx(rf'(?:Three days ago|Yesterday|Earlier today), {NAME} and {NAME} baked ({I}) ({GOOD}) for a (?:charity event|bake sale|fundraiser)\. Today, they (?:aim|plan) to bake ({I})% (?:of )?the remaining \2\. If they want to bake a total of ({I}) \2 for the (?:event|sale|fundraiser), how many \2 do they need to bake today')
_DIFFERENCE = rx(rf'A baker needs to make ({I}) (cupcakes|muffins) for a (?:birthday party|party|bake sale)\. (?:He|She) has enough batter to fill ({I}) regular-sized muffin cups or ({I}) mini-sized muffin cups\. How many more mini-sized \2 can (?:he|she) make than regular-sized \2 with the same amount of batter')
_SPARE = rx(rf'{NAME} can make ({I}) ({GOOD}) in one hour, (he|she) has ({I}) hours to cook\. If \3 needs to make ({I}) \2, how much time does \3 have left to do other things')
_PROFIT = rx(rf'{NAME} and {NAME} are selling lemonade at a fair\. They buy a pack of ({I}) lemons for \$({D}) and a pack of ({I}) cups for \$({D})\. They use one lemon and one cup to make one glass of lemonade\. They sell each glass of lemonade for \$({D})\. How much profit will they make if they sell all the lemonade they can make')
_LEMONADE = rx(rf'(?P<name>{NAME}) is making lemonade by mixing (?P<a>{D}) cups? of lemon juice, (?P<b>{D}) cups? of sugar, and (?P<c>{D}) cups? of water\. If (?P=name) has (?P<x>{D}) cups? of lemon juice, (?P<y>{D}) cups? of sugar, and (?P<z>{D}) cups? of water, how many cups of lemonade can (?P=name) make')
_VISITORS = rx(rf'A toy store has ({I}) ({ITEM})\. Each child wants to buy ({I}) \2\. If the store sold ({I}) \2 on the first day, ({I}) \2 on the second day, and ({I}) \2 on the third day, how many children can buy a (?:car|toy|book|apple|marble|sticker|ball|pencil) on the fourth day if ({I}) children enter the store')
_BAGS = rx(rf'A toy store has ({I}) toys\. ({I}) of them are ([a-z]+), ({I}) are ([a-z]+), and the rest are a mix of both\. If the store divides the toys equally between ({COUNT}) gift bags, how many toys will go in each bag')
_SEATS = rx(rf'If a train has ({I}) cars and each car has ({I}) seats, how many (?:total )?seats are on the train')
_EGGS = rx(rf'If a recipe calls for ({I}) eggs and makes ({I}) ({GOOD}), how many eggs would be needed to make ({I}) \3')
_OVEN = rx(rf'{NAME} wants to bake ({GOOD}) for a bake sale\. (He|She) can bake ({I}) \1 at a time and needs to bake ({I}) \1\. If \2 has already baked ({I}) \1, how many more times does \2 need to bake to reach (?:his|her) goal')
_CONVERT = rx(rf'{NAME} has a total of ({D}) cups? of ([a-z]+) that (he|she) needs to put into a container, if each cup contains ({D}) tablespoons? of \2, how many tablespoons of \2 does \3 need')
_SHORTFALL = rx(rf'{NAME} is baking a (?:cake|pie) that requires ({D}) cups? of (flour|sugar|milk|water)\. (He|She) has already used ({D})(?:/({I}))? cups? of \2\. How much more \2 does \3 need to add')
_ING = r'cups? of (?:flour|sugar|milk|water|butter|oats)|eggs|ripe bananas'
_CAP = rx(rf'A recipe for a (?P<good>cake|pie) requires (?P<a>{D}) (?P<i>{_ING}), (?P<b>{D}) (?P<j>{_ING}), and (?P<c>{D}) (?P<k>{_ING})\. How many (?P=good)s can be made with (?P<x>{D}) (?P=i), (?P<y>{D}) (?P=j), and (?P<z>{D}) (?P=k)')
_LOAF = rx(rf'A recipe for (?P<good>banana bread) requires (?P<a>{D}) ripe bananas, (?P<b>{D}) eggs, (?P<c>{D}) cups of flour, and (?P<d>{D}) cups of sugar\. {NAME} has (?P<x>{D}) ripe bananas, (?P<y>{D}) eggs, (?P<z>{D}) cups of flour, and (?P<w>{D}) cups of sugar\. How many loaves of (?P=good) can (?P<person>he|she) make with the ingredients (?P=person) has')
_EQUAL = rx(rf'(?:If there are|There are) ({I}) ({ITEM}) (?:to be |and they are )?divided equally (?:among|between|into) ({I}) (people|students|children|groups|boxes|bags)[,.] how many \2 (?:does each (person|student|child) get|are in each (group|box|bag))')
_RECIPIENT = dict(zip(('people','students','children','groups','boxes','bags'),('person','student','child','group','box','bag')))
_SINGULAR = {'cars':'car', 'toys':'toy', 'books':'book', 'apples':'apple', 'marbles':'marble', 'stickers':'sticker', 'balls':'ball', 'pencils':'pencil'}


@dataclass(frozen=True)
class Claim:
    family: str
    unit: str
    operands: tuple
    value: F | None
    op: str
    relation: str = 'exact'
    upper: F | None = None


def norm(q):
    return ' '.join(q.split()).removeprefix('Student: ')


def count(s):
    return int(s) if s.isdecimal() else DIGITS[s.lower()]


def claim(q):
    q = norm(q)
    if len(q) > 720:
        return None
    lo = q.lower()
    if got := recipe_contract(q):
        family, unit, operands, wanted = got
        return Claim(family, unit, operands, wanted, {'purchase_total':'mul+sub', 'inventory_reserve':'add+sub', 'elapsed_day_upper_bound':'bound'}[family], 'upper' if family == 'elapsed_day_upper_bound' else 'exact')
    if any(s in lo for s in (' dozen ', ' share ', ' times as many ', ' twice as many ', ' for every ')) and (got := batch_claim(q)):
        family, wanted = got
        if family == 'recipient_lower_bound':
            m = _SHARE.fullmatch(q)
            a, la, lb, da, db = map(F, m.group('na','la','lb','da','db'))
            first, second = (a-la)/da, (a*_TIMES[m['times'].lower()]-lb)/db
            # The wording can denote overlapping recipient sets. Unequal sizes
            # alone prove no defect; the union lies between their maximum and sum.
            return Claim('recipient_union', 'person', (first, second), wanted, 'sub+div+bound', 'range', first+second)
        if family.startswith('nonintegral'):
            return Claim(family, 'count', (), None, 'integrality', 'infeasible')
        if family == 'per_dozen':
            m = _DOZEN.fullmatch(q)
            return Claim(family, m['unit'].lower().rstrip('s'), tuple(map(F, m.group('n','amt'))), wanted, 'mul')
        m = _CHAIN.fullmatch(q)
        return Claim(family, 'cup', (*map(F, m.group('a','b','c','d')), m['target'].lower()), wanted, 'mul+div')
    if ('% the remaining ' in lo or '% of the remaining ' in lo) and (m := _PROGRESS.fullmatch(q)):
        old, rate, total = map(F, m.group(1,3,4))
        if old < total and rate <= 100:
            return Claim('remaining_percent', 'count', (old, rate, total), (total-old)*rate/100, 'sub+percent')
    if 'mini-sized' in lo and (m := _DIFFERENCE.fullmatch(q)):
        std, mini = map(F, m.group(3,4))
        if mini > std:
            return Claim('same_batter_difference', 'count', (std, mini), mini-std, 'sub')
    if ' time does ' in lo and (m := _SPARE.fullmatch(q)):
        per, hours, need = map(F, m.group(1,4,5))
        if need <= per*hours:
            return Claim('time_spare', 'hour', (per,hours,need), hours-need/per, 'div+sub')
    if 'profit' in lo and 'lemonade' in lo and (m := _PROFIT.fullmatch(q)):
        lemons, cost1, cups, cost2, price = map(F, m.groups())
        return Claim('pack_net_profit', 'USD', (lemons,cost1,cups,cost2,price), min(lemons,cups)*price-cost1-cost2, 'min+mul+sub')
    if 'cups of lemonade' in lo and (m := _LEMONADE.fullmatch(q)):
        nums = tuple(map(F, m.group('a','b','c','x','y','z')))
        return Claim('mixed_volume_without_yield', 'cup', nums, None, 'div+min', 'volume')
    if 'fourth day' in lo and (m := _VISITORS.fullmatch(q)) and f'buy a {_SINGULAR[m[2].lower()]} on' in lo:
        stock, per, d1, d2, d3, visits = map(F, m.group(1,3,4,5,6,7))
        left = stock-d1-d2-d3
        if left >= 0:
            # Preserve both one toy and full-request readings; certify only if the two agree.
            upper, full = min(visits,left), min(visits,left//per)
            return Claim('bounded_customer_count', 'person', (stock, per, d1, d2, d3, visits), F(upper), 'sub+min+floor', 'exact' if upper == full else 'upper')
    if 'gift bags' in lo and (m := _BAGS.fullmatch(q)) and m[3].lower() != m[5].lower():
        whole, part1, part2, bags = map(count, m.group(1,2,4,6))
        if part1+part2 <= whole and whole % bags == 0:
            return Claim('entire_gift_inventory', 'count', (whole,bags), F(whole,bags), 'div')
    if 'seats are on the train' in lo and (m := _SEATS.fullmatch(q)):
        cars, seats = map(F, m.groups())
        return Claim('train_seat_total', 'seat', (cars,seats), cars*seats, 'mul')
    if 'how many eggs' in lo and (m := _EGGS.fullmatch(q)):
        eggs, base, want = map(F, m.group(1,2,4))
        return Claim('egg_scaling', 'egg', (eggs,base,want), eggs*want/base, 'mul+div')
    if 'more times does' in lo and (m := _OVEN.fullmatch(q)):
        capacity, total, done = map(F, m.group(3,4,5))
        if done < total:
            return Claim('remaining_oven_batches', 'batch', (capacity,total,done), F(math.ceil((total-done)/capacity)), 'sub+ceil')
    if 'tablespoons of' in lo and (m := _CONVERT.fullmatch(q)):
        cups, per = map(F, m.group(1,4))
        return Claim('explicit_cup_conversion', 'tablespoon', (cups,per,m[2].lower()), cups*per, 'mul')
    if 'already used' in lo and (m := _SHORTFALL.fullmatch(q)):
        total, used = F(m[1]), F(m[4])/int(m[5] or 1)
        if used < total:
            return Claim('ingredient_shortfall', 'cup', (total,used,m[2].lower()), total-used, 'sub')
    if 'ingredients' in lo and (m := _LOAF.fullmatch(q)):
        recipe = tuple(map(F, m.group('a','b','c','d')))
        if not all(recipe):
            return None
        stock = tuple(map(F, m.group('x','y','z','w')))
        return Claim('four_ingredient_capacity','loaf', (*recipe,*stock), F(min(s//r for s,r in zip(stock,recipe))), 'floor+min')
    if 'can be made with' in lo and (m := _CAP.fullmatch(q)):
        ingredients = tuple(x.lower().replace('cups of','cup of') for x in m.group('i','j','k'))
        if len(set(ingredients)) == 3:
            recipe = tuple(map(F,m.group('a','b','c')))
            if not all(recipe):
                return None
            stock = tuple(map(F,m.group('x','y','z')))
            return Claim('three_ingredient_capacity',m['good'].lower(), (*recipe,*stock,*ingredients), F(min(s//r for s,r in zip(stock,recipe))), 'floor+min')
    if ('divided equally' in lo and (m := _EQUAL.fullmatch(q))
            and _RECIPIENT[m[4].lower()] == (m[5] or m[6]).lower()):
        whole, groups = map(int, m.group(1,3))
        if whole % groups == 0:
            return Claim('equal_distribution', 'count', (whole,groups,m[2].lower()), F(whole,groups), 'div')
    if 'triangle' in lo and (g := _triangle(q)) and g[1] is not None:
        return Claim('triangle_area',g[0][0],g[0][1:],F(g[1]),'mul+div')
    if ('area' in lo or 'perimeter' in lo or 'volume' in lo) and (g := geometry_key(q)) and (want := geometry_integer(g)) is not None:
        return Claim(g[0],g[1],g[2:],F(want),'geometry')
    if (g := _closed_role_expected(q, with_key=True)):
        k,want=g
        return Claim(k[0],k[1],k[2:],want,{'speed':'div','recipe':'mul+div','discount':'percent'}[k[0]])
    return None


def numeric(node, env, blocked):
    """Small Python arithmetic fragment, never invoking parsed code."""
    match node:
        case ast.Constant(value=x) if type(x) in (int,float):
            v = x
        case ast.Name(id=x):
            v = env.get(x)
        case ast.UnaryOp(op=(ast.USub() | ast.UAdd()) as op, operand=x):
            z = numeric(x,env,blocked)
            v = None if z is None else (-z if isinstance(op,ast.USub) else z)
        case ast.BinOp(left=a,op=op,right=b):
            x,y = numeric(a,env,blocked),numeric(b,env,blocked)
            if x is None or y is None:
                return None
            if isinstance(op,ast.Add): v=x+y
            elif isinstance(op,ast.Sub): v=x-y
            elif isinstance(op,ast.Mult): v=x*y
            elif isinstance(op,ast.Div) and y: v=x/y
            elif isinstance(op,ast.FloorDiv) and y: v=x//y
            elif isinstance(op,ast.Mod) and y: v=x%y
            else: return None
        case ast.Call(func=ast.Name(id=f),args=args,keywords=[]) if f in ('min','max') and f not in blocked and len(args) >= 2:
            vals = tuple(numeric(x,env,blocked) for x in args)
            v = None if None in vals else (min(vals) if f=='min' else max(vals))
        case _:
            return None
    return v if v is not None and abs(v) <= 2**42 else None


def shape(response):
    if len(response) > 4096 or not response.startswith('```python\n') or not response.endswith('\n```'):
        return None
    try:
        body=ast.parse(response[10:-4]).body
    except (ValueError,SyntaxError,RecursionError):
        return None
    if len(body)!=1 or not isinstance(fn:=body[0],ast.FunctionDef) or fn.name!='solution' or fn.decorator_list or getattr(fn,'type_params',()):
        return None
    if any((fn.args.args,fn.args.posonlyargs,fn.args.kwonlyargs,fn.args.vararg,fn.args.kwarg)):
        return None
    if fn.returns is not None and not (isinstance(fn.returns,ast.Name) and fn.returns.id in ('int','float')):
        return None
    stmts=fn.body[int(ast.get_docstring(fn,clean=False) is not None):]
    return stmts if 0<len(stmts)<=32 and isinstance(stmts[-1],ast.Return) else None


def assign(node):
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(target:=node.targets[0],ast.Name):
        return target.id,node.value
    return None

def bounded_reference(response, *, augmented=False):
    """Reduce a closed straight-line function; track arithmetic feeding its return."""
    return _reduce_straight_line(shape(response), augmented)


def _reduce_straight_line(stmts, augmented):
    if not stmts:
        return None
    assignments = []
    for node in stmts[:-1]:
        if entry := assign(node):
            assignments.append((entry[0], entry[1], False))
        elif augmented and isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            assignments.append((name, ast.BinOp(left=ast.Name(id=name,ctx=ast.Load()),op=node.op,right=node.value), True))
        else:
            return None
    # Python determines local binding at compile time, including assignments after a call.
    blocked = {name for name, _, _ in assignments if name in ('min', 'max')}
    values, operations = {}, {}

    def computed(expr):
        return any(isinstance(node, (ast.BinOp, ast.Call))
                   or isinstance(node, ast.Name) and operations.get(node.id, False)
                   for node in ast.walk(expr))

    try:
        for name, expr, aug in assignments:
            if name == '__debug__' or aug and name not in values:
                return None
            value = numeric(expr, values, blocked)
            if value is None:
                return None
            operations[name] = computed(expr)
            values[name] = value
        tail = stmts[-1].value
        value = numeric(tail, values, blocked)
        return (value, computed(tail)) if value is not None else None
    except (OverflowError, RecursionError):
        return None


def recurrence_overshoot(response, initial, rate, goal):
    """Prove the narrow geometric-threshold/overshoot AST by structure and an exact recurrence bound."""
    return _recurrence_overshoot(shape(response), initial, rate, goal)


def _recurrence_overshoot(stmts, initial, rate, goal):
    if not stmts or len(stmts)!=6 or not all(assign(s) for s in (*stmts[:3],stmts[4])):
        return None
    (start,u),(part,v),(total,w)=map(assign,stmts[:3]); result,end=assign(stmts[4]); loop=stmts[3]
    if '__debug__' in (start,part,total,result) or len({start,part,total,result})!=4 or not isinstance(loop,ast.While) or loop.orelse or len(loop.body)!=3:
        return None
    def name(x,n): return isinstance(x,ast.Name) and x.id==n
    def lit(x,n):
        return (isinstance(x,ast.Constant) and type(x.value) in (float,int)
                and (type(x.value) is int or math.isfinite(x.value)) and F(str(x.value))==n)
    def binop(x,t,l,r): return isinstance(x,ast.BinOp) and isinstance(x.op,t) and l(x.left) and r(x.right)
    same=lambda a,b:ast.dump(a)==ast.dump(b)
    test=loop.test
    if not (lit(u,initial) and binop(v,ast.Mult,lambda x:lit(x,rate/100),lambda x:name(x,start))
            and binop(w,ast.Add,lambda x:name(x,start),lambda x:name(x,part))
            and isinstance(test,ast.Compare) and name(test.left,total) and len(test.ops)==1 and isinstance(test.ops[0],ast.Lt) and lit(test.comparators[0],goal)
            and assign(loop.body[0]) and assign(loop.body[0])[0]==start and name(assign(loop.body[0])[1],total)
            and same(stmts[1],loop.body[1]) and same(stmts[2],loop.body[2])
            and binop(end,ast.Sub,lambda x:name(x,total),lambda x:lit(x,goal)) and name(stmts[-1].value,result)):
        return None
    growth = 1 + rate / 100
    margin = F(1, 10**5)
    for n in range(1, 33):
        after = initial * growth ** n
        # This conservative margin avoids threshold ties due to elementary Python float rounding.
        if abs(after-goal) < margin:
            return None
        if after>goal: return after-goal
    return None


def evidence(q,response):
    return _compare_claim(claim(q), response)


def _compare_claim(c, response):
    if not c:
        return None,'unresolved_prompt',None
    if c.relation=='infeasible': return c,'infeasible',None
    if c.relation=='volume':
        # Yield is not given. A batch-count expression can agree with a
        # consistent yield; this prompt proves neither correctness nor error.
        return c,'unresolved_yield',None
    stmts = shape(response)
    outcome = _reduce_straight_line(stmts, augmented=False)
    if outcome is None and c.family=='remaining_percent' and (actual := _recurrence_overshoot(stmts, *c.operands)) is not None:
        outcome = actual, True
    if outcome is None:
        return c,'unresolved_reference',None
    actual, worked = outcome
    exact = F(actual)
    if c.relation=='exact':
        if exact == c.value:
            return c,'certified' if worked else 'literal_agreement',str(actual)
        if type(actual) is float and actual and c.value and math.isclose(
                actual,float(c.value),rel_tol=1e-12,abs_tol=1e-8):
            return c,'unresolved_rounding',str(actual)
        return c,'wrong',str(actual)
    bound = None
    if c.relation in ('upper','range') and exact > (c.upper if c.relation=='range' else c.value):
        bound = c.upper if c.relation=='range' else c.value
    elif c.relation=='range' and exact < c.value:
        bound = c.value
    if bound is not None and not (type(actual) is float and math.isclose(actual,float(bound),rel_tol=1e-12,abs_tol=1e-8)):
        return c,'wrong',str(actual)
    return c,'unresolved_bound',str(actual)


REJECT = frozenset(('wrong','infeasible'))


def unpack(document):
    user,assistant=document['messages']
    return user['content'].partition('\n')[2],assistant['content']


_NATIVE = {'recipe': keep_broad_recipe_v26, 'remainder': keep_other_remainder_cohort_v23}


@lru_cache(maxsize=2)
def _canonical(path, identity, lane):
    """Find canonical representatives only within this native source, before shuffle."""
    task = TinyGSM.__new__(TinyGSM)
    winners={}
    with pq.ParquetFile(path) as raw:
        for gi in range(raw.num_row_groups):
            questions=raw.read_row_group(gi,columns=['question'],use_threads=False).column(0)
            pending=[]
            for j, x in enumerate(questions):
                if (question:=x.as_py()) and (candidate:=claim(question)) and candidate.relation=='exact':
                    pending.append((j,norm(question)))
            if pending:
                task.table=raw.read_row_group(gi,columns=['question','code'],use_threads=False)
                for j,q in pending:
                    if q in winners:
                        continue
                    doc=task.get_example(j)
                    if _NATIVE[lane](doc,doc) and evidence(*unpack(doc))[1]=='certified':
                        winners[q]=doc_key(doc)
    if _identity(path)!=identity:
        raise RuntimeError(f'TinyGSM shard changed while electing normalized originals: {path}')
    return winners


def _progressive(document, record, lane):
    if not _NATIVE[lane](document,record):
        return False
    q,r=unpack(document)
    _,status,_=evidence(q,r)
    if status in REJECT:
        return False
    if status=='certified':
        path=_raw_path(get_base_dir())
        return _canonical(path,_identity(path),lane)[norm(q)]==doc_key(document)
    return True


def progressive_recipe(document,record):
    return _progressive(document,record,'recipe')


def progressive_remainder(document,record):
    return _progressive(document,record,'remainder')
