"""Positive Magicoder selection by closed integer and string operation contracts."""
import ast
import re

from scripts.data_audit.catalog_contracts import keep_magicoder_complement
from v28_positive_contracts import FAILED, _check_examples_with_calculator, fixture, parsed

FENCE = re.compile(r'```(?:python|py)[ \t]*\n(.*?)\n```', re.S|re.I)
CALENDAR = re.compile(
    r'You are tasked with creating a Python function that determines whether a given year is a leap year or not\. '
    r'A leap year is a year that is exactly divisible by (?P<a>[0-9]+), except for years that are exactly divisible by (?P<b>[0-9]+) but not by (?P<c>[0-9]+)\. '
    r'For example, the year (?P<yes>[0-9]+) was a leap year, but the years (?P<no1>[0-9]+), (?P<no2>[0-9]+), and (?P<no3>[0-9]+) were not\.\n\n'
    r'Write a Python function `(?P<fn>\w+)\((?P<var>\w+)\)` that takes an integer `(?P=var)` as input and returns `True` if the year is a leap year, and `False` otherwise\.\n\n'
    r'The function should adhere to the following rules:\n- If the year is divisible by (?P=a), it is a leap year, unless:\n'
    r'  - The year is divisible by (?P=b) but not by (?P=c), in which case it is not a leap year\.\n\n'
    r'You should implement the function according to the following signature:\n```python\n'
    r'def (?P=fn)\((?P=var)\):\n    # Your implementation\n```\n\nExample:\n(?P<examples>```python\n[\s\S]+\n```)', re.ASCII)
STRING = re.compile(
    r'You are tasked with creating a Python function that replaces a placeholder `(?P<marker><[A-Z_]+>)` in a given string with a user-provided name\. '
    r'The function should also check if a specific substring is present in the modified string and return a boolean value based on the presence of the substring\.\n\n'
    r'Write a Python function `(?P<fn>\w+)` that takes three parameters:\n'
    r'- `(?P<s>\w+)` \(string\): A string containing the placeholder `(?P=marker)`\.\n'
    r'- `(?P<n>\w+)` \(string\): The name to replace the placeholder `(?P=marker)` in the `(?P=s)`\.\n'
    r'- `(?P<t>\w+)` \(string\): The substring to check for in the modified string\.\n\n'
    r'The function should replace the `(?P=marker)` placeholder in the `(?P=s)` with the provided `(?P=n)`, and then check if the `(?P=t)` is present in the modified string\. '
    r'If the `(?P=t)` is present, the function should return `True`; otherwise, it should return `False`\.\n\n'
    r'Example:\n(?P<examples>```python\n[\s\S]+\n```)', re.ASCII)
CASE = re.compile(r'(?P<call>.+?)\s*#\s*Output:\s*(?P<value>True|False)', re.I)


def examples(block):
    m=FENCE.fullmatch(block)
    if m is None:
        return ()
    cases=[]
    for line in m[1].splitlines():
        match=CASE.fullmatch(line.strip())
        if match is None:
            return ()
        call=parsed(match['call'],'eval').body
        if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='print' and len(call.args)==1 and not call.keywords:
            call=call.args[0]
        cases.append(fixture(call,parsed(match['value'],'eval').body))
    return cases


def _leap(fn,m,cases,calculate):
    if tuple(map(int,(m['a'],m['b'],m['c'])))!=(4,100,400) or len(fn.args.args)!=1 or fn.args.args[0].arg!=m['var']:
        return None
    # Every observation of the input is reduced mod a divisor of 400. No
    # reassignment: all integer inputs therefore reduce to these 400 cases.
    allowed=set()
    for n in ast.walk(fn):
        if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Mod) and isinstance(n.left,ast.Name) and n.left.id==m['var']:
            x=n.right
            if not isinstance(x,ast.Constant) or type(x.value) is not int or x.value not in (4,100,400):
                return None
            allowed.add(id(n.left))
    if not allowed or any(isinstance(n,ast.Name) and n.id==m['var'] and id(n) not in allowed for n in ast.walk(fn)):
        return None
    expected=lambda y:y%4==0 and (y%100!=0 or y%400==0)
    if not expected(int(m['yes'])) or any(expected(int(m[k])) for k in ('no1','no2','no3')):
        return None
    if any(len(args)!=1 or type(args[0]) is not int or want is not expected(args[0]) for _,args,want in cases):
        return None
    if any(calculate((y,))[1] is not expected(y) for y in range(400)):
        return None
    return 'gregorian_residue_classes',400


def _string(fn,m,cases):
    s,n,t=(m['s'],m['n'],m['t']); p=m['marker']
    if len({s,n,t})!=3 or [x.arg for x in fn.args.args]!=[s,n,t]:
        return None
    statements=fn.body[1:] if ast.get_docstring(fn,clean=False) is not None else fn.body
    # Check the string-operation contract over the exact str domain (not just
    # examples): one literal replacement and substring membership of its result.
    dumps=tuple(ast.dump(x) for x in statements)
    if len(statements)==2 and isinstance(a:=statements[0],ast.Assign) and len(a.targets)==1 and isinstance(a.targets[0],ast.Name):
        result=a.targets[0].id
        target=f'{result} = {s}.replace({p!r}, {n})\nreturn {t} in {result}'
        if result==t:
            return None
    else:
        target=f'return {t} in {s}.replace({p!r}, {n})'
    if dumps!=tuple(ast.dump(x) for x in parsed(target).body):
        return None
    if any(len(args)!=3 or any(type(v) is not str for v in args) or want is not (args[2] in args[0].replace(p,args[1])) for _,args,want in cases):
        return None
    return 'literal_replace_membership',len(cases)


def closed_magicoder_contract(document):
    q,a=(m['content'] for m in document['messages'])
    if len(q)>3500 or len(a)>3500:
        return None
    calendar=CALENDAR.fullmatch(q)
    matcher=calendar or STRING.fullmatch(q)
    block=FENCE.fullmatch(a)
    if matcher is None or block is None:
        return None
    try:
        body=parsed(block[1]).body
        if len(body)!=1 or not isinstance(fn:=body[0],ast.FunctionDef) or fn.name!=matcher['fn']:
            return None
        cases=examples(matcher['examples'])
        checked=_check_examples_with_calculator(fn,cases)
        if checked is None or not checked[1][0]:
            return None
        if calendar is not None:
            return _leap(fn,calendar,cases,checked[0])
        return _string(fn,matcher,cases)
    except FAILED:
        return None


def keep_closed_magicoder(document,record):
    return closed_magicoder_contract(document) is not None and keep_magicoder_complement(document,record)
