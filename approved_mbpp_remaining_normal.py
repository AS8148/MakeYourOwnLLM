"""Close remaining small, valid-domain MBPP witnesses without evaluating references."""
from collections import Counter
import ast
import re

from approved_catalog_contracts import _FENCE, _MARKER, _body, _single_function
from approved_mbpp_affirmative import _UNBOUND_PARALLELOGRAM, full_fixture_agreement
from approved_mbpp_full_contracts import full_contradiction, keep_reference, shape, signature
from v28_positive_contracts import FAILED, assertion, parsed

_RIGHT_LIST_ROTATION = 'rotate a given list by specified number of items to the right direction'

_EXTRA = {
    'find the maximum element in a sorted and rotated array': ('rotation_loses_duplicate_plateau', 3, '', 'x,lo,hi', '''
if hi < lo:
    return x[0]
if hi == lo:
    return x[lo]
mid = lo+(hi-lo)//2
if mid<hi and x[mid+1]<x[mid]:
    return x[mid]
if mid>lo and x[mid]<x[mid-1]:
    return x[mid-1]
if x[lo]>x[mid]:
    return recur(x,lo,mid-1)
else:
    return recur(x,mid+1,hi)
'''),
    'remove similar rows from the given tuple matrix': ('destroys_repeated_cells_in_remaining_row', 1, '', 'x', '''
result=set(sorted([tuple(sorted(set(row))) for row in x]))
return result
'''),
    'convert tuple string to integer tuple': ('rejects_canonical_singleton_tuple', 1, '', 'text', '''
result=tuple(int(i) for i in text.replace('(','').replace(')','').replace('...','').split(', '))
return result
'''),
    'left rotate the string': ('rotation_does_not_wrap_distance', 2, '', 's,d', '''
result=s[d:]+s[0:d]
return result
'''),
    'print check if the triangle is scalene or not': ('bitwise_excludes_real_triangle_sides', 3, '', 'a,b,c', '''
if a != b & b != c & c != a:
    return True
else:
    return False
'''),
    'sort dictionary items by tuple product of keys for the given dictionary with tuple keys': ('omits_product_tail', 1, '', 'data', '''
result={key:data[key] for key in sorted(data.keys(),key=lambda ele: ele[1]*ele[0])}
return result
'''),
    'find the occurrence and position of the substrings within a string': ('regex_instead_of_literal_occurrence', 2, 'import re', 's,p', '''
for m in re.finditer(p,s):
    lo=m.start()
    hi=m.end()
    return s[lo:hi],lo,hi
'''),
    'find the length of the last word in a given string': ('tab_not_word_boundary', 1, '', 's', '''
length=0
text=s.strip()
for i in range(len(text)):
    if text[i]==' ':
        length=0
    else:
        length+=1
return length
'''),
    'find minimum adjacent swaps required to sort binary array': ('empty_inversion_count_undefined', 2, '', 'x,n', '''
zeros=[0]*n
count=0
zeros[n-1]=1-x[n-1]
for i in range(n-2,-1,-1):
    zeros[i]=zeros[i+1]
    if x[i]==0:
        zeros[i]=zeros[i]+1
for i in range(0,n):
    if x[i]==1:
        count=count+zeros[i]
return count
'''),
}
_EXTRA = {p:(lab,n,_body(module),shape(args,body)) for p,(lab,n,module,args,body) in _EXTRA.items()}


def _product_factors(value):
    match value:
        case ast.BinOp(left=left, op=ast.Mult(), right=right):
            yield from _product_factors(left)
            yield from _product_factors(right)
        case ast.Name(id=name):
            yield name
        case ast.Constant(value=2):
            yield 2
        case _:
            yield None


def _perimeter_uses_product(fn, params):
    match fn.body:
        case [ast.Return(value=value)]:
            pass
        case [ast.Assign(targets=[ast.Name(id=target)], value=value), ast.Return(value=ast.Name(id=result))] if target == result:
            pass
        case _:
            return False
    return Counter(_product_factors(value)) == Counter((*params, 2))


def _fixture_contradiction(source, raw_test, *, rotation):
    try:
        ref = _single_function(parsed(source))
        tests = parsed(raw_test).body
        if not ref or len(tests) != 1 or not isinstance(tests[0], ast.Assert) or tests[0].msg is not None:
            return None
        fn, params = ref
        name, args, output = assertion(tests[0])
        if name != fn.name or len(args) != len(params):
            return None
        if rotation:
            if (len(args) in (2, 3) and isinstance(items := args[0], list) and isinstance(output, list)
                    and all(type(offset) is int for offset in args[1:])
                    and (len(items) != len(output) or Counter(items) != Counter(output))):
                return 'right_list_rotation_changes_elements'
        elif len(args) == 2 and _perimeter_uses_product(fn, params):
            return 'parallelogram_perimeter_uses_product'
    except FAILED:
        return None
    return None


def normal_contradiction(document):
    return full_contradiction(document) or _additional_contradiction(document)


def _additional_contradiction(document):
    user,response=(m['content'] for m in document['messages'])
    prompt,marker,raw_test=user.partition(_MARKER)
    if not marker or not (match:=re.fullmatch(r'Write a (?:python )?function to (.+)\.',prompt,re.I)):
        return None
    intent = match[1].lower()
    case = _EXTRA.get(intent)
    rotation = intent == _RIGHT_LIST_ROTATION
    if case is None and not rotation and not _UNBOUND_PARALLELOGRAM.fullmatch(prompt):
        return None
    if (src:=re.fullmatch(_FENCE,response,re.S)) is None:
        return None
    if case is None:
        return _fixture_contradiction(src[1], raw_test, rotation=rotation)
    tag,n,module,expected=case
    try:
        ref=_single_function(ast.parse(src[1]),module=module)
        tests=ast.parse(raw_test).body
        if (not ref or len(ref[1])!=n or len(tests)!=1 or not isinstance(tests[0],ast.Assert)
                or not isinstance(test:=tests[0].test,ast.Compare) or len(test.ops)!=1 or not isinstance(test.ops[0],ast.Eq)
                or not isinstance(call:=test.left,ast.Call) or not isinstance(call.func,ast.Name)
                or call.func.id!=ref[0].name or call.keywords or len(call.args)!=n):
            return None
        fn=ref[0]
        if tag=='rotation_loses_duplicate_plateau':
            if fn.name in ref[1]:return None
            for node in ast.walk(fn):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id==fn.name:
                    node.func.id='recur'
        if signature(fn)==expected:return tag
    except (SyntaxError,ValueError,RecursionError):
        return None
    return None


def keep_normal(document,record):
    return keep_reference(document,record) and _additional_contradiction(document) is None


def keep_affirmative(document,record):
    return keep_normal(document,record) and full_fixture_agreement(document) is not None


def keep_residual(document,record):
    return keep_normal(document,record) and full_fixture_agreement(document) is None
