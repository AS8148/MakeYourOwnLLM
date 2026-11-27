"""Additional normal-domain MBPP contradictions proved by prompt and passive AST shape."""
import ast
import re

from approved_catalog_contracts import _FENCE, _MARKER, _body, _single_function, keep_mbpp, mbpp_contradiction

# Preserve external bindings; alpha-normalize only names in the passive function's
# parameter/binding environment. The rest of each AST, including branch placement,
# operators, literals and control flow, has to match the complete proof template.
_EXTERNAL = frozenset('len sorted range re max min pow str int list'.split())


def signature(fn):
    locals_ = list(arg.arg for arg in fn.args.args)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id not in locals_:
            locals_.append(node.id)
    if len(locals_) != len(set(locals_)) or _EXTERNAL.intersection(locals_):
        return None
    rename = {v:f'__bound_{i}' for i,v in enumerate(locals_)}

    class Normalize(ast.NodeTransformer):
        def visit_Name(self,node):
            return ast.Name(id=rename.get(node.id,node.id),ctx=node.ctx)

    normalize = Normalize()
    return tuple(ast.dump(normalize.visit(node),include_attributes=False) for node in fn.body)


def shape(function, code):
    tree=ast.parse('def f('+function+'):\n'+'\n'.join('    '+line for line in code.strip('\n').splitlines()))
    return signature(tree.body[0])


_CASES = {
    'find all adverbs and their positions in a given sentence by using regex': ('adverbs_early_return', 1, 'import re', 'text', r'''
for m in re.finditer(r"\w+ly", text):
    return '%d-%d: %s' % (m.start(),m.end(),m.group(0))
'''),
    'check if the two given strings are permutations of each other': ('permutation_ignores_suffix', 2, '', 'x,y', '''
n = len(x)
m = len(y)
if n != m:
    return False
a = sorted(x)
x = " ".join(a)
b = sorted(y)
y = " ".join(b)
for i in range(0,n,1):
    if x[i] != y[i]:
        return False
return True
'''),
    'check whether two given lines are parallel or not': ('vertical_parallel_lines', 2, '', 'a,b', '''
return a[0]/a[1] == b[0]/b[1]
'''),
    'count those characters which have vowels as their neighbors in the given string': ('singleton_vowel_neighbors', 1, '', 's', '''
out=0
v=['a','e','i','o','u']
for i in range(1,len(s)-1):
    if s[i] not in v and (s[i-1] in v or s[i+1] in v):
        out += 1
if s[0] not in v and s[1] in v:
    out += 1
if s[-1] not in v and s[-2] in v:
    out += 1
return out
'''),
    'check whether the given string is made up of two alternating characters or not': ('singleton_two_characters', 1, '', 's', '''
for i in range(len(s)-2):
    if s[i] != s[i+2]:
        return False
if s[0] == s[1]:
    return False
return True
'''),
    'check whether the given two numbers have same number of digits or not': ('binary64_digit_underflow', 2, '', 'a,b', '''
while a > 0 and b > 0:
    a = a/10
    b = b/10
if a == 0 and b == 0:
    return True
return False
'''),
    'find the maximum sum that can be formed which has no three consecutive elements present': ('forced_negative_selection', 2, '', 'x,n', '''
s=[0 for k in range(n)]
if n >= 1:
    s[0]=x[0]
if n >= 2:
    s[1]=x[0]+x[1]
if n > 2:
    s[2]=max(s[1],max(x[1]+x[2],x[0]+x[2]))
for i in range(3,n):
    s[i]=max(max(s[i-1],s[i-2]+x[i]),x[i]+x[i-1]+s[i-3])
return s[n-1]
'''),
    'check if the given string starts with a substring using regex': ('unescaped_literal_prefix', 2, 'import re', 'text,sub', r'''
if sub in text:
    pattern = '\A' + sub
    match = re.search(pattern,text)
    if match:
        return 'string starts with the given substring'
    else:
        return 'string doesnt start with the given substring'
else:
    return 'entered string isnt a substring'
'''),
    'shift first element to the end of given list': ('duplicate_first_element', 1, '', 'seq', '''
a=[seq[0] for i in range(seq.count(seq[0]))]
b=[i for i in seq if i != seq[0]]
b.extend(a)
return b
'''),
    'find the minimun number of subsets with distinct elements': ('leading_equal_run_only', 2, '', 'xs,n', '''
out=0
xs.sort()
for i in range(0,n):
    count=1
    for i in range(n-1):
        if xs[i] == xs[i+1]:
            count+=1
        else:
            break
    out=max(out,count)
return out
'''),
    'find maximum run of uppercase characters in the given string': ('overwrite_maximum_run', 1, '', 's', '''
count=0
out=0
for i in range(0,len(s)):
    if s[i].isupper():
        count+=1
    else:
        out=count
        count=0
if s[len(s)-1].isupper():
    out=count
return out
'''),
    'find the difference between highest and least frequencies in a given array': ('omits_last_frequency', 2, '', 'xs,n', '''
xs.sort()
count=0
hi=0
lo=n
for i in range(0,n-1):
    if xs[i] == xs[i+1]:
        count+=1
        continue
    else:
        hi=max(hi,count)
        lo=min(lo,count)
        count=0
return hi-lo
'''),
    'check if the triangle is valid or not': ('admits_zero_angle', 3, '', 'a,b,c', '''
total=a+b+c
if total == 180:
    return True
else:
    return False
'''),
    'find the type of triangle from the given sides': ('first_side_right_angle', 3, '', 'a,b,c', '''
x=pow(a,2)
y=pow(b,2)
z=pow(c,2)
if x == x+y or y == x+z or z == x+y:
    return 'Right-angled Triangle'
elif x > z+y or y > x+z or z > x+y:
    return 'Obtuse-angled Triangle'
else:
    return 'Acute-angled Triangle'
'''),
    'check if a triangle of positive area is possible with the given angles': ('admits_negative_angle', 3, '', 'a,b,c', '''
if a != 0 and b != 0 and c != 0 and a+b+c == 180:
    if a+b >= c or b+c >= a or a+c >= b:
        return True
    else:
        return False
else:
    return False
'''),
    'remove leading zeroes from an ip address': ('lost_ip_octet', 1, 'import re', 'ip', r'''
out = re.sub(r'\.[0]*', '.', ip)
return out
'''),
    'calculate the sum of all digits of the base to the specified power': ('sign_is_not_digit', 2, '', 'a,b', '''
return sum([int(c) for c in str(pow(a,b))])
'''),
    'sort a list of elements using radix sort': ('missing_last_radix_place', 1, '', 'xs', '''
radix=10
place=1
largest=max(xs)
while place < largest:
    buckets=[list() for _ in range(radix)]
    for i in xs:
        tmp=int((i/place)%radix)
        buckets[tmp].append(i)
    a=0
    for b in range(radix):
        bucket=buckets[b]
        for i in bucket:
            xs[a]=i
            a+=1
    place*=radix
return xs
'''),
    'replace whitespaces with an underscore and vice versa in a given string by using regex': (
        'unreachable_reverse_replacement', 1, "import re\ntext = 'Python Exercises'", 's', '''
s=s.replace(' ','_')
return s
s=s.replace('_',' ')
return s
'''),
}
_CASES = {prompt:(name,arity,_body(module),shape(args,body)) for prompt,(name,arity,module,args,body) in _CASES.items()}


def full_contradiction(document):
    return mbpp_contradiction(document) or _additional_contradiction(document)


def _additional_contradiction(document):
    user, response = (m['content'] for m in document['messages'])
    text, marker, fixture = user.partition(_MARKER)
    if (not marker or not (q:=re.fullmatch(r'Write a (?:python )?function to (.+)\.',text,re.I))
            or (case:=_CASES.get(q[1].lower())) is None or (src:=re.fullmatch(_FENCE,response,re.S)) is None):
        return None
    name,arity,module,expected=case
    try:
        ref = _single_function(ast.parse(src[1]),module=module)
        outer = ast.parse(fixture).body
        if (not ref or len(ref[1]) != arity or len(outer)!=1 or not isinstance(outer[0],ast.Assert)
                or not isinstance(test:=outer[0].test,ast.Compare) or len(test.ops)!=1 or not isinstance(test.ops[0],ast.Eq)
                or not isinstance(call:=test.left,ast.Call) or not isinstance(call.func,ast.Name)
                or call.func.id!=ref[0].name or call.keywords or len(call.args)!=arity):
            return None
        if signature(ref[0]) == expected:
            return name
    except (SyntaxError,ValueError,RecursionError):
        return None
    return None


def keep_reference(document,record):
    return keep_mbpp(document,record) and _additional_contradiction(document) is None
