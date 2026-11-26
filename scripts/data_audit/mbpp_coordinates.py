"""Prove the reverse conversion in narrowly specified MBPP coordinate tasks."""

import ast


_DIVIDER = "\nYour code should pass this test:\n"
_POLAR_TO_RECTANGULAR = "write a function to convert polar coordinates to rectangular coordinates."


def has_coordinate_defect(prompt, response):
    """Reject only a reference returning polar coordinates of its two inputs."""
    prose, marker, assertion = prompt.partition(_DIVIDER)
    if not (prose.casefold() == _POLAR_TO_RECTANGULAR and marker and response.startswith("```python\n")
            and response.endswith("\n```")):
        return False
    try:
        fixture = ast.parse(assertion).body
        reference = ast.parse(response[len("```python\n"):-len("\n```")]).body
    except (ValueError, SyntaxError, RecursionError):
        return False
    match fixture, reference:
        case ([ast.Assert(test=ast.Compare(left=ast.Call(func=ast.Name(id=entry), args=[ast.Constant(), ast.Constant()],
                                                        keywords=[]), ops=[ast.Eq()]))],
              [ast.Import(names=[ast.alias(name="cmath", asname=None)]),
               ast.FunctionDef(name=name, args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=r, annotation=None),
                       ast.arg(arg=theta, annotation=None)], kwonlyargs=[], defaults=[], vararg=None, kwarg=None),
                       decorator_list=[], returns=None, body=body)]) if entry == name:
            pass
        case _:
            return False
    reserved = {"cmath", "complex", name}
    if name in {"cmath", "complex"} or reserved.intersection((r, theta)) or r == theta:
        return False

    # Leaves are dataflow tags, not evaluated values. Unknown expressions abort the proof.
    values = {r: "radius", theta: "angle"}

    def origin(expr):
        match expr:
            case ast.Name(id=identifier):
                return values.get(identifier)
            case ast.Constant(value=value) if type(value) in (int, float, complex):
                return "constant"
            case ast.Attribute(value=ast.Name(id="cmath"), attr="pi"):
                return "constant"
            case ast.Call(func=ast.Name(id="complex"), args=[x, y], keywords=[]):
                if (origin(x), origin(y)) == ("radius", "angle"):
                    return "cartesian_input"
            case ast.Call(func=ast.Attribute(value=ast.Name(id="cmath"), attr="polar"), args=[z], keywords=[]):
                if origin(z) == "cartesian_input":
                    return "reversed"
            case ast.Call(func=ast.Attribute(value=ast.Name(id="cmath"), attr="rect"), args=[x, y], keywords=[]):
                if origin(x) == origin(y) == "constant":
                    return "constant"
        return None

    try:
        for stmt in body[:-1]:
            match stmt:
                case ast.Assign(targets=[ast.Name(id=local)], value=expr) if local not in reserved:
                    if (tag := origin(expr)) is None:
                        return False
                    values[local] = tag
                case _:
                    return False
        if not isinstance(body[-1], ast.Return):
            return False
        result = body[-1].value
        if not isinstance(result, ast.Tuple):
            return origin(result) == "reversed"
        tags = tuple(map(origin, result.elts))
        # A polar pair, alone or bundled only with constants, never supplies rectangular coordinates.
        return "reversed" in tags and all(tag in {"reversed", "constant"} for tag in tags)
    except RecursionError:
        return False
