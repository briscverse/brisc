"""
A pure-Python implementation of R formulas: parses one-sided formulas and
expands them into design matrices, matching R's `model.matrix()`.
"""
from __future__ import annotations
import inspect
import math
import numpy as np
import polars as pl
import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Any, Callable
from .utils import import_cython, plural, INTEGER_DTYPES
import_cython({'limma_voom': 'qr'})


# Abstract syntax tree nodes. Like in R, operators are represented as calls to
# functions named after them, e.g. `a + b` is a call to `+` with two arguments.
# Parentheses are also a function, `(`.

@dataclass(frozen=True)
class Name:
    name: str


@dataclass(frozen=True)
class Constant:
    value: float | int | bool | str | None


@dataclass(frozen=True)
class Call:
    function: str
    arguments: tuple[tuple[str | None, Name | Constant | Call], ...]
    package: str | None = None


Node = Name | Constant | Call


# R values. Numeric, Boolean and string vectors are represented as 1D NumPy
# arrays; scalars are vectors of length 1, like in R. String vectors have the
# object data type.

@dataclass
class Factor:
    codes: np.ndarray
    levels: list[str]
    ordered: bool = False
    contrasts: Matrix | None = None
    how_many: np.ndarray | None = None  # `how.many` in `C()`


@dataclass
class Matrix:
    values: np.ndarray
    names: list[str] | None = None


@dataclass
class DesignMatrix:
    values: np.ndarray  # column-major, i.e. `values[j]` is the `j`th column
    columns: list[str]
    assign: list[int]  # the 1-based index of each column's term; 0 = intercept
    term_variables: list[list[str]]  # the columns of `obs` used by each term


CONTRASTS = 'contr.treatment', 'contr.sum', 'contr.helmert', 'contr.poly', \
    'contr.SAS'

# What to do instead of using an unsupported feature
_SUGGESTION = (
    'instead, compute it in Python, add it to obs with '
    'Pseudobulk.with_columns_obs(), and reference the new column in the '
    'formula')

_TOKEN_PATTERN = r'''
    (?P<space>\s+|\#[^\n]*) |
    (?P<number>(?:0[xX][\da-fA-F]+|
                  (?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[Li]?) |
    (?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*') |
    (?P<backtick>`(?:[^`\\]|\\.)+`) |
    (?P<name>(?:[^\W\d_]|\.(?!\d))[\w.]*) |
    (?P<operator>%[^%\n]*%|:::|::|:=|<<-|->>|<-|->|\|>|<=|>=|==|!=|&&|\|\||
                 \*\*|[-~+*/^:<>=!&|(),?\\\[\]{}$@;])
    '''

_ESCAPES = {'n': '\n', 't': '\t', 'r': '\r', '0': '\0', 'a': '\a', 'b': '\b',
            'f': '\f', 'v': '\v'}

_RESERVED_WORDS = {
    'if', 'else', 'repeat', 'while', 'function', 'for', 'next', 'break',
    'in', 'TRUE', 'FALSE', 'NULL', 'Inf', 'NaN', 'NA', 'NA_integer_',
    'NA_real_', 'NA_character_'}

# Binary operators' precedence, from the "Operator Syntax and Precedence" page
# of the R manual
_PRECEDENCE = {
    '|': 1, '||': 1, '&': 2, '&&': 2, '==': 4, '!=': 4, '<': 4, '>': 4,
    '<=': 4, '>=': 4, '+': 5, '-': 5, '*': 6, '/': 6, ':': 8, '^': 10}
_NOT_PRECEDENCE = 3
_INFIX_PRECEDENCE = 7
_UNARY_PRECEDENCE = 9

_UNSUPPORTED_OPERATORS = {
    ':::': 'accessing internal package functions with `:::`',
    '<-': 'assignment (`<-`)', '<<-': 'assignment (`<<-`)',
    '->': 'assignment (`->`)', '->>': 'assignment (`->>`)',
    ':=': 'assignment (`:=`)', '|>': 'the pipe operator (`|>`)',
    '\\': 'defining functions (`\\(x)`)', '[': 'indexing with `[`',
    '$': 'indexing with `$`', '@': 'accessing slots with `@`',
    '{': 'the code block operator (`{`)',
    ';': 'the statement separator (`;`)',
    '?': 'the help operator (`?`)'}

_UNSUPPORTED_WORDS = {
    'if': '`if`', 'else': '`else`', 'for': '`for`', 'while': '`while`',
    'repeat': '`repeat`', 'function': 'defining functions',
    'next': '`next`', 'break': '`break`', 'in': '`in`'}


class _Parser:
    """
    A recursive-descent parser for R expressions.
    """
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = []
        self.index = 0
        position = 0
        pattern = re.compile(_TOKEN_PATTERN, re.VERBOSE | re.DOTALL)
        while position < len(text):
            match = pattern.match(text, position)
            if match is None:
                character = text[position]
                if character in '"\'`':
                    self.error(f'unterminated {character}', position)
                self.error(f'unexpected character {character!r}', position)
            if match.lastgroup != 'space':
                self.tokens.append((match.lastgroup, match.group(), position))
            position = match.end()
        self.tokens.append(('end', '', len(text)))

    def error(self, message: str, position: int | None = None) -> None:
        if position is None:
            position = self.tokens[self.index][2]
        error_message = \
            f'{message} at position {position + 1} of {self.text!r}'
        raise ValueError(error_message)

    def next_is(self, operator: str) -> bool:
        return self.tokens[self.index][:2] == ('operator', operator)

    def expect(self, operator: str) -> None:
        if not self.next_is(operator):
            kind, token, _ = self.tokens[self.index]
            found = 'the end' if kind == 'end' else f'`{token}`'
            self.error(f'expected `{operator}` but found {found}')
        self.index += 1

    def parse(self) -> Node:
        node = self.parse_expression(0)
        kind, token, _ = self.tokens[self.index]
        if kind != 'end':
            if token == '~':
                self.error('two-sided and nested formulas are not supported: '
                           'unexpected `~`')
            self.error(f'unexpected `{token}`')
        return node

    def parse_expression(self, minimum_precedence: int) -> Node:
        kind, token, _ = self.tokens[self.index]
        if kind == 'operator' and token in ('+', '-', '!'):
            self.index += 1
            operand = self.parse_expression(
                _NOT_PRECEDENCE if token == '!' else _UNARY_PRECEDENCE)
            left = Call(token, ((None, operand),))
        else:
            left = self.parse_operand()
        while True:
            kind, token, _ = self.tokens[self.index]
            if kind != 'operator':
                return left
            if token in _UNSUPPORTED_OPERATORS:
                self.error(f'{_UNSUPPORTED_OPERATORS[token]} is not supported '
                           f'in formulas; {_SUGGESTION}. Found')
            operator = '^' if token == '**' else token
            precedence = _INFIX_PRECEDENCE if operator[0] == '%' else \
                _PRECEDENCE.get(operator, -1)
            if precedence < minimum_precedence:
                return left
            if operator in ('&&', '||'):
                self.error(f'`{operator}` only works on single values, not '
                           f'columns; use `{operator[0]}` instead of '
                           f'`{operator}`')
            if operator[0] == '%' and operator not in ('%in%', '%%', '%/%'):
                self.error(f'the operator `{operator}` is not supported in '
                           f'formulas; {_SUGGESTION}. Found')
            self.index += 1
            # `^` is right-associative, and a unary minus can follow it. The
            # comparison operators are non-associative.
            right = self.parse_expression(
                _UNARY_PRECEDENCE if operator == '^' else precedence + 1)
            left = Call(operator, ((None, left), (None, right)))
            if precedence == 4 and _PRECEDENCE.get(
                    self.tokens[self.index][1]) == 4:
                self.error('comparisons cannot be chained; use `&` instead')

    def parse_operand(self) -> Node:
        kind, token, position = self.tokens[self.index]
        self.index += 1
        if kind == 'number':
            if token[-1] == 'i' or token[:2] in ('0x', '0X'):
                self.error(f'the number `{token}` is not supported in '
                           f'formulas; use a decimal number', position)
            if token[-1] == 'L':
                value = float(token[:-1])
                return Constant(int(value) if value.is_integer() else value)
            return Constant(float(token))
        if kind == 'string':
            return Constant(self.unescape(token))
        if kind == 'operator' and token == '(':
            node = self.parse_expression(0)
            self.expect(')')
            return Call('(', ((None, node),))
        if kind not in ('name', 'backtick'):
            self.index -= 1
            if kind == 'end':
                self.error('unexpected end of formula')
            if token in _UNSUPPORTED_OPERATORS:
                self.error(f'{_UNSUPPORTED_OPERATORS[token]} is not supported '
                           f'in formulas; {_SUGGESTION}. Found')
            if token == '~':
                self.error('two-sided and nested formulas are not supported: '
                           'unexpected `~`')
            self.error(f'unexpected `{token}`')
        name = token
        if kind == 'backtick':
            name = self.unescape(token)
        elif name in _UNSUPPORTED_WORDS:
            self.error(f'{_UNSUPPORTED_WORDS[name]} is not supported in '
                       f'formulas; {_SUGGESTION}. Found', position)
        package = None
        if self.next_is('::') or self.next_is(':::'):
            if self.next_is(':::') or name not in ('base', 'stats', 'splines'):
                operator = self.tokens[self.index][1]
                function = self.tokens[self.index + 1][1]
                self.error(
                    f'`{name}{operator}{function}` is not supported in '
                    f'formulas, since formulas are evaluated without R and '
                    f'only certain functions from the base, stats and '
                    f'splines packages are available; {_SUGGESTION}. Found',
                    position)
            self.index += 1
            package = name
            kind, name, position = self.tokens[self.index]
            if kind != 'name':
                self.error(f'expected a function name after `{package}::`')
            self.index += 1
        if self.next_is('('):
            self.index += 1
            arguments = []
            if not self.next_is(')'):
                while True:
                    argument_name = None
                    if self.tokens[self.index + 1][1] == '=' and \
                            self.tokens[self.index][0] in (
                            'name', 'backtick', 'string'):
                        argument_name = self.tokens[self.index][1]
                        if argument_name[0] in '`"\'':
                            argument_name = self.unescape(argument_name)
                        self.index += 2
                    if self.next_is(',') or self.next_is(')'):
                        self.error(f'empty argument to `{name}()`')
                    arguments.append(
                        (argument_name, self.parse_expression(0)))
                    if not self.next_is(','):
                        break
                    self.index += 1
            self.expect(')')
            if name != 'offset' and name not in _FUNCTIONS:
                self.error(f'the function `{name}()` is not supported in '
                           f'formulas; {_SUGGESTION}. Found', position)
            return Call(name, tuple(arguments), package)
        if package is not None:
            if name not in CONTRASTS:
                self.error(f'`{package}::{name}` must be called as a function',
                           position)
            return Name(name)
        if kind != 'backtick':
            if name in ('TRUE', 'FALSE'):
                return Constant(name == 'TRUE')
            if name == 'NULL':
                return Constant(None)
            if name == 'Inf':
                return Constant(math.inf)
            if name in _RESERVED_WORDS:
                self.error(f'missing values (`{name}`) are not supported in '
                           f'formulas', position)
            if name == '.':
                self.error('`.` (all columns) is not supported in formulas; '
                           'list the columns explicitly. Found', position)
        return Name(name)

    @staticmethod
    def unescape(token: str) -> str:
        return re.sub(r'\\(.)',
                      lambda match: _ESCAPES.get(match[1], match[1]),
                      token[1:-1], flags=re.DOTALL)


# Cached since the same formula is usually used for every cell type
@lru_cache
def parse_formula(formula: str) -> Node:
    """
    Parse a one-sided R formula.

    Args:
        formula: the formula, starting with a tilde (`~`)

    Returns:
        The abstract syntax tree of the formula's right-hand side. Raises a
        `ValueError` if the formula is invalid or uses unsupported features.
    """
    # Blank out the tilde instead of removing it, so that the positions in
    # error messages are correct
    parser = _Parser(formula)
    parser.expect('~')
    return parser.parse()


def _format_number(value: float | int | bool) -> str:
    """
    Convert a number to a string like R's `as.character()`: with up to 15
    significant digits, and in whichever of fixed or scientific notation is
    shorter.
    """
    if isinstance(value, (bool, np.bool_)):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value, (int, np.integer)):
        return str(value)
    if not math.isfinite(value):
        return 'NaN' if math.isnan(value) else 'Inf' if value > 0 else '-Inf'
    if value == 0:
        return '0'
    mantissa, exponent = f'{value:.14e}'.split('e')
    mantissa = mantissa.rstrip('0').rstrip('.')
    scientific = f'{mantissa}e{exponent}'
    num_digits = len(mantissa.lstrip('-').replace('.', ''))
    fixed = f'{value:.{max(num_digits - 1 - int(exponent), 0)}f}'
    return fixed if len(fixed) <= len(scientific) else scientific


def _deparse_name(name: str) -> str:
    """
    Quote a name with backticks if it's not a syntactically valid R name.
    """
    if re.fullmatch(r'(?:[^\W\d_]|\.(?!\d))[\w.]*', name) and \
            name not in _RESERVED_WORDS:
        return name
    escaped = name.replace('\\', '\\\\').replace('`', '\\`')
    return f'`{escaped}`'


def deparse(node: Node) -> str:
    """
    Convert an abstract syntax tree back to a string, like R's `deparse()`.
    R uses these strings to name the columns of the design matrix.
    """
    if isinstance(node, Name):
        return _deparse_name(node.name)
    if isinstance(node, Constant):
        if node.value is None:
            return 'NULL'
        if isinstance(node.value, str):
            escaped = node.value.replace('\\', '\\\\').replace('"', '\\"')
            for character, escape in _ESCAPES.items():
                escaped = escaped.replace(escape, f'\\{character}')
            return f'"{escaped}"'
        return _format_number(node.value)
    arguments = [deparse(argument) if name is None else
                 f'{_deparse_name(name)} = {deparse(argument)}'
                 for name, argument in node.arguments]
    if node.function == '(':
        return f'({arguments[0]})'
    if not (node.function[0].isalpha() or node.function[0] == '.'):
        if len(arguments) == 1:
            return f'{node.function}{arguments[0]}'
        space = '' if node.function in ('/', '^', ':', '%%', '%/%') else ' '
        return f'{arguments[0]}{space}{node.function}{space}{arguments[1]}'
    package = '' if node.package is None else f'{node.package}::'
    return f'{package}{node.function}({", ".join(arguments)})'


def get_variables(node: Node, columns: list[str]) -> list[str]:
    """
    Get the unique variables in an abstract syntax tree.

    Args:
        node: the abstract syntax tree
        columns: the columns of `obs`; needed because built-in R constants like
                 `pi` and `T` are variables only if they're columns of `obs`

    Returns:
        A list of the unique variables, in order of first appearance.
    """
    if isinstance(node, Constant):
        return []
    if isinstance(node, Name):
        return [] if node.name not in columns and (
            node.name in _CONSTANTS or node.name in CONTRASTS) else [node.name]
    variables = {}
    for index, (name, argument) in enumerate(node.arguments):
        # In `C(x, sum)`, `sum` always means `contr.sum`, not a column
        if node.function == 'C' and isinstance(argument, Name) and \
                (name == 'contr' or name is None and index == 1) and \
                argument.name in _CONTRAST_ABBREVIATIONS:
            continue
        variables |= dict.fromkeys(get_variables(argument, columns))
    return list(variables)


def _expand_terms(formula: Node) -> tuple[bool, dict[str, Node], list[int]]:
    """
    Expand a formula into its component terms, like R's `terms.formula()`.

    Args:
        formula: the formula's abstract syntax tree

    Returns:
        A tuple of whether the formula has an intercept, a dictionary mapping
        each variable's label to its abstract syntax tree, and a list of terms.
        Here, a "variable" can be a function call like `log(x)`. Each term is
        an integer where bit `i` is set if the term includes variable `i`.
    """
    variables = {}
    intercept = True

    def expand(node: Node, add: bool) -> list[int]:
        # Get `node`'s terms, updating `intercept` if it contains 0s or 1s.
        # `add` is whether the terms are being added rather than subtracted.
        nonlocal intercept
        if isinstance(node, Constant):
            if node.value is None:
                return []
            if type(node.value) in (int, float) and node.value in (0, 1):
                intercept = add == (node.value == 1)
                return []
            error_message = (
                f'{deparse(node)!r} is not a valid term; the only constants '
                f'allowed as terms are 1 (to include an intercept) and 0 (to '
                f'exclude it). To do arithmetic on a column, use I(), e.g. '
                f'I(age / 10)')
            raise ValueError(error_message)
        function = node.function if isinstance(node, Call) else None
        if function == '(':
            return expand(node.arguments[0][1], add)
        if function in ('+', '-') and len(node.arguments) == 1:
            terms = expand(node.arguments[0][1], add == (function == '+'))
            return terms if function == '+' else []
        if function == '^':
            left, power = (argument for _, argument in node.arguments)
            if not (isinstance(power, Constant) and
                    type(power.value) in (int, float) and
                    power.value >= 1 and float(power.value).is_integer()):
                error_message = (
                    f'invalid power in {deparse(node)!r}; outside of I(), '
                    f'`^` means "interactions up to this order" and the '
                    f'power must be a positive integer. To raise a column to '
                    f'a power, use I(), e.g. I(age^2)')
                raise ValueError(error_message)
            terms = base = expand(left, add)
            for _ in range(int(power.value) - 1):
                expanded = _unique(
                    [a | b for a in terms for b in base])
                if len(expanded) == len(terms):
                    break
                terms = expanded
            return terms
        if function in ('+', '-', '*', '/', ':', '%in%'):
            left = expand(node.arguments[0][1], add)
            right = expand(node.arguments[1][1], add == (function != '-'))
            if function == '+':
                return _unique(left + right)
            if function == '-':
                return [term for term in left if term not in right]
            if function == '/':
                # Nest within all of the variables on the left-hand side
                all_left = 0
                for term in left:
                    all_left |= term
                return _unique(left + [all_left | term for term in right])
            interactions = [a | b for a in left for b in right]
            return _unique(left + right + interactions
                           if function == '*' else interactions)
        if function == 'offset':
            error_message = (
                f'{deparse(node)!r} is not supported, since limma does not '
                f'support offsets')
            raise ValueError(error_message)
        if function == '|' and isinstance(node.arguments[0][1], Constant):
            error_message = (
                f'{deparse(node)!r} looks like a random effect, but '
                f'limma-voom only supports fixed effects')
            raise ValueError(error_message)
        label = deparse(node)
        if label not in variables:
            variables[label] = node
        return [1 << list(variables).index(label)]

    terms = expand(formula, True)

    # Sort terms by the number of variables they contain
    return intercept, variables, sorted(terms, key=int.bit_count)


def _unique(values: list) -> list:
    return list(dict.fromkeys(values))


def _to_strings(value: np.ndarray | Factor) -> np.ndarray:
    """
    Convert a value to strings, like R's `as.character()`.
    """
    if isinstance(value, Factor):
        return np.array(value.levels, dtype=object)[value.codes]
    if value.dtype == object:
        return value
    return np.array([_format_number(element) for element in value.tolist()],
                    dtype=object)


def _to_numeric(value: Any, function: str) -> np.ndarray:
    """
    Check that a function argument is numeric; convert Booleans to integers.
    """
    if isinstance(value, np.ndarray) and value.dtype != object:
        return value.astype(np.int64) if value.dtype == bool else value
    if isinstance(value, Factor):
        error_message = (
            f'{function} requires a numeric argument, but got a categorical '
            f'or ordinal column')
    elif isinstance(value, Matrix):
        error_message = \
            f'{function} requires a numeric vector, but got a matrix'
    elif value is None:
        error_message = f'{function} requires a numeric argument, but got NULL'
    else:
        error_message = f'{function} requires a numeric argument, but got text'
    raise TypeError(error_message)


def _to_float(value: Any, function: str) -> np.ndarray:
    return _to_numeric(value, function).astype(np.float64)


def _to_scalar(value: Any, name: str, kind: type | tuple[type, ...]) -> Any:
    """
    Check that a function argument is a single value of a certain type, then
    convert it to a Python scalar.
    """
    description = {bool: 'TRUE or FALSE', str: 'a single string',
                   int: 'a single integer', float: 'a single number'}[kind]
    if isinstance(value, np.ndarray) and len(value) == 1:
        value = value.item()
        if kind is int and isinstance(value, float) and value.is_integer():
            value = int(value)
        elif kind is float and type(value) is int:
            value = float(value)
    if type(value) is not kind:
        error_message = f'{name} must be {description}'
        raise TypeError(error_message)
    return value


def _broadcast(*values: np.ndarray) -> list[np.ndarray]:
    """
    Recycle length-1 vectors to the length of the others.
    """
    lengths = {len(value) for value in values} - {1}
    if len(lengths) > 1:
        error_message = (
            f'cannot combine vectors with different lengths '
            f'({" and ".join(map(str, sorted(lengths)))})')
        raise ValueError(error_message)
    length = lengths.pop() if lengths else 1
    return [np.broadcast_to(value, length) for value in values]


def _dot(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    # `matrix @ vector` without BLAS, whose results can depend on alignment
    result = np.zeros(len(matrix))
    for column, element in zip(matrix.T, vector):
        result += column * element
    return result


def _qr(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    # Get the full `Q`, `R`, and the rank
    num_rows, num_columns = matrix.shape
    Q = np.empty((num_rows, num_rows))
    R = np.empty((num_columns, num_columns))
    rank = qr(np.ascontiguousarray(matrix.T, dtype=np.float64), Q, R)
    return Q.T, R.T, rank


def _orthogonal_polynomials(x: np.ndarray, degree: int) -> np.ndarray:
    # Orthogonal polynomials of degree 1 through `degree`, evaluated at `x`
    x = x - _mean(x)
    matrix = np.stack([x ** power for power in range(degree + 1)], axis=1)
    Q = np.empty((degree + 1, len(x)))
    R = np.empty((degree + 1, degree + 1))
    rank = qr(np.ascontiguousarray(matrix.T), Q, R)
    if rank <= degree:
        error_message = 'degree must be less than the number of unique values'
        raise ValueError(error_message)
    return (Q * np.sign(np.diag(R))[:, None])[1:].T


# Functions that can be used in formulas, evaluated on already-evaluated
# arguments. Parameter names and defaults are the same as in R, but with `_`
# instead of `.`.

def _abs(x):
    return np.abs(_to_numeric(x, 'abs()'))


def _as_factor(x):
    return x if isinstance(x, Factor) else _factor(x)


def _as_character(x):
    return _to_strings(_to_vector(x, 'as.character()'))


def _as_integer(x):
    return np.trunc(_as_numeric(x)).astype(np.int64)


def _as_logical(x):
    if isinstance(x, Factor) or x.dtype == object:
        mapping = {'TRUE': True, 'T': True, 'True': True, 'true': True,
                   'FALSE': False, 'F': False, 'False': False, 'false': False}
        strings = _to_strings(x)
        invalid = next((string for string in strings
                        if string not in mapping), None)
        if invalid is not None:
            error_message = f'as.logical() cannot convert {invalid!r}'
            raise ValueError(error_message)
        return np.array([mapping[string] for string in strings])
    return x != 0


def _as_numeric(x):
    x = _to_vector(x, 'as.numeric()')
    if isinstance(x, Factor):
        return x.codes.astype(np.int64) + 1
    if x.dtype == object:
        try:
            return x.astype(np.float64)
        except ValueError as e:
            error_message = 'as.numeric() cannot convert text to numbers'
            raise ValueError(error_message) from e
    return x.astype(np.float64)


def _as_ordered(x):
    return x if isinstance(x, Factor) and x.ordered else \
        _factor(x, ordered=np.array([True]))


def _atan2(y, x):
    return np.arctan2(*_broadcast(_to_float(y, 'atan2()'),
                                  _to_float(x, 'atan2()')))


def _bspline_basis(x: np.ndarray,
                   knots: np.ndarray,
                   degree: int,
                   derivative: int = 0) -> np.ndarray:
    # A vectorized port of `splines::splineDesign()`. `knots` must be sorted
    # and include the boundary knots, each repeated `degree + 1` times.
    num_bases = len(knots) - degree - 1
    interval = np.clip(np.searchsorted(knots, x, side='right') - 1, degree,
                       num_bases - 1)
    basis = np.zeros((len(x), len(knots) - 1))
    basis[np.arange(len(x)), interval] = 1
    for order in range(1, degree + 1):
        previous = basis
        basis = np.zeros((len(x), len(knots) - 1 - order))
        for i in range(basis.shape[1]):
            for j, sign in (i, 1), (i + 1, -1):
                width = knots[j + order] - knots[j]
                if width > 0:
                    if order > degree - derivative:
                        basis[:, i] += \
                            sign * order / width * previous[:, j]
                    else:
                        weight = (x - knots[j]) / width
                        basis[:, i] += previous[:, j] * (
                            weight if sign == 1 else 1 - weight)
    return basis


def _spline_knots(x: np.ndarray,
                  num_knots: int | None,
                  knots: np.ndarray | None,
                  boundary_knots: np.ndarray | None,
                  function: str) -> tuple[np.ndarray, np.ndarray]:
    # Get the interior and boundary knots for `bs()` and `ns()`
    if boundary_knots is None:
        boundary_knots = np.array([x.min(), x.max()])
    else:
        boundary_knots = \
            np.sort(_to_float(boundary_knots, f'{function}: Boundary.knots'))
        if len(boundary_knots) != 2:
            error_message = f'{function}: Boundary.knots must have length 2'
            raise ValueError(error_message)
    low, high = boundary_knots
    if low == high:
        error_message = \
            f'{function} requires a column with at least two unique values'
        raise ValueError(error_message)
    if knots is not None:
        return np.sort(_to_float(knots, f'{function}: knots')), boundary_knots
    if num_knots is None:
        return np.array([]), boundary_knots
    if num_knots < 0:
        error_message = f'{function}: df is too small'
        raise ValueError(error_message)
    knots = _quantile(x[(x >= low) & (x <= high)],
                      np.arange(1, num_knots + 1) / (num_knots + 1))
    # Move interior knots that match the boundary knots inside the boundary
    interior = knots[(knots > low) & (knots < high)]
    if num_knots > 0 and len(interior) == 0:
        error_message = \
            f"{function}: all interior knots match the column's min or max"
        raise ValueError(error_message)
    if len(interior) < len(knots):
        knots = np.where(knots == low, low + (interior.min() - low) / 8, knots)
        interior = knots[knots < high]
        knots = np.where(knots == high, high - (high - interior.max()) / 8,
                         knots)
    return knots, boundary_knots


def _bs(x, df=None, knots=None, degree=np.array([3]),
        intercept=np.array([False]), Boundary_knots=None):
    x = _to_float(x, 'bs()')
    degree = _to_scalar(degree, 'bs(): degree', int)
    intercept = _to_scalar(intercept, 'bs(): intercept', bool)
    if degree < 1:
        error_message = 'bs(): degree must be at least 1'
        raise ValueError(error_message)
    num_knots = None if df is None else \
        _to_scalar(df, 'bs(): df', int) - degree - intercept
    interior, (low, high) = \
        _spline_knots(x, num_knots, knots, Boundary_knots, 'bs()')
    knots = np.sort(np.concatenate([
        np.repeat([low, high], degree + 1), interior]))
    basis = _bspline_basis(x, knots, degree)
    # Beyond the boundary knots, use a Taylor expansion around a point slightly
    # inside them
    for outside, boundary, neighbor in (
            (x < low, low, knots[degree + 1]),
            (x > high, high, knots[-degree - 2])):
        if outside.any():
            pivot = 0.75 * boundary + 0.25 * neighbor
            basis[outside] = sum(
                (x[outside, None] - pivot) ** order / math.factorial(order) *
                _bspline_basis(np.array([pivot]), knots, degree, order)
                for order in range(degree + 1))
    return Matrix(basis if intercept else basis[:, 1:])


def _c(*args):
    if any(isinstance(arg, Matrix) for arg in args):
        error_message = 'c() is not supported on matrices'
        raise TypeError(error_message)
    args = [arg for arg in args if arg is not None]
    if any(isinstance(arg, Factor) or arg.dtype == object for arg in args):
        args = [_to_strings(arg) for arg in args]
    return np.concatenate(args) if args else None


def _C(object_, contr=None, how_many=None, **kwargs):
    factor = _as_factor(object_)
    num_levels = len(factor.levels)
    if num_levels < 2:
        error_message = 'C() requires a factor with at least two levels'
        raise ValueError(error_message)
    if contr is None:
        # Use the default contrasts, once we know what they are
        return Factor(factor.codes, factor.levels, factor.ordered,
                      how_many=how_many)
    how_many = num_levels - 1 if how_many is None else \
        _to_scalar(how_many, 'C(): how.many', int)
    if not 1 <= how_many <= num_levels:
        error_message = \
            'C(): how.many must be between 1 and the number of levels'
        raise ValueError(error_message)
    if isinstance(contr, np.ndarray) and contr.dtype == object:
        name = _to_scalar(contr, 'C(): contr', str)
        name = _CONTRAST_ABBREVIATIONS.get(name, name)
        if name not in CONTRASTS:
            error_message = \
                f'C(): contr must be one of {", ".join(CONTRASTS)}'
            raise ValueError(error_message)
        contr = _call(name, [(None, np.array(factor.levels, dtype=object)),
                             *kwargs.items()])
    elif kwargs:
        error_message = f'C() got an unknown argument, {next(iter(kwargs))!r}'
        raise ValueError(error_message)
    if not isinstance(contr, Matrix):
        contr = Matrix(_to_float(contr, 'C(): contr')[:, None])
    num_columns = contr.values.shape[1]
    if len(contr.values) != num_levels:
        error_message = (
            f'C(): the contrast matrix has {len(contr.values)} rows, but the '
            f'factor has {num_levels} levels')
        raise ValueError(error_message)
    if num_columns < how_many:
        # Add extra columns that are orthogonal to the existing ones
        Q, _, rank = _qr(np.column_stack([np.ones(num_levels), contr.values]))
        if rank != num_columns + 1:
            error_message = 'C(): the contrast matrix is singular'
            raise ValueError(error_message)
        contr = Matrix(
            np.column_stack([contr.values, Q[:, num_columns + 1:]]),
            None if contr.names is None else
            contr.names + [''] * (how_many - num_columns))
    return Factor(factor.codes, factor.levels, factor.ordered,
                  Matrix(contr.values[:, :how_many],
                         None if contr.names is None else
                         contr.names[:how_many]))


def _cbind(names, *args):
    # `names` are the names of the arguments, if named or not function calls
    columns, column_names = [], []
    length = max(len(arg.values if isinstance(arg, Matrix) else arg)
                 for arg in args)
    for name, arg in zip(names, args):
        if isinstance(arg, Matrix):
            columns.extend(arg.values.T)
            column_names.extend(arg.names or [''] * arg.values.shape[1])
        else:
            columns.append(np.broadcast_to(_to_float(arg, 'cbind()'), length))
            column_names.append(name)
    return Matrix(np.stack(columns, axis=1),
                  column_names if any(column_names) else None)


def _get_levels(n, function: str) -> list[str]:
    # The contrast functions take either the levels or the number of levels
    if n.dtype != object and len(n) == 1:
        n = np.arange(1, _to_scalar(n, f'{function}: n', int) + 1)
    if len(n) < 2:
        error_message = f'{function} requires at least two levels'
        raise ValueError(error_message)
    return _to_strings(n).tolist()


def _contr_helmert(n):
    num_levels = len(_get_levels(n, 'contr.helmert()'))
    rows, columns = np.indices((num_levels, num_levels - 1))
    return Matrix(np.where(rows <= columns, -1.0,
                           np.where(rows == columns + 1, rows, 0)))


def _contr_poly(n, scores=None):
    num_levels = len(_get_levels(n, 'contr.poly()'))
    if num_levels > 95:
        error_message = 'contr.poly() supports at most 95 levels'
        raise ValueError(error_message)
    scores = np.arange(1.0, num_levels + 1) if scores is None else \
        _to_float(scores, 'contr.poly(): scores')
    if len(scores) != num_levels or len(np.unique(scores)) < num_levels:
        error_message = (
            f'contr.poly(): scores must have {num_levels} unique values, one '
            f'per level')
        raise ValueError(error_message)
    return Matrix(_orthogonal_polynomials(scores, num_levels - 1),
                  ['.L', '.Q', '.C', *(f'^{degree}' for degree in
                                       range(4, num_levels))][:num_levels - 1])


def _contr_SAS(n):
    levels = _get_levels(n, 'contr.SAS()')
    return _contr_treatment(np.array(levels, dtype=object),
                            np.array([len(levels)]))


def _contr_sum(n):
    num_levels = len(_get_levels(n, 'contr.sum()'))
    return Matrix(np.vstack([np.eye(num_levels - 1),
                             np.full(num_levels - 1, -1.0)]))


def _contr_treatment(n, base=np.array([1])):
    levels = _get_levels(n, 'contr.treatment()')
    base = _to_scalar(base, 'contr.treatment(): base', int)
    if not 1 <= base <= len(levels):
        error_message = (
            f'contr.treatment(): base must be between 1 and the number of '
            f'levels, {len(levels)}')
        raise ValueError(error_message)
    return Matrix(np.delete(np.eye(len(levels)), base - 1, axis=1),
                  levels[:base - 1] + levels[base:])


def _cut(x, breaks, labels=None, include_lowest=np.array([False]),
         right=np.array([True]), dig_lab=np.array([3]),
         ordered_result=np.array([False])):
    x = _to_float(x, 'cut()')
    breaks = _to_float(breaks, 'cut(): breaks')
    include_lowest = _to_scalar(include_lowest, 'cut(): include.lowest', bool)
    right = _to_scalar(right, 'cut(): right', bool)
    ordered = _to_scalar(ordered_result, 'cut(): ordered_result', bool)
    digits = _to_scalar(dig_lab, 'cut(): dig.lab', int)
    if len(breaks) == 1:
        num_intervals = int(breaks[0])
        if num_intervals < 2:
            error_message = 'cut(): the number of intervals must be at least 2'
            raise ValueError(error_message)
        low, high = x.min(), x.max()
        margin = (high - low or abs(low) or 1) / 1000
        if low == high:
            low -= margin
            high += margin
            margin = 0
        breaks = low + np.arange(num_intervals + 1) * \
            ((high - low) / num_intervals)
        breaks[0] = low - margin
        breaks[-1] = high + margin
    else:
        breaks = np.sort(breaks)
        num_intervals = len(breaks) - 1
    if len(np.unique(breaks)) < len(breaks):
        error_message = 'cut(): breaks must be unique'
        raise ValueError(error_message)
    codes = np.searchsorted(breaks, x, side='left' if right else 'right') - 1
    if include_lowest:
        if right:
            codes[x == breaks[0]] = 0
        else:
            codes[x == breaks[-1]] = num_intervals - 1
    if ((codes < 0) | (codes >= num_intervals)).any():
        error_message = (
            'cut(): some values are outside the range of breaks, which would '
            'give missing values; widen breaks or set include.lowest=TRUE')
        raise ValueError(error_message)
    if labels is None:
        for precision in range(digits, max(12, digits) + 1):
            strings = [f'{element + 0:.{precision}g}' for element in breaks]
            if all(a != b for a, b in zip(strings, strings[1:])):
                levels = [f'{"(" if right else "["}{a},{b}'
                          f'{"]" if right else ")"}'
                          for a, b in zip(strings, strings[1:])]
                if include_lowest and right:
                    levels[0] = f'[{levels[0][1:]}'
                elif include_lowest:
                    levels[-1] = f'{levels[-1][:-1]}]'
                break
        else:
            levels = [f'Range_{i + 1}' for i in range(num_intervals)]
    elif labels.dtype == bool and not labels.any():
        return codes + 1
    else:
        levels = _to_strings(labels).tolist()
        if len(levels) != num_intervals:
            error_message = (
                f'cut() has {num_intervals} intervals but {len(levels)} '
                f'labels')
            raise ValueError(error_message)
    return _merge_levels(codes, levels, ordered)


def _merge_levels(codes: np.ndarray,
                  levels: list[str],
                  ordered: bool) -> Factor:
    # Create a factor, merging levels with the same name
    unique_levels = _unique(levels)
    if len(unique_levels) < len(levels):
        codes = np.array([unique_levels.index(level)
                          for level in levels])[codes]
    return Factor(codes, unique_levels, ordered)


def _factor(x, levels=None, labels=None, ordered=None):
    x = _to_vector(x, 'factor()')
    ordered = isinstance(x, Factor) and x.ordered if ordered is None else \
        _to_scalar(ordered, 'factor(): ordered', bool)
    strings = _to_strings(x)
    if levels is not None:
        levels = _to_strings(_to_vector(levels, 'factor()')).tolist()
        if len(set(levels)) < len(levels):
            error_message = 'factor(): levels must be unique'
            raise ValueError(error_message)
        missing = next((string for string in strings if string not in levels),
                       None)
        if missing is not None:
            error_message = (
                f'factor(): the value {missing!r} is not in levels, which '
                f'would give missing values')
            raise ValueError(error_message)
    elif isinstance(x, Factor):
        # Drop unused levels
        used = set(strings)
        levels = [level for level in x.levels if level in used]
    else:
        levels = _unique(_to_strings(np.unique(x)).tolist())
    level_to_code = {level: code for code, level in enumerate(levels)}
    codes = np.array([level_to_code[string] for string in strings])
    if labels is not None:
        labels = _to_strings(labels).tolist()
        if len(labels) == 1 and len(levels) > 1:
            labels = [f'{labels[0]}{i + 1}' for i in range(len(levels))]
        if len(labels) != len(levels):
            error_message = (
                f'factor() has {len(levels)} levels but {len(labels)} labels')
            raise ValueError(error_message)
        levels = labels
    return _merge_levels(codes, levels, ordered)


def _identity(x):
    return x


def _ifelse(test, yes, no):
    if not isinstance(test, np.ndarray) or test.dtype == object:
        error_message = 'ifelse(): test must be TRUE/FALSE'
        raise TypeError(error_message)
    # Like in R, factors become integer codes
    yes, no = (_as_numeric(value) if isinstance(value, Factor) else
               _to_vector(value, 'ifelse()') for value in (yes, no))
    if (yes.dtype == object) != (no.dtype == object):
        yes, no = _to_strings(yes), _to_strings(no)
    test, yes, no = _broadcast(test, yes, no)
    return np.where(test != 0, yes, no)


def _interaction(*args, drop=np.array([False]), sep=np.array(['.'], object),
                 lex_order=np.array([False])):
    drop = _to_scalar(drop, 'interaction(): drop', bool)
    sep = _to_scalar(sep, 'interaction(): sep', str)
    lex_order = _to_scalar(lex_order, 'interaction(): lex.order', bool)
    if not args:
        error_message = 'interaction() requires at least one argument'
        raise ValueError(error_message)
    factors = [_as_factor(arg) for arg in args]
    # The first factor varies fastest, or slowest if `lex_order=True`
    codes = 0
    for factor in factors if lex_order else factors[::-1]:
        codes = codes * len(factor.levels) + factor.codes
    levels = [sep.join(combination if lex_order else combination[::-1])
              for combination in product(*(
                  factor.levels for factor in
                  (factors if lex_order else factors[::-1])))]
    if drop:
        used, codes = np.unique(codes, return_inverse=True)
        levels = [levels[code] for code in used]
    return _merge_levels(codes, levels, False)


def _log(x, base=None):
    x = _to_float(x, 'log()')
    if base is None:
        return np.log(x)
    base = _to_scalar(base, 'log(): base', float)
    return np.log2(x) if base == 2 else np.log10(x) if base == 10 else \
        np.log(x) / math.log(base)


def _mean(x) -> float:
    return math.fsum(x) / len(x)


def _ns(x, df=None, knots=None, intercept=np.array([False]),
        Boundary_knots=None):
    x = _to_float(x, 'ns()')
    intercept = _to_scalar(intercept, 'ns(): intercept', bool)
    num_knots = None if df is None else \
        _to_scalar(df, 'ns(): df', int) - 1 - intercept
    interior, boundary_knots = \
        _spline_knots(x, num_knots, knots, Boundary_knots, 'ns()')
    low, high = boundary_knots
    knots = np.sort(np.concatenate([np.repeat(boundary_knots, 4), interior]))
    basis = _bspline_basis(x, knots, 3)
    # Extrapolate linearly beyond the boundary knots
    values, slopes, second_derivatives = (
        _bspline_basis(boundary_knots, knots, 3, order) for order in range(3))
    for index, outside in enumerate((x < low, x > high)):
        basis[outside] = values[index] + \
            (x[outside, None] - boundary_knots[index]) * slopes[index]
    if not intercept:
        basis = basis[:, 1:]
        second_derivatives = second_derivatives[:, 1:]
    # Constrain the second derivative to be 0 at the boundary knots
    Q, _, _ = _qr(second_derivatives.T)
    return Matrix(np.stack([_dot(basis, column) for column in Q.T[2:]],
                           axis=1))


def _paste(*args, sep=np.array([' '], object), collapse=None):
    sep = _to_scalar(sep, 'paste(): sep', str)
    columns = _broadcast(*(_to_strings(_to_vector(arg, 'paste()'))
                           for arg in args))
    strings = [sep.join(row) for row in zip(*columns)]
    if collapse is not None:
        strings = [_to_scalar(collapse, 'paste(): collapse', str)
                   .join(strings)]
    return np.array(strings, dtype=object)


def _paste0(*args):
    return _paste(*args, sep=np.array([''], dtype=object))


def _poly(x, *args, degree=np.array([1]), raw=np.array([False]),
          simple=np.array([False])):
    if len(args) == 1 and isinstance(args[0], np.ndarray) and \
            len(args[0]) == 1:
        degree, args = args[0], ()
    degree = _to_scalar(degree, 'poly(): degree', int)
    raw = _to_scalar(raw, 'poly(): raw', bool)
    if degree < 1:
        error_message = 'poly(): degree must be at least 1'
        raise ValueError(error_message)
    columns = []
    for arg in (x, *args):
        columns.extend(arg.values.T if isinstance(arg, Matrix) else
                       [_to_float(arg, 'poly()')])
    polynomials = []
    for column in columns:
        if not raw and degree >= len(np.unique(column)):
            error_message = \
                'poly(): degree must be less than the number of unique values'
            raise ValueError(error_message)
        polynomials.append(
            np.stack([column ** (power + 1) for power in range(degree)],
                     axis=1) if raw else
            _orthogonal_polynomials(column, degree))
    if len(polynomials) == 1:
        return Matrix(polynomials[0])
    # Multiply together all combinations with a total degree up to `degree`;
    # the first column's degree varies fastest
    result, names = [], []
    for powers in product(range(degree + 1), repeat=len(columns)):
        if 0 < sum(powers) <= degree:
            powers = powers[::-1]
            values = 1
            for polynomial, power in zip(polynomials, powers):
                if power > 0:
                    values = values * polynomial[:, power - 1]
            result.append(values)
            names.append('.'.join(map(str, powers)))
    return Matrix(np.stack(result, axis=1), names)


def _pmax(*args, na_rm=None):
    return np.maximum.reduce(
        _broadcast(*(_to_numeric(arg, 'pmax()') for arg in args)))


def _pmin(*args, na_rm=None):
    return np.minimum.reduce(
        _broadcast(*(_to_numeric(arg, 'pmin()') for arg in args)))


def _quantile(x, probs=np.array([0, 0.25, 0.5, 0.75, 1])):
    x = np.sort(_to_float(x, 'quantile()'))
    probs = _to_float(probs, 'quantile(): probs')
    if ((probs < 0) | (probs > 1)).any():
        error_message = 'quantile(): probs must be between 0 and 1'
        raise ValueError(error_message)
    position = (len(x) - 1) * probs
    lower = np.floor(position + 4 * np.finfo(float).eps).astype(int)
    fraction = position - lower
    fraction[np.abs(fraction) < 4 * np.finfo(float).eps] = 0
    upper = np.minimum(lower + 1, len(x) - 1)
    return (1 - fraction) * x[lower] + fraction * x[upper]


def _rank(x):
    x = _to_vector(x, 'rank()')
    x = x.codes if isinstance(x, Factor) else x
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def _relevel(x, ref):
    if not isinstance(x, Factor) or x.ordered:
        error_message = 'relevel() requires an unordered categorical column'
        raise TypeError(error_message)
    if isinstance(ref, np.ndarray) and ref.dtype == object:
        ref = _to_scalar(ref, 'relevel(): ref', str)
        if ref not in x.levels:
            error_message = (
                f'relevel(): ref is {ref!r}, which is not one of the levels: '
                f'{", ".join(map(repr, x.levels))}')
            raise ValueError(error_message)
        index = x.levels.index(ref)
    else:
        index = _to_scalar(ref, 'relevel(): ref', int) - 1
        if not 0 <= index < len(x.levels):
            error_message = (
                f'relevel(): ref must be between 1 and the number of levels, '
                f'{len(x.levels)}')
            raise ValueError(error_message)
    codes = np.where(x.codes == index, 0, x.codes + (x.codes < index))
    return Factor(codes, [x.levels[index], *x.levels[:index],
                          *x.levels[index + 1:]])


def _rep(x, times=np.array([1]), each=np.array([1])):
    x = _to_vector(x, 'rep()')
    x = _to_strings(x) if isinstance(x, Factor) else x
    x = np.repeat(x, _to_scalar(each, 'rep(): each', int))
    return np.repeat(x, times) if len(times) == len(x) > 1 else \
        np.tile(x, _to_scalar(times, 'rep(): times', int))


def _rev(x):
    x = _to_vector(x, 'rev()')
    return Factor(x.codes[::-1], x.levels, x.ordered, x.contrasts) \
        if isinstance(x, Factor) else x[::-1]


def _round(x, digits=np.array([0])):
    # Python's `round()` rounds correctly, like R's but unlike NumPy's
    digits = _to_scalar(digits, 'round(): digits', int)
    return np.array([round(element, digits) for element in
                     _to_float(x, 'round()').tolist()])


def _signif(x, digits=np.array([6])):
    digits = max(_to_scalar(digits, 'signif(): digits', int), 1)
    return np.array([float(f'{element:.{digits - 1}e}') for element in
                     _to_float(x, 'signif()').tolist()])


def _scale(x, center=np.array([True]), scale=np.array([True])):
    is_matrix = isinstance(x, Matrix)
    values = (x.values if is_matrix else _to_float(x, 'scale()')[:, None])\
        .copy()
    num_columns = values.shape[1]
    for name, argument in ('center', center), ('scale', scale):
        argument = argument if argument.dtype == bool else \
            _to_float(argument, f'scale(): {name}')
        if len(argument) != num_columns and argument.dtype != bool:
            error_message = (
                f'scale(): {name} must be TRUE, FALSE, or have one number per '
                f'column')
            raise ValueError(error_message)
        for j in range(num_columns):
            if argument.dtype == bool:
                if not argument[0]:
                    continue
                value = _mean(values[:, j]) if name == 'center' else \
                    math.sqrt(math.fsum(values[:, j] ** 2) /
                              max(len(values) - 1, 1))
            else:
                value = argument[j]
            if name == 'center':
                values[:, j] -= value
            elif value == 0:
                error_message = (
                    'scale(): cannot scale a column with a standard deviation '
                    'of 0')
                raise ValueError(error_message)
            else:
                values[:, j] /= value
    return Matrix(values, x.names if is_matrix else None)


def _seq(from_=np.array([1]), to=np.array([1]), by=None, length_out=None):
    start = _to_scalar(from_, 'seq(): from', float)
    stop = _to_scalar(to, 'seq(): to', float)
    if length_out is not None:
        length = _to_scalar(length_out, 'seq(): length.out', int)
        return start + np.arange(length) * \
            ((stop - start) / max(length - 1, 1))
    step = math.copysign(1, stop - start) if by is None else \
        _to_scalar(by, 'seq(): by', float)
    if step == 0 or (stop - start) / step < 0:
        error_message = 'seq(): by has the wrong sign'
        raise ValueError(error_message)
    return start + step * np.arange(
        math.floor((stop - start) / step + 1e-10) + 1)


def _to_vector(value: Any, function: str) -> np.ndarray | Factor:
    if value is None or isinstance(value, Matrix):
        error_message = (
            f'{function} is not supported on '
            f'{"NULL" if value is None else "matrices"}')
        raise TypeError(error_message)
    return value


def _var(x) -> float:
    if len(x) < 2:
        error_message = 'var() and sd() require at least two values'
        raise ValueError(error_message)
    return math.fsum((x - _mean(x)) ** 2) / (len(x) - 1)


def _elementwise(name: str, function: Callable) -> Callable:
    return lambda x: Matrix(function(x.values), x.names) \
        if isinstance(x, Matrix) else function(_to_float(x, f'{name}()'))


def _summary(name: str, function: Callable) -> Callable:
    return lambda x, na_rm=None: \
        np.array([function(_to_numeric(x, f'{name}()'))])


def _extremum(name: str, function: Callable) -> Callable:
    return lambda *args, na_rm=None: np.array([function(
        np.concatenate([_to_numeric(arg, f'{name}()') for arg in args]))])


# Operators

def _arithmetic(operator: str, function: Callable) -> Callable:
    def evaluate(x, y=None):
        name = f'`{operator}`'
        names = next((value.names for value in (x, y)
                      if isinstance(value, Matrix)), None)
        is_matrix = isinstance(x, Matrix) or isinstance(y, Matrix)
        x, y = (value.values if isinstance(value, Matrix) else
                None if value is None else
                _to_numeric(value, name)[:, None] if is_matrix else
                _to_numeric(value, name) for value in (x, y))
        if y is None:
            result = function(np.zeros((), dtype=np.int64), x)
        else:
            if operator in ('/', '^', '%%', '%/%'):
                x, y = x.astype(np.float64), y.astype(np.float64)
            if not is_matrix:
                x, y = _broadcast(x, y)
            result = function(x, y)
        return Matrix(result, names) if is_matrix else result
    return evaluate


def _comparison(operator: str, function: Callable) -> Callable:
    def evaluate(x, y):
        x, y = (_to_vector(value, f'`{operator}`') for value in (x, y))
        factor = x if isinstance(x, Factor) else y
        if isinstance(factor, Factor):
            if operator not in ('==', '!='):
                if not factor.ordered:
                    error_message = (
                        f'`{operator}` is not meaningful for unordered '
                        f'categorical columns')
                    raise TypeError(error_message)
                # Compare based on the order of the levels
                codes = []
                for value in x, y:
                    strings = _to_strings(value)
                    invalid = next((string for string in strings
                                    if string not in factor.levels), None)
                    if invalid is not None:
                        error_message = (
                            f'`{operator}`: {invalid!r} is not one of the '
                            f'levels: {", ".join(map(repr, factor.levels))}')
                        raise ValueError(error_message)
                    codes.append(np.array([factor.levels.index(string)
                                           for string in strings]))
                return function(*_broadcast(*codes))
            x, y = _to_strings(x), _to_strings(y)
        elif (x.dtype == object) != (y.dtype == object):
            x, y = _to_strings(x), _to_strings(y)
        return function(*_broadcast(x, y)).astype(bool)
    return evaluate


def _in(x, table):
    if table is None:
        return np.zeros(len(x), dtype=bool)
    x, table = (_to_vector(value, '`%in%`') for value in (x, table))
    if any(isinstance(value, Factor) or value.dtype == object
           for value in (x, table)):
        table = set(_to_strings(table))
        return np.array([string in table for string in _to_strings(x)])
    return np.isin(x, table)


def _logical(operator: str, function: Callable) -> Callable:
    def evaluate(*args):
        if any(not isinstance(arg, np.ndarray) or arg.dtype == object
               for arg in args):
            error_message = (
                f'`{operator}` requires TRUE/FALSE or numeric values, not '
                f'categorical columns or text')
            raise TypeError(error_message)
        return function(*_broadcast(*(arg != 0 for arg in args)))
    return evaluate


def _colon(from_, to):
    start = _to_scalar(from_, '`:`', float)
    stop = _to_scalar(to, '`:`', float)
    count = math.floor(abs(stop - start) + 1e-10) + 1
    result = start + math.copysign(1, stop - start) * np.arange(count)
    return result.astype(np.int64) if start.is_integer() else result


_FUNCTIONS = {
    '(': _identity, 'I': _identity, 'identity': _identity,
    '+': _arithmetic('+', np.add), '-': _arithmetic('-', np.subtract),
    '*': _arithmetic('*', np.multiply), '/': _arithmetic('/', np.divide),
    '^': _arithmetic('^', np.power), '%%': _arithmetic('%%', np.mod),
    '%/%': _arithmetic('%/%', np.floor_divide), ':': _colon, '%in%': _in,
    '==': _comparison('==', np.equal), '!=': _comparison('!=', np.not_equal),
    '<': _comparison('<', np.less), '<=': _comparison('<=', np.less_equal),
    '>': _comparison('>', np.greater),
    '>=': _comparison('>=', np.greater_equal),
    '&': _logical('&', np.logical_and), '|': _logical('|', np.logical_or),
    '!': _logical('!', np.logical_not), 'xor': _logical('xor', np.logical_xor),
    'abs': _abs, 'as.character': _as_character, 'as.double': _as_numeric,
    'as.factor': _as_factor, 'as.integer': _as_integer,
    'as.logical': _as_logical, 'as.numeric': _as_numeric,
    'as.ordered': _as_ordered, 'atan2': _atan2, 'bs': _bs, 'c': _c, 'C': _C,
    'cbind': _cbind, 'contr.helmert': _contr_helmert,
    'contr.poly': _contr_poly, 'contr.SAS': _contr_SAS,
    'contr.sum': _contr_sum, 'contr.treatment': _contr_treatment, 'cut': _cut,
    'factor': _factor, 'ifelse': _ifelse, 'interaction': _interaction,
    'log': _log, 'ns': _ns,
    'ordered': lambda x, levels=None, labels=None: _factor(
        x, levels, labels, np.array([True])),
    'paste': _paste, 'paste0': _paste0, 'pmax': _pmax, 'pmin': _pmin,
    'poly': _poly, 'quantile': _quantile, 'rank': _rank, 'relevel': _relevel,
    'rep': _rep, 'rev': _rev, 'round': _round, 'scale': _scale, 'seq': _seq,
    'signif': _signif,
} | {name: _elementwise(name, function) for name, function in {
    'acos': np.arccos, 'acosh': np.arccosh, 'asin': np.arcsin,
    'asinh': np.arcsinh, 'atan': np.arctan, 'atanh': np.arctanh,
    'ceiling': np.ceil, 'cos': np.cos, 'cosh': np.cosh, 'exp': np.exp,
    'expm1': np.expm1, 'floor': np.floor, 'log10': np.log10,
    'log1p': np.log1p, 'log2': np.log2, 'sign': np.sign, 'sin': np.sin,
    'sinh': np.sinh, 'sqrt': np.sqrt, 'tan': np.tan, 'tanh': np.tanh,
    'trunc': np.trunc}.items()
} | {name: _summary(name, function) for name, function in {
    'length': len, 'mean': _mean, 'median': np.median,
    'sd': lambda x: math.sqrt(_var(x)), 'var': _var}.items()
} | {name: _extremum(name, function) for name, function in {
    'max': np.max, 'min': np.min,
    'sum': lambda x: math.fsum(x) if x.dtype == np.float64 else x.sum()
    }.items()}

_CONSTANTS = {'pi': math.pi, 'T': True, 'F': False}

_CONTRAST_ABBREVIATIONS = {
    name.removeprefix('contr.'): name for name in CONTRASTS}


def _call(function: str, arguments: list[tuple[str | None, Any]]) -> Any:
    """
    Call one of the functions in `_FUNCTIONS`, matching arguments to parameters
    like R does: first by exact name, then by partial name, then by position.
    """
    implementation = _FUNCTIONS[function]
    parameters = inspect.signature(implementation).parameters
    names = {name.rstrip('_').replace('_', '.'): name
             for name, parameter in parameters.items()
             if parameter.kind not in (parameter.VAR_POSITIONAL,
                                       parameter.VAR_KEYWORD)}
    if function == 'cut':
        names['ordered_result'] = names.pop('ordered.result')
    kinds = {parameter.kind for parameter in parameters.values()}
    has_dots = inspect.Parameter.VAR_POSITIONAL in kinds
    has_extra = inspect.Parameter.VAR_KEYWORD in kinds
    bound, extra, positional = {}, {}, []
    for name, value in arguments:
        if name is None:
            positional.append(value)
            continue
        # Parameters after `...` must be matched exactly
        matches = [name] if name in names else [
            candidate for candidate in names if candidate.startswith(name) and
            parameters[names[candidate]].kind !=
            inspect.Parameter.KEYWORD_ONLY]
        if len(matches) == 1:
            if names[matches[0]] in bound:
                error_message = \
                    f'{function}() got multiple values for {matches[0]!r}'
                raise ValueError(error_message)
            bound[names[matches[0]]] = value
        elif has_extra:
            extra[name] = value
        elif has_dots:
            positional.append(value)
        else:
            error_message = \
                f'{function}() got an unsupported argument, {name!r}'
            raise ValueError(error_message)
    for name, parameter in parameters.items():
        if parameter.kind == parameter.POSITIONAL_OR_KEYWORD and \
                name not in bound:
            if positional:
                bound[name] = positional.pop(0)
            elif parameter.default is parameter.empty:
                error_message = (
                    f'{function}() is missing the required argument '
                    f'{name.rstrip("_").replace("_", ".")!r}')
                raise ValueError(error_message)
    if has_dots:
        # Pass parameters before `...` by position
        leading = [bound.pop(name) for name, parameter in parameters.items()
                   if parameter.kind == parameter.POSITIONAL_OR_KEYWORD]
        return implementation(*leading, *positional, **bound)
    if positional:
        error_message = f'{function}() got too many arguments'
        raise ValueError(error_message)
    return implementation(**bound, **extra)


def _evaluate(node: Node, columns: dict[str, np.ndarray | Factor]) -> Any:
    """
    Evaluate an abstract syntax tree.

    Args:
        node: the abstract syntax tree
        columns: a dictionary mapping variable names to their values

    Returns:
        The value: a 1D NumPy array, `Factor`, `Matrix`, or `None` (`NULL`).
    """
    if isinstance(node, Constant):
        return None if node.value is None else np.array(
            [node.value], dtype=object if isinstance(node.value, str) else
                                None)
    if isinstance(node, Name):
        if node.name in columns:
            return columns[node.name]
        if node.name in _CONSTANTS:
            return np.array([_CONSTANTS[node.name]])
        return np.array([node.name], dtype=object)  # e.g. `contr.sum`
    arguments = []
    for index, (name, argument) in enumerate(node.arguments):
        if node.function == 'C' and isinstance(argument, Name) and \
                (name == 'contr' or name is None and index == 1) and \
                argument.name in _CONTRAST_ABBREVIATIONS:
            arguments.append((name, np.array([argument.name], dtype=object)))
        else:
            arguments.append((name, _evaluate(argument, columns)))
    if node.function == 'cbind':
        # `cbind()` names columns after the arguments, if they're variables
        if not arguments:
            error_message = 'cbind() requires at least one argument'
            raise ValueError(error_message)
        return _cbind([name or (argument.name if isinstance(argument, Name)
                                else '')
                       for name, argument in node.arguments],
                      *(value for _, value in arguments))
    return _call(node.function, arguments)


def create_design_matrix(formula: Node,
                         obs: pl.DataFrame,
                         num_samples: int,
                         ordinal_columns: list[str],
                         unordered_contrasts: str,
                         ordered_contrasts: str) -> DesignMatrix:
    """
    Expand a formula into a design matrix, like R's `model.matrix()`.

    Args:
        formula: the formula, from `parse_formula()`
        obs: a DataFrame containing all the variables in `formula`, without
             `null` values. Enum columns are converted to factors.
        num_samples: the number of samples; needed because `obs` has no rows
                     if `formula` has no variables
        ordinal_columns: the Enum columns of `obs` to convert to ordered
                         factors
        unordered_contrasts: the contrasts for unordered factors
        ordered_contrasts: the contrasts for ordered factors

    Returns:
        The design matrix.
    """
    # Convert `obs` to a dictionary of R values
    values = {}
    for column in obs:
        dtype = column.dtype.base_type()
        if dtype == pl.Enum:
            values[column.name] = Factor(
                column.to_physical().to_numpy().astype(np.int64),
                column.dtype.categories.to_list(),
                column.name in ordinal_columns)
        else:
            values[column.name] = column.to_numpy().astype(
                bool if dtype == pl.Boolean else
                np.int64 if dtype in INTEGER_DTYPES and
                dtype not in (pl.UInt64, pl.Int128, pl.UInt128) else
                np.float64)

    # Evaluate each variable, converting factors to pairs of matrices: one with
    # contrast coding and one with dummy (one-hot) coding
    intercept, variables, terms = _expand_terms(formula)
    encoded = []
    for index, (label, node) in enumerate(variables.items()):
        if not any(term >> index & 1 for term in terms):
            # This variable only appears in terms that were removed with `-`
            encoded.append(None)
            continue
        try:
            with np.errstate(all='ignore'):
                value = _evaluate(node, values)
        except (ArithmeticError, AttributeError, IndexError, TypeError,
                ValueError) as e:
            reason = 'one of the arguments has an unsupported type' \
                if isinstance(e, (AttributeError, IndexError)) else e
            error_message = f'could not evaluate the term {label!r}: {reason}'
            raise (TypeError if isinstance(e, TypeError) else
                   ValueError)(error_message) from e
        if value is None:
            error_message = f'the term {label!r} evaluates to NULL'
            raise ValueError(error_message)
        length = len(value.codes if isinstance(value, Factor) else
                     value.values if isinstance(value, Matrix) else value)
        if length != num_samples:
            error_message = (
                f'the term {label!r} has {length:,} '
                f'{plural("value", length)}, but there are {num_samples:,} '
                f'{plural("sample", num_samples)}')
            raise ValueError(error_message)
        if isinstance(value, np.ndarray):
            if value.dtype == bool:
                value = Factor(value.astype(np.int64), ['FALSE', 'TRUE'])
            elif value.dtype == object:
                value = _factor(value)
            else:
                value = Matrix(value[:, None].astype(np.float64))
        if isinstance(value, Matrix):
            if not np.isfinite(value.values).all():
                error_message = (
                    f'the term {label!r} has infinite or missing (NaN) values '
                    f'for some samples')
                raise ValueError(error_message)
            num_columns = value.values.shape[1]
            names = value.names if value.names is not None else \
                [str(i + 1) for i in range(num_columns)]
            encoded.append((value.values.T, [
                f'{label}{name}' if num_columns > 1 else label
                for name in names]))
            continue
        if len(value.levels) < 2:
            error_message = (
                f'the term {label!r} has the same value for every sample '
                f'({value.levels[0]!r}); categorical variables must have at '
                f'least two unique values')
            raise ValueError(error_message)
        if value.contrasts is None:
            contrasts = \
                ordered_contrasts if value.ordered else unordered_contrasts
            value = _C(value, np.array([contrasts], dtype=object),
                       value.how_many)
        contrasts = value.contrasts
        names = contrasts.names if contrasts.names is not None else \
            [str(i + 1) for i in range(contrasts.values.shape[1])]
        encoded.append((
            (contrasts.values[value.codes].T,
             [f'{label}{name}' for name in names]),
            (np.eye(len(value.levels))[value.codes].T,
             [f'{label}{level}' for level in value.levels])))

    # Generate each term's columns. A factor within a term gets contrast coding
    # if a term containing all of the term's other variables came before this
    # one, and dummy coding otherwise. Without an intercept, the first factor
    # in the formula also gets dummy coding.
    columns, names, assign = [], [], []
    if intercept:
        columns.append(np.ones(num_samples))
        names.append('(Intercept)')
        assign.append(0)
    needs_dummy = not intercept
    for term_index, term in enumerate(terms):
        term_columns, term_names = None, None
        for index, variable in enumerate(encoded):
            if not term >> index & 1:
                continue
            if isinstance(variable[0], tuple):
                others = term & ~(1 << index)
                contrast_coding = not needs_dummy and (
                    others == 0 or any(others & previous == others
                                       for previous in terms[:term_index]))
                needs_dummy = False
                variable = variable[0 if contrast_coding else 1]
            if term_columns is None:
                term_columns, term_names = variable
            else:
                # The first variable varies fastest
                term_columns, term_names = (
                    [a * b for b in variable[0] for a in term_columns],
                    [f'{a}:{b}' for b in variable[1] for a in term_names])
        columns.extend(term_columns)
        names.extend(term_names)
        assign.extend([term_index + 1] * len(term_names))
    term_variables = [
        _unique([variable for index, node in enumerate(variables.values())
                 if term >> index & 1
                 for variable in get_variables(node, obs.columns)])
        for term in terms]

    # Remove all-zero columns; these can arise from Enum columns with empty
    # categories, or combinations of variables in an interaction term with zero
    # frequency
    keep = [index for index, column in enumerate(columns) if column.any()]
    return DesignMatrix(
        np.array([columns[index] for index in keep], dtype=np.float64)
        .reshape(len(keep), num_samples),
        [names[index] for index in keep], [assign[index] for index in keep],
        term_variables)


def parse_contrast(contrast: str, num_columns: int) -> np.ndarray:
    """
    Parse a contrast, like limma's `makeContrasts()`.

    Args:
        contrast: the contrast, a linear combination of the columns of the
                  design matrix, where column `i` is called `v{i}`
        num_columns: the number of columns in the design matrix

    Returns:
        The contrast's coefficient for each column of the design matrix.
    """
    def evaluate(node: Node) -> np.ndarray:
        # Represent expressions as arrays with the coefficient of each column,
        # plus a constant at the end
        result = np.zeros(num_columns + 1)
        if isinstance(node, Name):
            result[int(node.name[1:])] = 1
            return result
        if isinstance(node, Constant) and type(node.value) in (int, float):
            result[-1] = node.value
            return result
        function = node.function if isinstance(node, Call) else None
        if function not in ('(', '+', '-', '*', '/', '^'):
            error_message = (
                'contrasts can only contain names of design matrix columns, '
                'numbers, parentheses, and the operators +, -, *, / and ^')
            raise ValueError(error_message)
        operands = [evaluate(argument) for _, argument in node.arguments]
        if len(operands) == 1:
            return -operands[0] if function == '-' else operands[0]
        left, right = operands
        if function == '+':
            return left + right
        if function == '-':
            return left - right
        if function == '*' and not left[:-1].any():
            return left[-1] * right
        if right[:-1].any() or function == '^' and left[:-1].any():
            error_message = (
                'contrasts must be linear: columns cannot be multiplied '
                'together, divided by, or raised to a power')
            raise ValueError(error_message)
        if function == '^':
            result[-1] = left[-1] ** right[-1]
            return result
        if function == '/' and right[-1] == 0:
            error_message = 'contrasts cannot divide by 0'
            raise ValueError(error_message)
        return left * right[-1] if function == '*' else left / right[-1]

    result = evaluate(_Parser(contrast).parse())
    if result[-1] != 0:
        error_message = (
            'contrasts must be linear combinations of columns, without adding '
            'or subtracting constants')
        raise ValueError(error_message)
    if not result.any():
        error_message = 'the contrast is 0 for every column'
        raise ValueError(error_message)
    return result[:-1]
