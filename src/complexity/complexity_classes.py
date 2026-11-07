"""
Complexity expressions: grammar, parser, fragment, normalization, comparison and registry.

The theory (what each part means, the rules and what is proven) is in
src/complexity/README.md. The module has these sections:

1. Grammar     GRAMMAR, the grammar of legal answers, and ANSWER_FORMAT_INSTRUCTIONS,
               the text that shows it to the model.
2. Parser      tokenize() and Parser build an abstract syntax tree (AST) that
               mirrors the grammar. A text that does not follow GRAMMAR is a
               parse error.
3. Fragment    F, the expressions the scorer supports: a text that parses but is
               outside F is unsupported. F is checked on the AST as written
               (numbers by their tokens), before any simplification.
4. Normalization, in five passes that follow the levels of F (see section 4):
               1 constants, 2 exponentials, 3 factors to sums, 4 terms, 5 the expression.
5. Comparison  relation(): equivalent, lower, higher, incomparable or unknown; only proven
               relations are reported (a strict partial order).
6. Registry    the classes, templates over metavariables with stable ids, checked
               at import; their order CLASS_ORDER.
7. Public API  classify(), Complexity, compare().

Outcomes of a text
------------------
parse error   the text does not follow GRAMMAR                       (ParseError, id -1)
unsupported   it parses, but it is outside F, contains log(1), or
              has a value beyond the limits of rule R2               (UnsupportedError, id -2)
legal         everything else: a class (id >= 1) or other (id 0)

Variables
---------
A variable is a single lowercase letter, with the meaning stated in the problem
description ("Variables for the complexity:"). Variables are never renamed and
grow independently: O(n) and O(m) are different, and they are incomparable.
"""

import decimal
import inspect
import itertools
import re
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property, lru_cache
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple, Union


class ComplexityError(ValueError):
    """A text that is not a legal complexity expression."""


class ParseError(ComplexityError):
    """The text does not follow GRAMMAR."""


class UnsupportedError(ComplexityError):
    """The text follows GRAMMAR, but the scorer does not support it (see fragment_error)."""


# ===========================================================================
# 1. Grammar
# ===========================================================================

VARIABLE_LETTERS = tuple("abcdefghijklmnopqrstuvwxyz")

GRAMMAR = """\
<complexity> ::= "O" "(" <expr> ")"
<expr> ::= <term>
         | <expr> "+" <term>
<term> ::= <power>
         | <term> "*" <power>
<power> ::= <atom>
          | <power> "^" <atom>
<atom> ::= <variable>
         | <positive-integer>
         | "(" <positive-rational> ")"
         | "log" "(" <expr> ")"
         | "(" <expr> ")"
<variable> ::= <letter>
<positive-rational> ::= <positive-integer> "/" <positive-integer>
<positive-integer> ::= <nonzero-digit>
                     | <nonzero-digit> <digits>
<digits> ::= <digit>
           | <digit> <digits>
<nonzero-digit> ::= "1" | "2" | "3" | "4" | "5"
                  | "6" | "7" | "8" | "9"
<digit> ::= "0" | <nonzero-digit>
<letter> ::= "a" | "b" | "c" | ... | "z"
"""

ANSWER_FORMAT_INSTRUCTIONS = f"""\
Write the complexity as a big-O expression that follows this grammar:
{GRAMMAR}
Rules for writing the expression:
- Write every multiplication with "*", and always use parentheses after log: write O(n*log(n)), not O(n log n) or O(nlogn).
- An exponent is a variable, a positive integer, a fraction in parentheses, or an expression in parentheses: write O(n^2), O(2^n), O(n^(1/2)) for a square root, and O(2^(n+m)). Without parentheses, O(2^n*m) means O((2^n)*m).
- Do not use subtraction or division: no "-" anywhere, and no "/" except inside a constant fraction in parentheses, such as the exponent in O(n^(1/2)).
- Do not use any function or symbol outside the grammar: log is the only function. Do not write sqrt, min, max, exp, floor, ceil, abs or a factorial (!), nor symbols such as ², √ or ∞. Write a square root as ^(1/2), e.g. O(n^(1/2)), and max(n, m) as n+m.
- Do not write constant factors or lower-order terms: write O(n), not O(2*n) or O(n+1).
- Use only the variables listed at the end of the problem description under "Variables for the complexity:", each with the meaning given there, and write them exactly as listed (lowercase). Do not introduce any variable of your own, even for a quantity that the list does not name.
"""


# ===========================================================================
# 2. Parser
# ===========================================================================

# ----- Lexer ---------------------------------------------------------------

@dataclass(frozen=True)
class Token:
    """
    One token of GRAMMAR.

    Attributes:
        kind: "O", "log", "variable", "integer", one of "(", ")", "+", "*", "^", "/",
            or "end" (after the last token).
        text: the characters of the token, e.g. "n", "12", "log".
        pos: position of its first character in the input.
    """

    kind: str
    text: str
    pos: int


# The lexemes, tried in this order: whitespace, digits, ASCII letters, a punctuation character, any other character.
_LEXEME = re.compile(r"(?P<space>\s+)|(?P<integer>[0-9]+)|(?P<word>[A-Za-z]+)|(?P<punctuation>[()+*^/])|(?P<other>.)",
                     re.DOTALL)


def tokenize(text: str) -> List[Token]:
    """
    Split text into the tokens of GRAMMAR, skipping whitespace (a convention: GRAMMAR has none) and checking parentheses.

    Digits form one token ("12") and so do letters ("log", "nlogn"), so that
    "nlogn" is reported as an unknown word rather than as n*l*o*g*n. An integer
    of any length is a token: one too large to compute is unsupported, not a
    parse error (see section 4).

    Args:
        text: the expression, e.g. "O(n * log(n))".

    Returns:
        The tokens, ending with an "end" token, e.g. for "O(n)":
        [Token("O", "O", 0), Token("(", "(", 1), Token("variable", "n", 2),
        Token(")", ")", 3), Token("end", "", 4)].

    Raises:
        ParseError: for an unexpected character, an unknown word, an integer
            with a leading zero, an unmatched ")" or an unclosed "(".
    """
    tokens = []
    open_parentheses = []  # positions of the "(" not closed yet
    for lexeme in _LEXEME.finditer(text):
        kind, word, pos = lexeme.lastgroup, lexeme.group(), lexeme.start()
        if kind == "punctuation":
            if word == "(":
                open_parentheses.append(pos)
            elif word == ")":
                if not open_parentheses:
                    raise ParseError(f"unmatched ')' at position {pos} in {text!r}")
                open_parentheses.pop()
            tokens.append(Token(word, word, pos))
        elif kind == "integer":
            if word[0] == "0":
                raise ParseError(
                    f"integer {word!r} at position {pos} in {text!r}: integers must be positive, without leading zeros"
                )
            tokens.append(Token("integer", word, pos))
        elif kind == "word":
            if word in ("O", "log"):
                tokens.append(Token(word, word, pos))
            elif len(word) == 1 and word in VARIABLE_LETTERS:
                tokens.append(Token("variable", word, pos))
            else:
                if word == "sqrt":
                    hint = " (write a square root as ^(1/2), e.g. n^(1/2))"
                elif word.islower():
                    hint = " (variables are single letters; write products with '*', e.g. n*log(n))"
                else:
                    hint = ""
                raise ParseError(f"unknown word {word!r} at position {pos}{hint} in {text!r}")
        elif kind == "other":
            raise ParseError(f"unexpected character {word!r} at position {pos} in {text!r}")
    if open_parentheses:
        raise ParseError(f"unclosed '(' at position {open_parentheses[-1]} in {text!r}")
    tokens.append(Token("end", "", len(text)))
    return tokens


# ----- AST -----------------------------------------------------------------
#
# The AST mirrors GRAMMAR, with sums and products as big associative nodes: a+b+c
# is one Add and a*b*c one Mul, with the arguments in the order written, and so
# are a+(b+c) and (a*b)*c (associativity, an exact identity), so that no Add is
# directly inside an Add and no Mul directly inside a Mul. Other parentheses
# leave no node, but keep their structure: n*(m+k) is a Mul with an Add inside
# (removing it is distributivity, a rewrite of the normalization). "^" groups to
# the left and is never flattened: 2^n^2 is Pow(Pow(2, n), 2). Numbers keep their
# text: F is checked by token (an Int is a written integer, a Frac a written
# fraction), and a value is computed only by the normalization, which checks its
# size first.

@dataclass(frozen=True)
class Int:
    """A positive integer as written, e.g. Int("12")."""

    text: str


@dataclass(frozen=True)
class Frac:
    """A positive fraction as written, e.g. Frac("4", "2") for (4/2)."""

    numerator: str
    denominator: str


@dataclass(frozen=True)
class Var:
    """A variable, a single lowercase letter."""

    name: str


@dataclass(frozen=True)
class Add:
    """A sum of two or more terms."""

    args: Tuple["Node", ...]


@dataclass(frozen=True)
class Mul:
    """A product of two or more factors."""

    args: Tuple["Node", ...]


@dataclass(frozen=True)
class Pow:
    """base ^ exponent."""

    base: "Node"
    exponent: "Node"


@dataclass(frozen=True)
class Log:
    """log(arg). The base of the logarithm does not matter for big-O."""

    arg: "Node"


Node = Union[Int, Frac, Var, Add, Mul, Pow, Log]


def to_text(node: Node) -> str:
    """
    Write an AST in GRAMMAR notation, with only the parentheses GRAMMAR needs.

    E.g. Mul((Var("n"), Pow(Var("n"), Frac("1", "2")))) -> "n*n^(1/2)".
    """
    if isinstance(node, Int):
        return node.text
    if isinstance(node, Frac):
        return f"({node.numerator}/{node.denominator})"
    if isinstance(node, Var):
        return node.name
    if isinstance(node, Log):
        return f"log({to_text(node.arg)})"
    if isinstance(node, Add):
        return "+".join(to_text(arg) for arg in node.args)
    if isinstance(node, Mul):
        return "*".join(f"({to_text(arg)})" if isinstance(arg, Add) else to_text(arg) for arg in node.args)
    return f"{_atom_text(node.base)}^{_atom_text(node.exponent)}"


def _atom_text(node: Node) -> str:
    """The text of node as an <atom>: parenthesized unless it is a variable, a number or a log."""
    if isinstance(node, (Var, Int, Frac, Log)):
        return to_text(node)
    return f"({to_text(node)})"


# ----- Parser --------------------------------------------------------------

class Parser:
    """
    Recursive-descent parser for GRAMMAR, with one method per grammar rule.

    Each method consumes the tokens of its rule, starting at self.i, and
    returns their AST. The left-recursive rules are parsed as loops; "^"
    groups from the left, and a parenthesized sum (product) that is a term
    (factor) of a sum (product) is spliced into it.
    """

    def __init__(self, text: str):
        """
        Args:
            text: the expression to parse.

        Raises:
            ParseError: if text cannot be tokenized (see tokenize).
        """
        self.text = text
        self.tokens = tokenize(text)
        self.i = 0

    def _peek(self, ahead: int = 0) -> Token:
        """The token `ahead` positions after the current one (the "end" token past the end)."""
        return self.tokens[min(self.i + ahead, len(self.tokens) - 1)]

    def _fail(self, expected: str):
        """
        Raise an error saying what was expected and what was found at the current token.

        Raises:
            ParseError: always.
        """
        token = self._peek()
        found = "end of input" if token.kind == "end" else f"{token.text!r} at position {token.pos}"
        raise ParseError(f"expected {expected}, found {found} in {self.text!r}")

    def _expect(self, kind: str) -> Token:
        """Consume a token of this kind and return it, or fail."""
        token = self._peek()
        if token.kind != kind:
            self._fail("end of input" if kind == "end" else repr(kind))
        self.i += 1
        return token

    def complexity(self) -> Node:
        """<complexity> ::= "O" "(" <expr> ")" -- the whole input must be consumed; returns the <expr>."""
        self._expect("O")
        self._expect("(")
        node = self.expr()
        self._expect(")")
        self._expect("end")
        return node

    def expr(self) -> Node:
        """<expr> ::= <term> | <expr> "+" <term> -- a term that is a sum, (a+b), is spliced in."""
        terms = list(_args(self.term(), Add))
        while self._peek().kind == "+":
            self.i += 1
            terms.extend(_args(self.term(), Add))
        return terms[0] if len(terms) == 1 else Add(tuple(terms))

    def term(self) -> Node:
        """<term> ::= <power> | <term> "*" <power> -- a factor that is a product, (a*b), is spliced in."""
        factors = list(_args(self.power(), Mul))
        while self._peek().kind == "*":
            self.i += 1
            factors.extend(_args(self.power(), Mul))
        return factors[0] if len(factors) == 1 else Mul(tuple(factors))

    def power(self) -> Node:
        """<power> ::= <atom> | <power> "^" <atom>"""
        node = self.atom()
        while self._peek().kind == "^":
            self.i += 1
            node = Pow(node, self.atom())
        return node

    def atom(self) -> Node:
        """<atom> ::= <variable> | <positive-integer> | "(" <positive-rational> ")" | "log" "(" <expr> ")" | "(" <expr> ")\""""
        token = self._peek()
        if token.kind == "variable":
            self.i += 1
            return Var(token.text)
        if token.kind == "integer":
            self.i += 1
            return Int(token.text)
        if token.kind == "log":
            self.i += 1
            self._expect("(")
            node = self.expr()
            self._expect(")")
            return Log(node)
        if token.kind == "(":
            # "(" <positive-rational> ")" and "(" <expr> ")" share their first
            # token; a rational is an integer followed by "/"
            if self._peek(1).kind == "integer" and self._peek(2).kind == "/":
                return self.positive_rational()
            self.i += 1
            node = self.expr()
            self._expect(")")
            return node
        self._fail("a variable, a positive integer, 'log' or '('")

    def positive_rational(self) -> Frac:
        """"(" <positive-rational> ")", with <positive-rational> ::= <positive-integer> "/" <positive-integer>."""
        self._expect("(")
        numerator = self._expect("integer").text
        self._expect("/")
        denominator = self._expect("integer").text
        self._expect(")")
        return Frac(numerator, denominator)


def _args(node: Node, kind: type) -> Tuple[Node, ...]:
    """The arguments of node if it is a sum or product of this kind (to splice it), else node alone."""
    return node.args if isinstance(node, kind) else (node,)


def parse(text: str) -> Node:
    """
    Parse a complexity expression written in GRAMMAR.

    Args:
        text: the expression, e.g. "O(n*log(n))".

    Returns:
        The AST of the expression inside O(...), e.g. Mul((Var("n"), Log(Var("n")))).

    Raises:
        ParseError: if text does not follow GRAMMAR; the message gives the
            position and what was expected.
    """
    return Parser(text).complexity()


# ===========================================================================
# 3. Fragment F
# ===========================================================================
#
# The expressions the scorer supports, given by this grammar (one function per
# rule below; <positive integer> is an Int token and <positive rational> a Frac
# token, so (4/2) is a rational and never an integer):
#
#   <F-expr>         ::= <F-expr> + <F-term> | <F-term>
#   <F-term>         ::= <F-term> * <F-factor> | <F-factor>
#   <F-factor>       ::= <var-poly-power> | <log-power> | <exp-atom> | <positive integer> | <positive rational>
#   <exp-atom>       ::= <positive integer> ^ <var-poly>
#   <log-power>      ::= log(<var-poly>) | log(<var-poly>) ^ <positive integer> | log(<var-poly>) ^ <positive rational>
#   <var-poly-power> ::= <var-poly> | <var-poly> ^ <positive integer> | <var-poly> ^ <positive rational>
#   <var-poly>       ::= <var-poly> + <var-factor> | <var-factor>
#   <var-factor>     ::= <var-factor> * <var-power> | <var-power>
#   <var-power>      ::= <variable> | <variable> ^ <positive integer> | <positive integer>
#
# On the AST a chain is one node, so e.g. <var-poly> is a <var-factor> or an Add
# of <var-factor>s, and since sums and products are flat, (n+m)+k and
# n+(m+log(k)) are checked as n+m+k and n+m+log(k). The only nesting left is a
# sum inside a product (or under a power or a log): n*(m+k) is in F (m+k is a
# <var-poly-power>), but n*(k+log(n)) is not.

def is_var_power(node: Node) -> bool:
    """<var-power> ::= <variable> | <variable> ^ <positive integer> | <positive integer>"""
    return (isinstance(node, (Var, Int))
            or (isinstance(node, Pow) and isinstance(node.base, Var) and isinstance(node.exponent, Int)))


def is_var_factor(node: Node) -> bool:
    """<var-factor> ::= <var-factor> * <var-power> | <var-power>"""
    return is_var_power(node) or (isinstance(node, Mul) and all(is_var_power(arg) for arg in node.args))


def is_var_poly(node: Node) -> bool:
    """<var-poly> ::= <var-poly> + <var-factor> | <var-factor>"""
    return is_var_factor(node) or (isinstance(node, Add) and all(is_var_factor(arg) for arg in node.args))


def _is_number(node: Node) -> bool:
    """<positive integer> or <positive rational>, as written."""
    return isinstance(node, (Int, Frac))


def is_var_poly_power(node: Node) -> bool:
    """<var-poly-power> ::= <var-poly> | <var-poly> ^ <positive integer> | <var-poly> ^ <positive rational>"""
    return is_var_poly(node) or (isinstance(node, Pow) and is_var_poly(node.base) and _is_number(node.exponent))


def is_log_power(node: Node) -> bool:
    """<log-power> ::= log(<var-poly>) | log(<var-poly>) ^ <positive integer> | log(<var-poly>) ^ <positive rational>"""
    if isinstance(node, Pow) and _is_number(node.exponent):
        node = node.base
    return isinstance(node, Log) and is_var_poly(node.arg)


def is_exp_atom(node: Node) -> bool:
    """<exp-atom> ::= <positive integer> ^ <var-poly>"""
    return isinstance(node, Pow) and isinstance(node.base, Int) and is_var_poly(node.exponent)


def is_f_factor(node: Node) -> bool:
    """<F-factor> ::= <var-poly-power> | <log-power> | <exp-atom> | <positive integer> | <positive rational>"""
    return is_var_poly_power(node) or is_log_power(node) or is_exp_atom(node) or _is_number(node)


def is_f_term(node: Node) -> bool:
    """<F-term> ::= <F-term> * <F-factor> | <F-factor>"""
    return is_f_factor(node) or (isinstance(node, Mul) and all(is_f_factor(arg) for arg in node.args))


def is_f_expr(node: Node) -> bool:
    """<F-expr> ::= <F-expr> + <F-term> | <F-term>"""
    return is_f_term(node) or (isinstance(node, Add) and all(is_f_term(arg) for arg in node.args))


def fragment_error(node: Node) -> Optional[str]:
    """
    Why a parsed expression is outside F, or None if it is in F.

    The reason names the first factor (in the order written) that is not an
    <F-factor>, e.g. "log(log(n)): the argument of a log is not a var-poly".
    """
    if is_f_expr(node):
        return None
    terms = node.args if isinstance(node, Add) else (node,)
    term = next(t for t in terms if not is_f_term(t))
    factors = term.args if isinstance(term, Mul) else (term,)
    factor = next(f for f in factors if not is_f_factor(f))
    return f"{to_text(factor)}: {_factor_problem(factor)}"


def _factor_problem(factor: Node) -> str:
    """What is wrong with a node that is not an <F-factor> (see fragment_error)."""
    base, exponent = (factor.base, factor.exponent) if isinstance(factor, Pow) else (factor, None)
    if isinstance(base, Log) and not is_var_poly(base.arg):
        return "the argument of a log is not a var-poly"
    if exponent is None:  # sums and products are flat, so this is a sum inside a product
        return "a sum inside a product that is not a var-poly"
    if _is_number(exponent):
        return "the base of a power is not a var-poly"
    if isinstance(base, Int):
        return "the exponent of an exponential is not a var-poly"
    return "a variable exponent on a base that is not a positive integer"


# ===========================================================================
# 4. Normalization
# ===========================================================================
#
# An expression of F is normalized in five passes, each on one level of F:
#
#   pass 1  constants      every variable-free subtree             N1, R1, R2
#   pass 2  exponentials   each <exp-atom> c^Q                     N5, N7, N6
#   pass 3  factors        each <var-poly-power> and <log-power>   T4, T5, N4
#   pass 4  terms          each <F-term>                           N2, N3
#   pass 5  expression     the <F-expr>                            T1, T2, N5, T3, T6
#
# Constants outside exponents are positive and dropped (T1, T2), so they are
# recognised but never evaluated: O(2^(10^5)) is O(1). Values are computed only
# where they are exact: the integers of an exponent (coefficients and powers),
# the base of an exponential and the exponent of a power. R2 limits them.

_MAX_DIGITS = 10  # an integer in an exponent, or used as an exponent
_MAX_BASE = 1000  # the base of an exponential (it is split into primes)


# ----- Data ----------------------------------------------------------------
#
# The parts of a normal form are sets and maps, never sorted (they are sorted
# only to be printed). A map is a frozenset of (key, value) pairs, each key once.

Monomial = FrozenSet[Tuple[str, int]]   # {(variable, positive integer power)}; frozenset() is the monomial 1
Poly = FrozenSet[Tuple[Monomial, int]]  # {(monomial, positive integer coefficient)}: an exact exponent


@dataclass(frozen=True)
class Term:
    """
    A term of a normal form: prod x^powers[x] * prod log(x)^logs[x] * prod p^exps[p].

    Attributes:
        powers: {(variable, positive rational exponent)}.
        logs: {(variable, positive rational exponent of log(variable))}.
        exps: {(prime, exact exponent Q)}, Q non-empty and without a constant term.
    The constant term 1 is Term() (no factor).
    """

    powers: FrozenSet[Tuple[str, Fraction]] = frozenset()
    logs: FrozenSet[Tuple[str, Fraction]] = frozenset()
    exps: FrozenSet[Tuple[int, Poly]] = frozenset()


ONE = Term()


def variables(node: Node) -> FrozenSet[str]:
    """The names of the variables that occur in node."""
    if isinstance(node, Var):
        return frozenset([node.name])
    if isinstance(node, (Int, Frac)):
        return frozenset()
    if isinstance(node, Log):
        return variables(node.arg)
    if isinstance(node, Pow):
        return variables(node.base) | variables(node.exponent)
    return frozenset().union(*(variables(arg) for arg in node.args))


def is_constant(node: Node) -> bool:
    """Whether node contains no variable."""
    return not variables(node)


def _integer(node: Int, what: str) -> int:
    """
    The value of an integer that must be exact (R2).

    Raises:
        UnsupportedError: if it has more than _MAX_DIGITS digits.
    """
    if len(node.text) > _MAX_DIGITS:
        raise UnsupportedError(f"{what} has more than {_MAX_DIGITS} digits")
    return int(node.text)


# ----- Pass 1: constants ---------------------------------------------------

def _equals_one(var_poly: Node) -> bool:
    """Whether a variable-free var-poly equals 1: a product of 1s (a sum of positive integers is at least 2)."""
    return all(isinstance(power, Int) and power.text == "1" for power in _args(var_poly, Mul))


def check_constants(node: Node) -> None:
    """
    Pass 1: reject a log of a variable-free var-poly equal to 1 (R1), e.g. log(1) or log(1*1).

    Every other constant is positive; it is recognised by is_constant and
    dropped where it occurs, without being evaluated.

    Raises:
        UnsupportedError: for log(1).
    """
    if isinstance(node, Log):
        if is_constant(node.arg) and _equals_one(node.arg):
            raise UnsupportedError(f"log({to_text(node.arg)}) = 0, so the expression is not positive")
        check_constants(node.arg)
    elif isinstance(node, Pow):
        check_constants(node.base)
        check_constants(node.exponent)
    elif isinstance(node, (Add, Mul)):
        for arg in node.args:
            check_constants(arg)


# ----- Pass 2: exponentials ------------------------------------------------

def exact_poly(var_poly: Node) -> Poly:
    """
    The exact polynomial of a var-poly (an exponent), merging like factors (N3) and like terms (N5).

    E.g. n*m+2*m*n+n*n+3 -> {n*m: 3, n^2: 1, 1: 3}.

    Raises:
        UnsupportedError: if an integer has more than _MAX_DIGITS digits (R2).
    """
    coefficients: Dict[Monomial, int] = {}
    for var_factor in _args(var_poly, Add):
        coefficient, powers = 1, {}
        for power in _args(var_factor, Mul):
            if isinstance(power, Int):
                coefficient *= _integer(power, "an integer in an exponent")
            elif isinstance(power, Var):
                powers[power.name] = powers.get(power.name, 0) + 1
            else:  # x^k
                k = _integer(power.exponent, "an integer in an exponent")
                powers[power.base.name] = powers.get(power.base.name, 0) + k
        monomial = frozenset(powers.items())
        coefficients[monomial] = coefficients.get(monomial, 0) + coefficient
    return frozenset(coefficients.items())


def _prime_factors(c: int) -> List[Tuple[int, int]]:
    """The prime factorization of c >= 2 as (prime, multiplicity) pairs: 12 -> [(2, 2), (3, 1)]."""
    factors, p = [], 2
    while p * p <= c:
        k = 0
        while c % p == 0:
            c, k = c // p, k + 1
        if k:
            factors.append((p, k))
        p += 1
    return factors + ([(c, 1)] if c > 1 else [])


def exp_atom_term(node: Pow) -> Term:
    """
    Pass 2: an <exp-atom> c^Q as a term of exponentials with prime bases.

    The exponent Q is exact (exact_poly). Its constant term d gives the constant
    factor c^d (N7), which is dropped (T1) without being evaluated; c is split
    into primes, c^Q = prod p^(k*Q) for c = prod p^k (N6). A constant c^Q, 1^Q
    included, is the constant term 1. E.g. 6^(n+1) -> 2^n * 3^n, 4^n -> 2^(2*n).

    Raises:
        UnsupportedError: if c > _MAX_BASE, or an integer of Q has more than _MAX_DIGITS digits (R2).
    """
    if is_constant(node.exponent):
        return ONE
    if len(node.base.text) > len(str(_MAX_BASE)) or int(node.base.text) > _MAX_BASE:
        raise UnsupportedError(f"the base {node.base.text} of an exponential is larger than {_MAX_BASE}")
    c = int(node.base.text)
    exponent = {monomial: k for monomial, k in exact_poly(node.exponent) if monomial}  # without the constant term
    if c == 1:
        return ONE
    return Term(exps=frozenset(
        (p, frozenset((monomial, k * e) for monomial, e in exponent.items())) for p, k in _prime_factors(c)
    ))


# ----- Pass 3: factors to sums ---------------------------------------------

def _rational(node: Node) -> Fraction:
    """
    The value of the exponent of a power, an Int or a Frac (R2: at most _MAX_DIGITS digits each).

    Raises:
        UnsupportedError: if an integer has more than _MAX_DIGITS digits.
    """
    if isinstance(node, Int):
        return Fraction(_integer(node, "an exponent"))
    return Fraction(_integer(Int(node.numerator), "an exponent"), _integer(Int(node.denominator), "an exponent"))


def var_poly_power_terms(node: Node) -> FrozenSet[Term]:
    """
    Pass 3: a <var-poly-power> P^r as a sum of terms.

    (A + B)^r -> A^r + B^r for any r > 0 (T4), and (c * prod x^k)^r -> prod x^(k*r)
    (N4, the constant c^r dropped): the terms are the var-factors of P, each to
    the power r. E.g. (n^2+2*n*m)^(1/2) -> {n, n^(1/2)*m^(1/2)}, (n+1)^2 -> {n^2, 1}.
    """
    base, r = (node.base, _rational(node.exponent)) if isinstance(node, Pow) else (node, Fraction(1))
    terms = set()
    for var_factor in _args(base, Add):
        powers: Dict[str, Fraction] = {}
        for power in _args(var_factor, Mul):
            if isinstance(power, Var):
                powers[power.name] = powers.get(power.name, 0) + r
            elif isinstance(power, Pow):  # x^k
                powers[power.base.name] = powers.get(power.base.name, 0) + r * _integer(power.exponent, "an exponent")
        terms.add(Term(powers=frozenset(powers.items())))
    return frozenset(terms)


def log_power_terms(node: Node) -> FrozenSet[Term]:
    """
    Pass 3: a <log-power> log(P)^r as a sum of terms.

    log(P) -> the sum of log(x) over the variables x of P (T5), then
    (sum of logs)^r -> sum of log(x)^r (T4). A log of a constant (at least 2,
    pass 1 rejects log(1)) is a constant, dropped. E.g. log(n*m+1)^2 -> {log(n)^2, log(m)^2}.
    """
    log, r = (node.base, _rational(node.exponent)) if isinstance(node, Pow) else (node, Fraction(1))
    names = variables(log.arg)
    if not names:
        return frozenset([ONE])
    return frozenset(Term(logs=frozenset([(x, r)])) for x in names)


# ----- Pass 4: terms -------------------------------------------------------

_MAX_TERMS = 10_000  # terms of a product multiplied out (R2)


def _add_maps(a: FrozenSet[tuple], b: FrozenSet[tuple], add) -> FrozenSet[tuple]:
    """Two maps (frozensets of (key, value)) merged, the values of a common key combined by add."""
    merged = dict(a)
    for key, value in b:
        merged[key] = add(merged[key], value) if key in merged else value
    return frozenset(merged.items())


def _add_polys(q1: Poly, q2: Poly) -> Poly:
    """Q1 + Q2, merging like terms (N5)."""
    return _add_maps(q1, q2, lambda a, b: a + b)


def times(t: Term, u: Term) -> Term:
    """t * u, merging like factors (N3): x^a * x^b = x^(a+b), and the same for logs and prime bases."""
    return Term(
        powers=_add_maps(t.powers, u.powers, lambda a, b: a + b),
        logs=_add_maps(t.logs, u.logs, lambda a, b: a + b),
        exps=_add_maps(t.exps, u.exps, _add_polys),
    )


def f_factor_terms(node: Node) -> FrozenSet[Term]:
    """An <F-factor> as a sum of terms: a constant is 1 (T1), the others by passes 2 and 3."""
    if is_constant(node):
        return frozenset([ONE])
    if is_exp_atom(node):
        return frozenset([exp_atom_term(node)])
    if is_log_power(node):
        return log_power_terms(node)
    return var_poly_power_terms(node)


def f_term_terms(node: Node) -> FrozenSet[Term]:
    """
    Pass 4: an <F-term> (a product of F-factors) multiplied out (N2), each product merged (N3).

    Raises:
        UnsupportedError: if it has more than _MAX_TERMS terms multiplied out (R2).
    """
    product = frozenset([ONE])
    for factor in _args(node, Mul):
        product = frozenset(times(t, u) for t in product for u in f_factor_terms(factor))
        if len(product) > _MAX_TERMS:
            raise UnsupportedError(f"the expression has more than {_MAX_TERMS} terms when multiplied out")
    return product


# ----- Comparing terms -----------------------------------------------------
#
# term_le(t, u) is True only if t = O(u) is proven, for normal terms and
# variables that all grow (Step 6):
#   - the same exponentials: then (power, log power) of each variable, compared
#     lexicographically (complete: if one pair is larger, let that variable grow);
#   - other exponentials, one variable x in all: the exponentials decide, by the
#     highest power x^k whose bases differ (the bases are integers, prod p^c);
#   - other exponentials, several variables: not proven.

def term_variables(t: Term) -> FrozenSet[str]:
    """The variables of a term."""
    names = {x for x, _ in t.powers} | {x for x, _ in t.logs}
    for _, q in t.exps:
        for monomial, _ in q:
            names |= {x for x, _ in monomial}
    return frozenset(names)


def _compare_prime_products(c: Dict[int, int], e: Dict[int, int]) -> int:
    """
    The sign of prod p^c[p] - prod p^e[p] (-1, 0 or 1), exactly, for non-negative integer exponents.

    When the differences d = c - e have one sign, it decides. Otherwise the sign
    of sum d[p] * log(p) is found with logs correctly rounded to `digits` digits,
    doubled until the error bound excludes 0; the sum is never 0 (unique
    factorization), so the loop ends.
    """
    d = {p: c.get(p, 0) - e.get(p, 0) for p in set(c) | set(e)}
    d = {p: k for p, k in d.items() if k}
    if not d:
        return 0
    if all(k > 0 for k in d.values()):
        return 1
    if all(k < 0 for k in d.values()):
        return -1
    digits = 30
    while True:
        context = decimal.Context(prec=digits)
        total = sum(k * Fraction(context.ln(decimal.Decimal(p))) for p, k in d.items())
        error = sum(abs(k) for k in d.values()) * Fraction(1, 2 * 10 ** (digits - 1))  # log(p) < 10
        if abs(total) > error:
            return 1 if total > 0 else -1
        digits *= 2


def _compare_exponentials(t: Term, u: Term, x: str) -> int:
    """For terms of the one variable x: the sign of the growth of t's exponentials against u's (-1, 0 or 1)."""
    def by_degree(term: Term) -> Dict[int, Dict[int, int]]:
        degrees: Dict[int, Dict[int, int]] = {}
        for p, q in term.exps:
            for monomial, k in q:
                degrees.setdefault(dict(monomial)[x], {})[p] = k
        return degrees
    a, b = by_degree(t), by_degree(u)
    for degree in sorted(set(a) | set(b), reverse=True):
        sign = _compare_prime_products(a.get(degree, {}), b.get(degree, {}))
        if sign:
            return sign
    return 0


def _pair(t: Term, x: str) -> Tuple[Fraction, Fraction]:
    """(power, log power) of the variable x in term t."""
    return dict(t.powers).get(x, Fraction(0)), dict(t.logs).get(x, Fraction(0))


def term_le(t: Term, u: Term) -> bool:
    """Whether t = O(u) is proven (see above)."""
    names = term_variables(t) | term_variables(u)
    if t.exps != u.exps:
        if len(names) != 1:
            return False
        sign = _compare_exponentials(t, u, next(iter(names)))
        if sign:
            return sign < 0
    return all(_pair(t, x) <= _pair(u, x) for x in names)


def _diagonal(t: Term, x: str) -> Optional[Term]:
    """
    t with all its variables replaced by x, or None if an exponent of t has a
    monomial of several variables (such as 2^(n*m)), which is not a product of
    one-variable factors.
    """
    exps = []
    for p, q in t.exps:
        merged: Dict[Monomial, int] = {}
        for monomial, k in q:
            if len(monomial) > 1:
                return None
            ((_, power),) = monomial
            renamed = frozenset([(x, power)])
            merged[renamed] = merged.get(renamed, 0) + k
        exps.append((p, frozenset(merged.items())))
    return Term(
        powers=frozenset([(x, sum(dict(t.powers).values()))]) if t.powers else frozenset(),
        logs=frozenset([(x, sum(dict(t.logs).values()))]) if t.logs else frozenset(),
        exps=frozenset(exps),
    )


def cross_dominated(t: Term, others) -> bool:
    """
    Whether t, of two or more variables, is O(the sum of others) by the cross-term lemma (T6).

    Every factor of t is a non-decreasing function of one variable, so with x
    the largest variable, t <= t with all its variables replaced by x (its
    diagonal in x). So t = O(others) if, for each variable x of t, its diagonal
    in x is O(a term of others): n*m beside n^2 and m^2.
    """
    names = term_variables(t)
    if len(names) < 2:
        return False
    for x in names:
        diagonal = _diagonal(t, x)
        if diagonal is None or not any(term_le(diagonal, u) for u in others):
            return False
    return True


def dominated(t: Term, others) -> bool:
    """Whether t = O(the sum of others) is proven: below one term (T3), or by the cross-term lemma (T6)."""
    return any(term_le(t, u) for u in others) or cross_dominated(t, others)


# ----- Pass 5: the expression ----------------------------------------------

def expression_terms(terms: FrozenSet[Term]) -> FrozenSet[Term]:
    """
    Pass 5: the terms of the <F-expr> (identical terms merged, N5) without the dominated ones.

    1. T2: the constant term 1 is dropped, unless it is the only term (O(1)).
    2. T3: every term below another term is dropped, all at once. This is
       sound: following "below" from a dropped term ends at a kept term.
    3. T6: the remaining terms, in printing order, are dropped one at a time if
       dominated by the sum of the others still kept.
    """
    if len(terms) > 1:
        terms = terms - {ONE}
    terms = frozenset(t for t in terms if not any(u != t and term_le(t, u) for u in terms))
    kept = sorted(terms, key=term_text)
    for t in list(kept):
        others = [u for u in kept if u != t]
        if cross_dominated(t, others):
            kept = others
    return frozenset(kept)


def normal_form(node: Node) -> FrozenSet[Term]:
    """
    The normal form of a parsed expression: the set of its terms after the five passes.

    Raises:
        UnsupportedError: if node is outside F, contains log(1), or has a value beyond the limits of R2.
    """
    error = fragment_error(node)
    if error is not None:
        raise UnsupportedError(f"outside the fragment F: {error}")
    check_constants(node)
    return expression_terms(frozenset().union(*(f_term_terms(t) for t in _args(node, Add))))


# ----- Printing ------------------------------------------------------------
#
# A normal form is printed in GRAMMAR (it is in F, and normalizes to itself),
# sorted only here: in a term, the powers of the variables (alphabetically),
# then their logs, then the exponentials by prime; the terms in text order.

def _exponent_text(q: Fraction) -> str:
    """^q in GRAMMAR, or "" for q = 1."""
    if q == 1:
        return ""
    return f"^{q.numerator}" if q.denominator == 1 else f"^({q.numerator}/{q.denominator})"


def _poly_text(q: Poly) -> str:
    """An exact exponent: its monomials by decreasing degree, then text; e.g. "n^2+2*m*n"."""
    def monomial_text(monomial: Monomial, k: int) -> str:
        factors = [f"{x}{_exponent_text(Fraction(e))}" for x, e in sorted(monomial)]
        return "*".join(([str(k)] if k != 1 else []) + factors)
    monomials = sorted(q, key=lambda item: (-sum(e for _, e in item[0]), monomial_text(*item)))
    return "+".join(monomial_text(m, k) for m, k in monomials)


def term_text(t: Term) -> str:
    """A term in GRAMMAR, e.g. "n^2*log(m)^(1/2)*2^(3*n)"; "1" for the constant term."""
    factors = [f"{x}{_exponent_text(q)}" for x, q in sorted(t.powers)]
    factors += [f"log({x}){_exponent_text(q)}" for x, q in sorted(t.logs)]
    for p, q in sorted(t.exps):
        exponent = _poly_text(q)
        factors.append(f"{p}^{exponent}" if re.fullmatch(r"[a-z]", exponent) else f"{p}^({exponent})")
    return "*".join(factors) or "1"


def form_text(form: FrozenSet[Term]) -> str:
    """A normal form in GRAMMAR, e.g. "O(m^2+n^2)"."""
    return "O(" + "+".join(sorted(term_text(t) for t in form)) + ")"


# ===========================================================================
# 5. Comparison
# ===========================================================================
#
# Two normal forms f and g are compared as functions of all their variables,
# which grow independently (f = O(g) iff f <= C*g once every variable is at least
# some N). Only proven relations are reported:
#
#   equivalent  f and g are the same normal form
#   lower       f = O(g) is proven (contained_in), and g = O(f) is proven false (not_contained_in)
#   higher      the reverse
#   incomparable  f = O(g) and g = O(f) are both proven false (not_contained_in), e.g. O(n) and O(m)
#   unknown     anything else, e.g. O(n*m) and O(n^2+m)
#
# With one variable this is complete: the outcome is never incomparable or unknown.

def contained_in(f: FrozenSet[Term], g: FrozenSet[Term]) -> bool:
    """
    Whether f = O(g) is proven: every term of f is the constant 1 (every term
    of a normal form is at least a positive constant) or O(the sum of g's terms),
    below one term or by the cross-term lemma (dominated).
    """
    return all(t == ONE or dominated(t, g) for t in f)


_T = "t"  # the variable of a growth path


def _project(term: Term, path: FrozenSet[str]) -> Optional[Term]:
    """
    A term along a growth path: the variables of path all equal to t, the others fixed.

    A factor of a fixed variable is a positive constant and is dropped. None if
    an exponent has a monomial that mixes variables of path with fixed ones
    (n*m with only n growing): its base would depend on the fixed value.
    """
    exps = []
    for p, q in term.exps:
        merged: Dict[Monomial, int] = {}
        for monomial, k in q:
            names = {x for x, _ in monomial}
            if not names & path:
                continue
            if not names <= path:
                return None
            renamed = frozenset([(_T, sum(e for _, e in monomial))])
            merged[renamed] = merged.get(renamed, 0) + k
        if merged:
            exps.append((p, frozenset(merged.items())))
    power = sum((q for x, q in term.powers if x in path), Fraction(0))
    log = sum((q for x, q in term.logs if x in path), Fraction(0))
    return Term(
        powers=frozenset([(_T, power)]) if power else frozenset(),
        logs=frozenset([(_T, log)]) if log else frozenset(),
        exps=frozenset(exps),
    )


def not_contained_in(f: FrozenSet[Term], g: FrozenSet[Term]) -> bool:
    """
    Whether f = O(g) is proven false, by a growth path.

    A path lets one variable grow alone, or all variables together, the others
    fixed; along it every term is a term of one variable t, and terms of one
    variable are totally ordered. If some term of f grows strictly faster than
    every term of g along a path, f/g is unbounded, so f is not O(g). This misses
    paths where variables grow at different rates: n*m is not O(n^2+m) (take
    m = n^2), but no such path shows it.
    """
    names = sorted(set().union(*(term_variables(t) for t in f | g)))
    paths = [frozenset([x]) for x in names] + ([frozenset(names)] if len(names) > 1 else [])
    for path in paths:
        along_g = [_project(u, path) for u in g]
        if None in along_g:
            continue
        for t in f:
            along_t = _project(t, path)
            if along_t is not None and not any(term_le(along_t, u) for u in along_g):
                return True
    return False


def relation(f: FrozenSet[Term], g: FrozenSet[Term]) -> str:
    """How two normal forms relate: "equivalent", "lower", "higher", "incomparable" or "unknown" (see above)."""
    if f == g:
        return "equivalent"
    if contained_in(f, g) and not_contained_in(g, f):
        return "lower"
    if contained_in(g, f) and not_contained_in(f, g):
        return "higher"
    if not_contained_in(f, g) and not_contained_in(g, f):
        return "incomparable"
    return "unknown"


# ===========================================================================
# 6. Registry
# ===========================================================================
#
# A class is a template over metavariables (alpha, beta, ... stand for any
# distinct variables) with a stable id; result files store ids, so an id is
# never renumbered or reused. Every template is a normal form. An expression
# belongs to a class if some injective assignment of its variables to the
# metavariables gives the template its normal form.

PARSE_ERROR_ID = -1   # the text does not follow GRAMMAR (or there is no answer)
UNSUPPORTED_ID = -2   # it follows GRAMMAR but is unsupported: outside F, log(1), or beyond the limits of R2
OTHER_ID = 0          # a legal expression that matches no class

# The variables the templates are compared with: the first metavariable of every
# template is n, the second m, the third k.
_SHARED_VARIABLES = ("n", "m", "k")
_GREEK = ("α", "β", "γ")


@dataclass(frozen=True)
class ComplexityClass:
    """
    One class of the registry.

    Attributes:
        id: a stable integer id >= 1.
        template: a function of the metavariables to the class written in
            GRAMMAR, e.g. lambda alpha, beta: f"O({alpha}+{beta}*log({beta}))".
    """

    id: int
    template: Callable[..., str]

    @cached_property
    def n_variables(self) -> int:
        """The number of metavariables of the template."""
        return len(inspect.signature(self.template).parameters)

    @cached_property
    def normal_form(self) -> FrozenSet[Term]:
        """The normal form of the template with n, m, k for its metavariables."""
        return _instantiate(self.id, _SHARED_VARIABLES[:self.n_variables])

    @property
    def label(self) -> str:
        """The template with Greek letters for its metavariables, e.g. "O(α+β*log(β))"."""
        return self.template(*_GREEK[:self.n_variables])


# Ids 1-19: the classes of the ground-truth labels; 21-28: frequent in model answers; 29-37: textbook classes, for
# future use.
_CLASS_LIST = [
    ComplexityClass(1, lambda: "O(1)"),
    ComplexityClass(2, lambda alpha: f"O(log({alpha}))"),
    ComplexityClass(4, lambda alpha: f"O({alpha})"),
    ComplexityClass(5, lambda alpha: f"O({alpha}*log({alpha}))"),
    ComplexityClass(7, lambda alpha: f"O({alpha}^2)"),
    ComplexityClass(11, lambda alpha, beta: f"O({alpha}+{beta})"),
    ComplexityClass(12, lambda alpha, beta: f"O({alpha}*{beta})"),
    ComplexityClass(14, lambda alpha, beta: f"O({alpha}+{beta}*log({beta}))"),
    ComplexityClass(15, lambda alpha, beta: f"O({alpha}*log({alpha})+{beta}*log({beta}))"),
    ComplexityClass(19, lambda alpha, beta: f"O({alpha}^2+{beta}^2)"),
    ComplexityClass(21, lambda alpha: f"O({alpha}^(1/2))"),
    ComplexityClass(22, lambda alpha: f"O({alpha}^3)"),
    ComplexityClass(23, lambda alpha, beta: f"O({alpha}*{beta}^2)"),
    ComplexityClass(24, lambda alpha, beta: f"O({alpha}*log({beta}))"),
    ComplexityClass(25, lambda alpha, beta: f"O({alpha}*{beta}*log({alpha}))"),
    ComplexityClass(26, lambda alpha, beta: f"O(log({alpha})+log({beta}))"),
    ComplexityClass(27, lambda alpha, beta, gamma: f"O({alpha}*{beta}+{alpha}*{gamma})"),
    ComplexityClass(28, lambda alpha: f"O(log({alpha})^2)"),
    ComplexityClass(29, lambda alpha: f"O(2^{alpha})"),
    ComplexityClass(30, lambda alpha: f"O({alpha}*2^{alpha})"),
    ComplexityClass(31, lambda alpha: f"O({alpha}^2*2^{alpha})"),
    ComplexityClass(32, lambda alpha: f"O(3^{alpha})"),
    ComplexityClass(33, lambda alpha: f"O({alpha}^2*log({alpha}))"),
    ComplexityClass(34, lambda alpha: f"O({alpha}*log({alpha})^2)"),
    ComplexityClass(35, lambda alpha: f"O({alpha}^(3/2))"),
    ComplexityClass(36, lambda alpha, beta: f"O({alpha}*log({alpha})+{beta}*log({alpha}))"),
    ComplexityClass(37, lambda alpha, beta, gamma: f"O({alpha}*{beta}*{gamma})"),
]

COMPLEXITY_CLASSES: Dict[int, ComplexityClass] = {c.id: c for c in _CLASS_LIST}


@lru_cache(maxsize=None)
def _instantiate(class_id: int, names: Tuple[str, ...]) -> FrozenSet[Term]:
    """The normal form of a class template with these variables for its metavariables."""
    return normal_form(parse(COMPLEXITY_CLASSES[class_id].template(*names)))


def _match_class(c: ComplexityClass, form: FrozenSet[Term], names: Tuple[str, ...]) -> Optional[Tuple[str, ...]]:
    """
    The variables filling the metavariables of class c so that its template has this normal form, or None.

    Every injective assignment of the expression's variables (names) is tried;
    of several (a symmetric template such as O(α+β)), the alphabetically first
    is kept, so the result is deterministic.
    """
    if c.n_variables != len(names):
        return None
    return min((p for p in itertools.permutations(names) if _instantiate(c.id, p) == form), default=None)


def _check_registry() -> Dict[Tuple[int, int], str]:
    """
    Check the registry and return the relation between every ordered pair of classes.

    Checks that every template is a normal form (each of its written terms is
    one term of its normal form, nothing merged or dropped), that no two
    classes are the same up to renaming, and that the classes' order is a
    strict partial order: no two classes equivalent, and "lower" transitively
    closed. The templates are compared under one binding: their first
    metavariable is n, the second m, the third k.

    Raises:
        RuntimeError: if a check fails.
    """
    for c in _CLASS_LIST:
        node = parse(c.template(*_SHARED_VARIABLES[:c.n_variables]))
        written = frozenset().union(*(f_term_terms(t) for t in _args(node, Add)))
        if len(written) != len(_args(node, Add)) or written != c.normal_form:
            raise RuntimeError(f"the template of class {c.id}, {c.label}, is not a normal form")
    for a, b in itertools.combinations(_CLASS_LIST, 2):
        if _match_class(a, b.normal_form, _SHARED_VARIABLES[:b.n_variables]) is not None:
            raise RuntimeError(f"classes {a.id} and {b.id} are the same class")
    relations = {(a.id, b.id): relation(a.normal_form, b.normal_form)
                 for a, b in itertools.permutations(_CLASS_LIST, 2)}
    lower = {pair for pair, r in relations.items() if r == "lower"}
    for (a, b), r in relations.items():
        if r == "equivalent":
            raise RuntimeError(f"classes {a} and {b} are equivalent")
    for a, b in lower:
        for c in COMPLEXITY_CLASSES:
            if (b, c) in lower and (a, c) not in lower:
                raise RuntimeError(f"the order of the classes is not transitive: {a} < {b} < {c}, but not {a} < {c}")
    return relations


# _CLASS_RELATIONS[(a, b)] is relation(template a, template b) under the shared
# binding, e.g. (4, 7): "lower", O(α) below O(α^2); (12, 19): "lower" by the
# cross-term lemma; (7, 12): "incomparable", O(α^2) vs O(α*β).
_CLASS_RELATIONS: Dict[Tuple[int, int], str] = _check_registry()

# The strict partial order of the classes: (a, b) in CLASS_ORDER iff O(template a) < O(template b) is proven.
CLASS_ORDER: FrozenSet[Tuple[int, int]] = frozenset(pair for pair, r in _CLASS_RELATIONS.items() if r == "lower")


# ===========================================================================
# 7. Public API
# ===========================================================================

@dataclass(frozen=True)
class Complexity:
    """
    A classified complexity expression, e.g. an LLM answer or a ground-truth label.

    Attributes:
        class_id: the id of the matching class, OTHER_ID (0) if legal but of no
            class, PARSE_ERROR_ID (-1) or UNSUPPORTED_ID (-2).
        variables: the variables filling the class's metavariables, in order,
            e.g. ("x", "q") for O(x+q*log(q)) as class 14 O(α+β*log(β)); for
            OTHER_ID, the variables used, sorted; empty if not legal.
        expression: the normal form, printed, e.g. "O(q*log(q)+x)"; None if not legal.
        error: why the text is not legal; None if it is.
        normal_form: the normal form; None if not legal.
    """

    class_id: int
    variables: Tuple[str, ...]
    expression: Optional[str]
    error: Optional[str] = None
    normal_form: Optional[FrozenSet[Term]] = field(default=None, repr=False, compare=False)

    @property
    def is_legal(self) -> bool:
        """Whether the text was parsed and normalized (a class or OTHER_ID)."""
        return self.class_id >= 0

    def same_as(self, other: "Complexity") -> bool:
        """
        Whether two complexities are the same: both legal, with identical normal forms.

        So O(n*m) is the same as O(m*n) and O(n^2+n) as O(n^2), but O(n) is not
        the same as O(m). A complexity that is not legal is the same as nothing.
        """
        return self.is_legal and other.is_legal and self.normal_form == other.normal_form

    def to_dict(self) -> dict:
        """The JSON form stored in results files: class_id, variables and expression."""
        return {"class_id": self.class_id, "variables": list(self.variables), "expression": self.expression}


def classify(text: Optional[str]) -> Complexity:
    """
    Parse, normalize and classify an expression written in GRAMMAR. Never raises.

    Args:
        text: the expression, e.g. an LLM answer "O(x+q*log(q))"; None or "" is an empty answer.

    Returns:
        A Complexity: a class and the variables filling it; OTHER_ID and the
        variables used; or PARSE_ERROR_ID / UNSUPPORTED_ID with .error saying why.
    """
    if not text:
        return Complexity(PARSE_ERROR_ID, (), None, "empty answer")
    try:
        node = parse(text)
    except ParseError as e:
        return Complexity(PARSE_ERROR_ID, (), None, str(e))
    try:
        form = normal_form(node)
    except UnsupportedError as e:
        return Complexity(UNSUPPORTED_ID, (), None, str(e))
    expression = form_text(form)
    names = tuple(sorted(set().union(*(term_variables(t) for t in form))))
    for c in _CLASS_LIST:
        filling = _match_class(c, form, names)
        if filling is not None:
            return Complexity(c.id, filling, expression, None, form)
    return Complexity(OTHER_ID, names, expression, None, form)


def compare(a: Complexity, b: Complexity) -> str:
    """
    How two legal complexities relate: "equivalent", "lower", "higher", "incomparable" or "unknown" (see relation).

    Raises:
        ValueError: if a or b is not legal.
    """
    if not (a.is_legal and b.is_legal):
        raise ValueError("only legal complexities can be compared")
    return relation(a.normal_form, b.normal_form)
