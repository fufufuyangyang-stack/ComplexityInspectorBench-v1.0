# Complexity expressions (`src/complexity`)

[complexity_classes.py](complexity_classes.py) defines what a legal answer is, when two answers are the same
complexity, and how complexities compare. The tasks use it to score answers, and the data cleaning used it to
check labels and pick the best known complexity of a problem. This page is the theory behind it.

## The seven sections of the module

| Section | Main names | Role |
|---|---|---|
| 1. Grammar | `GRAMMAR`, `ANSWER_FORMAT_INSTRUCTIONS` | the grammar of answers, and the text that shows it to the model |
| 2. Parser | `tokenize`, `Parser`, `parse`, `ParseError` | the lexer (one regular expression) and a recursive-descent parser building an AST of `Int`, `Frac`, `Var`, `Add`, `Mul`, `Pow`, `Log` |
| 3. Fragment | `is_f_expr` … `is_var_power`, `fragment_error` | the fragment F of supported expressions, one function per rule |
| 4. Normalization | `Term`, `normal_form`, `form_text` | the five passes, from an expression of F to its normal form |
| 5. Comparison | `term_le`, `contained_in`, `not_contained_in`, `relation` | proven containment and non-containment between normal forms |
| 6. Registry | `COMPLEXITY_CLASSES`, `CLASS_ORDER` | the classes (templates over metavariables) and their order |
| 7. Public API | `classify`, `Complexity`, `compare` | what the tasks and scripts use |

## Outcomes of a text

| Outcome | Id | When |
|---|---|---|
| parse error | `-1` | the text does not follow `GRAMMAR` (or there is no answer) |
| unsupported | `-2` | it follows `GRAMMAR`, but is outside F, contains `log(1)`, or has a value beyond the limits of rule R2 |
| other | `0` | legal, and matches no class |
| a class | `>= 1` | legal, and matches that class |

## Syntax

- **The grammar** (`GRAMMAR`) is shown to the model in the prompt, so changing its text is a new prompt version.
  Whitespace is skipped anywhere (a convention: the grammar has none).
- **The AST** mirrors the grammar. Sums and products are big associative nodes: `a+(b+c)` and `(a+b)+c` are one
  sum of three terms, in the order written (associativity, an exact identity). Other parentheses only group:
  `n*(m+k)` is a product with a sum inside. `^` groups to the left (`2^n^2` is `(2^n)^2`) and is never
  flattened. Numbers keep their text: `(4/2)` is a fraction, never the integer 2.

## The fragment F

The model is shown the whole grammar; the scorer supports its fragment F, checked on the AST **by token**
(`<positive integer>` is a written integer, `<positive rational>` a written fraction):

```
<F-expr>         ::= <F-expr> + <F-term> | <F-term>
<F-term>         ::= <F-term> * <F-factor> | <F-factor>
<F-factor>       ::= <var-poly-power> | <log-power> | <exp-atom> | <positive integer> | <positive rational>
<exp-atom>       ::= <positive integer> ^ <var-poly>
<log-power>      ::= log(<var-poly>) | log(<var-poly>) ^ <positive integer> | log(<var-poly>) ^ <positive rational>
<var-poly-power> ::= <var-poly> | <var-poly> ^ <positive integer> | <var-poly> ^ <positive rational>
<var-poly>       ::= <var-poly> + <var-factor> | <var-factor>
<var-factor>     ::= <var-factor> * <var-power> | <var-power>
<var-power>      ::= <variable> | <variable> ^ <positive integer> | <positive integer>
```

E.g. `O(n^2+2*n+1)`, `O((n+m)^(1/2))`, `O(log(n*m+1)^2)`, `O(6^(n+1))` and `O(n*(m+k))` are in F;
`O(log(log(n)))`, `O(n^m)`, `O((3/2)^n)`, `O(2^(n^(1/2)))`, `O((2^n)^(1/2))`, `O(n*(k+log(n)))` and
`O(log(n^(4/2)))` are not, and are unsupported with the reason, e.g.
`outside the fragment F: log(log(n)): the argument of a log is not a var-poly`. Every label of the test sets is
in F; of the 1,990 distinct answers in the round-2 results, 702 are in F, 35 unsupported and 1,253 parse errors.

## Semantics

An expression denotes a positive function of all the variables of the two expressions compared; variables are
positive integers that grow independently.

- **Numerical equivalence:** equal for all values of the variables.
- **Containment:** f = O(g) iff f <= C*g once every variable is at least some N (the usual definition with
  several variables; Howell, "On Asymptotic Notation with Multiple Variables", 2008, discusses its limits).
- **Asymptotic equivalence:** f = Θ(g) iff each is O of the other. An answer is correct iff its normal form is the
  label's.
- **Variables are never renamed**, which follows from the definition: `O(n)` and `O(m)` are different.

## Normalization

An expression of F is normalized in five passes, each on one level of F. The parts of a normal form are sets
and maps; they are sorted only to be printed.

| Pass | Works on | Rules |
|---|---|---|
| 1. Constants | every variable-free subtree: recognised, never evaluated | N1, R1, R2 |
| 2. Exponentials | each `<exp-atom>` c^Q | N5, N7, N6 |
| 3. Factors to sums | each `<var-poly-power>` and `<log-power>` | T4, T5, N4 |
| 4. Terms | each `<F-term>`: multiplied out | N2, N3 |
| 5. Expression | the `<F-expr>`: dominated terms dropped | T1, T2, N5, T3, T6 |

The 15 rules (T1 and T2 apply wherever a constant arises, so constants are never evaluated: `O(2^100000)` is
`O(1)`):

| Id | Rule | Example |
|---|---|---|
| N1 | constants: a variable-free subtree is a positive constant | `log(2)*(1/2)` -> 1 |
| N2 | distributivity | `n*(m+k)` -> `n*m + n*k` |
| N3 | like factors: the same base, exponents added | `n*n^2` -> `n^3`, `2^n*2^m` -> `2^(n+m)` |
| N4 | power of a term: exponents multiplied | `(n^2*m)^(1/2)` -> `n*m^(1/2)` |
| N5 | like terms: coefficients added (exact, in exponents) | `2^(n+n)` -> `2^(2*n)` |
| N6 | prime bases | `6^n` -> `2^n*3^n` |
| N7 | the constant term of an exponent is a constant factor | `2^(n+1)` -> `2*2^n` |
| T1 | constant factors dropped | `3*n` -> `n` |
| T2 | constant terms dropped (unless nothing else is left: `O(1)`) | `n+5` -> `n` |
| T3 | a term below another term dropped | `n^2+n` -> `n^2` |
| T4 | power of a sum, for every r > 0 | `(n+m)^2` -> `n^2+m^2` |
| T5 | log of a var-poly | `log(n*m+1)` -> `log(n)+log(m)` |
| T6 | cross terms (several variables): a term below the sum of others | `n*m+n^2+m^2` -> `n^2+m^2` |
| R1 | `log(1)` is unsupported (every other constant is positive) | `O(log(1)*n)` |
| R2 | limits: an integer in or as an exponent has at most 10 digits, an exponential base is at most 1000, a product has at most 10,000 terms multiplied out | `O(1001^n)` |

T4 holds because (a+b)^r <= 2^r (a^r+b^r) and a^r+b^r <= 2 (a+b)^r for a, b >= 0 and r > 0; T5 because a
var-poly P of the variables x1..xj lies between some xi and C*(x1...xj)^D; T6 by the diagonal lemma (every factor
of the term is a non-decreasing function of one variable, so the term is at most its value with all variables
replaced by the largest). With the congruence of Θ for +, * and powers, each pass keeps the expression Θ-equal;
only exponents are kept exact.

The normal form, printed in `GRAMMAR` (and itself in F, so normalizing it again gives it back):

```
<FN-expr>    ::= <FN-expr> + <FN-term> | <FN-term> | 1         (1 only on its own: O(1))
<FN-term>    ::= <FN-term> * <FN-factor> | <FN-factor>
<FN-factor>  ::= <variable> ^ q | log(<variable>) ^ q | <prime> ^ <exact-poly>   (q a positive rational, ^1 omitted)
<exact-poly> ::= <exact-poly> + <exact-term> | <exact-term>     (no constant term)
<exact-term> ::= <positive integer> * <monomial> | <monomial>
<monomial>   ::= <monomial> * <variable> ^ k | <variable> ^ k    (k a positive integer, ^1 omitted)
```

In a term each variable, log and prime appears once; in a sum no term is dominated. Factors are printed as the
powers of the variables (alphabetically), their logs, then the exponentials by prime; terms in text order.

## Comparison

`relation(f, g)` reports only what is proven:

- **equivalent:** the same normal form;
- **lower:** f = O(g) is proven (every term of f is 1, below a term of g, or caught by the cross-term lemma) and
  g = O(f) is proven false; **higher:** the reverse;
- **incomparable:** f = O(g) and g = O(f) are both proven false, e.g. `O(n)` and `O(m)`;
- **unknown:** anything else, e.g. `O(n*m)` and `O(n^2+m)`.

Terms are compared exactly: with the same exponentials, by (power, log power) of each variable,
lexicographically; with other exponentials, only when one variable is involved, by the highest power of n whose
integer bases differ (e.g. 8^n < 9^n: decided with correctly rounded logarithms and an error bound, so even
1000^(10-digit) bases are compared exactly). Non-containment is proven along growth paths: each variable growing
alone, the others fixed, and all variables growing together; along a path every term is a term of one variable.
So `O(k+q) < O(k*q)` (both grow) and `O(n) < O(n+m)` (m grows), but `O(n*m)` vs `O(n^2+m)` is unknown (it needs
m = n^2).

## What is guaranteed

- **One variable:** two expressions get the same normal form if and only if they are Θ-equivalent, and the order
  is total (never incomparable or unknown). Every term is Θ of n^a * log(n)^b * prod B_r^(n^r), these terms are totally ordered,
  and a sum is Θ of its largest term.
- **Several variables:** sound (no false "equivalent", "lower", "higher" or "incomparable"), deterministic and idempotent, but
  incomplete: Θ-equivalent expressions get the same normal form when every dominated term is below one term or
  caught by the cross-term lemma. The first gap is `O(n^2*m+n^3+n*m^2)`, whose term n^2*m is dominated by the
  others only in a weighted combination; it stays, and the expression is "unknown" against `O(n^3+n*m^2)`.
- **Numerically equal expressions** get the same normal form with one variable; with several, in the cases the
  domination test covers.

## Typical use

```python
from src.complexity.complexity_classes import classify, compare

answer = classify("O(2*n*log(n^2)+n)")
# Complexity(class_id=5, variables=('n',), expression='O(n*log(n))', error=None)
truth = classify("O(n*log(n))")
answer.same_as(truth)                                # True: scored as correct
compare(classify("O(m+n)"), classify("O(m^2+n)"))    # "lower"
compare(classify("O(m*n)"), classify("O(m^2+n^2)"))  # "lower" (cross-term lemma)
compare(classify("O(n^2)"), classify("O(m^2)"))      # "incomparable"
compare(classify("O(n*m)"), classify("O(n^2+m)"))    # "unknown"
classify("O(n log n)").error             # "expected ')', found 'log' at position 4 in 'O(n log n)'"
classify("O(log(log(n)))").class_id      # -2 (unsupported)
```

## The classes

A template is a function of metavariables (α, β, γ), which stand for any distinct variables. An expression
belongs to a class iff some injective assignment of its variables to the metavariables gives the template's
normal form, e.g. `O(x+q*log(q))` is class 14 with variables `(x, q)`. Every template is a normal form. Ids are
stable: never renumber or reuse one (the missing ids 3, 6, 8, 9, 10, 13, 16, 17, 18 and 20 belong to removed
classes; 16 was an alias of 15: `O((n+m)*log(n+m))` is class 15).

| Id | Template | Id | Template | Id | Template |
|---|---|---|---|---|---|
| 1 | `O(1)` | 19 | `O(α^2+β^2)` | 29 | `O(2^α)` |
| 2 | `O(log(α))` | 21 | `O(α^(1/2))` | 30 | `O(α*2^α)` |
| 4 | `O(α)` | 22 | `O(α^3)` | 31 | `O(α^2*2^α)` |
| 5 | `O(α*log(α))` | 23 | `O(α*β^2)` | 32 | `O(3^α)` |
| 7 | `O(α^2)` | 24 | `O(α*log(β))` | 33 | `O(α^2*log(α))` |
| 11 | `O(α+β)` | 25 | `O(α*β*log(α))` | 34 | `O(α*log(α)^2)` |
| 12 | `O(α*β)` | 26 | `O(log(α)+log(β))` | 35 | `O(α^(3/2))` |
| 14 | `O(α+β*log(β))` | 27 | `O(α*β+α*γ)` | 36 | `O(α*log(α)+β*log(α))` |
| 15 | `O(α*log(α)+β*log(β))` | 28 | `O(log(α)^2)` | 37 | `O(α*β*γ)` |

Ids 1-19 are the classes of the ground-truth labels; 21-28 are classes frequent in model answers; 29-37 are
textbook classes. At import, the module checks that every
template is a normal form, that no two classes are the same up to renaming, and that `CLASS_ORDER` (209 pairs,
the templates compared under one binding: the first metavariable is n, the second m, the third k) is a strict
partial order, transitively closed. An answer of no class is classified as `0` (other); its normal form is
still compared with the label, so its score does not depend on the registry.
