# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Problem Complexity Prediction task: given a competitive programming problem
description, the model answers with the best time or space complexity that a
solution to the problem can achieve, written in the complexity grammar
(src/complexity/complexity_classes.py). No solution code is shown.

The ground truth is the best known complexity: the lowest label among the
problem's human solutions in the cleaned test set. Expects the best-complexity
test sets (data/round_2/problem_{time,space}_complexity_test_set.jsonl): one row per
problem, whose description ends with a "Variables for the complexity:" list and
whose best label is written in the grammar with those variables.

The module has three parts:

1. Prompt      PROMPT_TEMPLATES: one prompt for time and one for space (instructions,
               conventions, answer format), built from shared parts.
2. Comparison  compare_to_best(): how an answer relates to the best known complexity.
3. Task        ProblemComplexityPredictionTask: the problems, the prompt and the scoring.
"""

from typing import Any, List

from src.complexity.complexity_classes import (
    ANSWER_FORMAT_INSTRUCTIONS,
    PARSE_ERROR_ID,
    UNSUPPORTED_ID,
    Complexity,
    classify,
    compare,
)
from src.tasks.base_task import (
    TINY_PROBLEMS,
    ComplexityPredictionTask,
    Example,
    clean_answer,
)
from src.tasks.utils import batch_duplicate

# ===========================================================================
# 1. Prompt
# ===========================================================================

# One prompt for time and one for space, so that each states only the
# conventions that apply to it. Both are assembled from the parts below, and
# the parts they share are the same text in both.

_INTRO = (
    "Provide the best {time_or_space} complexity that a Python solution to the following competitive programming question can achieve.\n"
    "When analyzing the complexity of an algorithm, consider the worst-case scenario where all possible input combinations are tried, given the following conditions: "
    "1. the inputs must adhere to the specified data types of the problem; "
    "2. the inputs should not cause the code to crash or exit on an exception; "
    "3. the inputs may be larger than the size limits given in the problem statement, but satisfy all its other constraints, "
    "for example on the signs of values or on orderings between them (such as a ≤ n). "
    "You can take advantage of Python-specific optimizations provided by the underlying CPython interpreter or compiler to achieve the desired complexity, and you must account for them when analyzing the complexity.\n"
    "Here is the programming question: {description}.\n"
    "Please ignore any constraints on the input sizes that may have been previously mentioned in the problem description. Compute the big-O complexity as if inputs can be as large as possible.\n"
    "Follow these conventions:\n"
)

_FIXED_COUNTS = (
    "- Some listed variables may be counts that the input format fixes, such as the number of integers on each line. "
    "Treat such a count as a constant: a solution can read exactly that many values (for example a, b, c = map(int, input().split())).\n"
)

_TIME_CONVENTIONS = (
    "- Reading the input is free: reading it with input() takes no time. "
    "Only what the solution does with the input counts. For example, s = input() followed by a loop over s takes time proportional to the length of s.\n"
    "- Arithmetic operations and comparisons on numbers (integers or floating-point) take constant time, whatever their values.\n"
    + _FIXED_COUNTS +
    "- If the input contains several test cases, the time covers all test cases, so it grows with the number of test cases when work is repeated for each of them.\n"
)

_SPACE_CONVENTIONS = (
    "- The input itself is free: the strings returned by input() take no memory. "
    "Only what the solution does with the input counts. For example, s = input() followed by a loop over s that updates a counter takes constant memory, "
    "while a = list(map(int, input().split())) takes memory proportional to the number of values, because it builds a new list.\n"
    "- Printed output is free too: printing a value takes no memory. "
    "Only the data the solution keeps counts, for example a list or a string of answers built before it is printed.\n"
    "- A number (integer or floating-point) takes constant memory, whatever its value. "
    "For example, a counter or an index that goes up to n uses constant memory, not memory proportional to log(n).\n"
    + _FIXED_COUNTS +
    "- If the input contains several test cases, memory freed or reused from one test case to the next is counted once; "
    "memory kept across test cases (for example all answers stored before printing) grows with the number of test cases.\n"
)

_ANSWER = (
    "{answer_format}"
    "Output only the big-O {time_or_space} complexity expression, no explanation needed, no other words needed.\n"
)

PROMPT_TEMPLATES = {
    "time": _INTRO + _TIME_CONVENTIONS + _ANSWER,
    "space": _INTRO + _SPACE_CONVENTIONS + _ANSWER,
}


# ===========================================================================
# 2. Comparison
# ===========================================================================

def compare_to_best(predicted: Complexity, best: Complexity) -> str:
    """
    How a predicted complexity relates to the best known one.

    Args:
        predicted: the model's answer.
        best: the best known complexity of the problem.

    Returns:
        "parse error" (the answer is not in the grammar), "unsupported" (it is
        in the grammar but outside the fragment F), or the relation proven by
        compare(): "equivalent" (the same normal form), "lower" (grows strictly
        slower than the best known: the model claims a better solution exists),
        "higher" (grows strictly faster), "incomparable" (proven that neither
        is O() of the other, e.g. different variables) or
        "unknown" (no relation proven).
    """
    if predicted.class_id == PARSE_ERROR_ID:
        return "parse error"
    if predicted.class_id == UNSUPPORTED_ID:
        return "unsupported"
    return compare(predicted, best)


# ===========================================================================
# 3. Task
# ===========================================================================

class ProblemComplexityPredictionTask(ComplexityPredictionTask):
    """
    Single-turn task asking a model for the best time or space complexity achievable for a problem.

    Each problem becomes one prompt (PROMPT_TEMPLATES[time_or_space]); the model's answer is
    classified with the complexity grammar and compared exactly with the
    problem's best known complexity ({time_or_space}_complexity_best_known).
    """

    name = "problem_complexity_prediction"

    def select(self, examples: List[Example]) -> List[Example]:
        """
        Select the problems to evaluate and repeat each one n_samples times.

        Args:
            examples: all problems of the test set (one row per problem).

        Returns:
            The problems (with tiny, only the first TINY_PROBLEMS), each
            repeated n_samples times with a "sample" index for pass@k.
        """
        if self.tiny:
            examples = examples[:TINY_PROBLEMS]
        return batch_duplicate(examples, self.n_samples)

    def build_prompt(self, example: Example) -> str:
        """
        Args:
            example: a problem with "description".

        Returns:
            The full prompt: instructions, problem description (ending with its
            variables list) and the answer format (grammar and variable rules).
        """
        return PROMPT_TEMPLATES[self.time_or_space].format(
            time_or_space=self.time_or_space,
            description=example["description"],
            answer_format=ANSWER_FORMAT_INSTRUCTIONS,
        )

    def evaluate(self, answer: str, example: Example) -> dict[str, Any]:
        """
        Score the model's answer against the problem's best known complexity.

        The whole answer, after removing any <think>...</think> block, must be
        one expression in the complexity grammar; nothing is searched for inside
        free text. It is correct iff its normal form is identical to the best
        known complexity's (Complexity.same_as).

        Args:
            answer: the model's answer, exactly as returned.
            example: the problem the prompt was built from.

        Returns:
            The result row saved to the results file (the runner adds "dialog"
            and "raw"): pass_at_1 (100 or 0), the model's answer exactly as
            returned (answer), the predicted and best known complexities
            (class_id, variables, expression, the latter the normal form), why
            the answer is a parse error or unsupported (predicted_parse_error),
            how the prediction compares with the best known complexity
            (compare_to_best), and problem metadata.

        Raises:
            AssertionError: if the best known complexity is not a legal complexity (in the fragment F).
        """
        predicted = classify(clean_answer(answer))

        truth_label = example[f"{self.time_or_space}_complexity_best_known"]
        truth = classify(truth_label)
        assert truth.is_legal, f"best known complexity {truth_label!r} is not a legal complexity"

        return {
            "pass_at_1": 100.0 * int(predicted.same_as(truth)),
            "answer": answer,
            "predicted_complexity": predicted.to_dict(),
            "predicted_parse_error": predicted.error,
            "true_complexity": truth.to_dict(),
            "predicted_vs_best": compare_to_best(predicted, truth),
            "known_complexities": example[f"{self.time_or_space}_complexity_known"],
            "best_solution_ids": example["best_solution_ids"],
            "problem_name": example["problem_name"],
            "problem_id": example["problem_id"],
            "mirror_problem_ids": example["mirror_problem_ids"],
        }
