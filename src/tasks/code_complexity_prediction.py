# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Code complexity prediction: given a problem description and a human solution,
the model answers with the solution's time or space complexity, written in the
complexity grammar (src/complexity/complexity_classes.py).

Expects the cleaned test sets (data/round_2/), whose descriptions end with a
"Variables for the complexity:" list and whose labels are written in the grammar
with those variables.

The module has two parts:

1. Prompt  PROMPT_TEMPLATES: one prompt for time and one for space (instructions,
           conventions, answer format), built from shared parts.
2. Task    CodeComplexityPredictionTask: the examples, the prompt and the scoring.
"""

from typing import Any, List

from src.complexity.complexity_classes import (
    ANSWER_FORMAT_INSTRUCTIONS,
    classify,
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
    "Provide the {time_or_space} complexity for the following competitive programming question and corresponding solution.\n"
    "When analyzing the complexity of an algorithm, consider the worst-case scenario where all possible input combinations are tried, given the following conditions: "
    "1. the inputs must adhere to the specified data types of the problem; "
    "2. the inputs should not cause the code to crash or exit on an exception; "
    "3. the inputs may be larger than the size limits given in the problem statement, but satisfy all its other constraints, "
    "for example on the signs of values or on orderings between them (such as a ≤ n), except the fixed counts described in the conventions below. "
    "You can take advantage of Python-specific optimizations provided by the underlying CPython interpreter or compiler to achieve the desired complexity, and you must account for them when analyzing the complexity.\n"
    "Here is the programming question: {description}.\n"
    "Here is the corresponding Python solution: {solution_code}.\n"
    "Please ignore any constraints on the input sizes that may have been previously mentioned in the problem description. Compute the big-O complexity as if inputs can be as large as possible.\n"
    "Follow these conventions:\n"
)

_FIXED_COUNTS = (
    "- Some listed variables may be counts that the input format fixes, such as the number of integers on each line. "
    "Such a count is a constant if the code reads exactly that many values (for example a, b, c = map(int, input().split())), "
    "and a variable if the code reads the whole line into a list and processes all of it, since a line of the input may contain more values than the format says.\n"
)

_TIME_CONVENTIONS = (
    "- Reading the input is free: reading it with input() takes no time. "
    "Only what the code does with the input counts. For example, s = input() followed by a loop over s takes time proportional to the length of s.\n"
    "- Arithmetic operations and comparisons on numbers (integers or floating-point) take constant time, whatever their values.\n"
    + _FIXED_COUNTS +
    "- If the input contains several test cases, the time covers all test cases, so it grows with the number of test cases when work is repeated for each of them.\n"
)

_SPACE_CONVENTIONS = (
    "- The input itself is free: the strings returned by input() take no memory. "
    "Only what the code does with the input counts. For example, s = input() followed by a loop over s that updates a counter takes constant memory, "
    "while a = list(map(int, input().split())) takes memory proportional to the number of values, because it builds a new list.\n"
    "- Printed output is free too: printing a value takes no memory. "
    "Only the data the code keeps counts, for example a list or a string of answers built before it is printed.\n"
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
# 2. Task
# ===========================================================================

class CodeComplexityPredictionTask(ComplexityPredictionTask):
    """
    Single-turn task asking a model for the time or space complexity of a human solution.

    Each test-set example becomes one prompt (PROMPT_TEMPLATES[time_or_space]); the model's
    answer is classified with the complexity grammar and compared exactly with
    the example's ground-truth label ({time_or_space}_complexity_inferred).
    """

    name = "code_complexity_prediction"

    def select(self, examples: List[Example]) -> List[Example]:
        """
        Select the examples to evaluate and repeat each one n_samples times.

        Args:
            examples: all examples of the test set.

        Returns:
            The examples that have public tests (with tiny, only those of the
            first TINY_PROBLEMS problems), each repeated n_samples times with a
            "sample" index for pass@k.
        """
        examples_with_tests = [
            ex
            for ex in examples
            if len(ex["tests"]["public_tests"]) > 0
        ]
        if self.tiny:
            # Keep whole problems: score_code_run.py needs every solution of a problem
            kept_problem_ids = list(dict.fromkeys(ex["problem_id"] for ex in examples_with_tests))
            kept_problem_ids = set(kept_problem_ids[:TINY_PROBLEMS])
            examples_with_tests = [ex for ex in examples_with_tests if ex["problem_id"] in kept_problem_ids]
        return batch_duplicate(examples_with_tests, self.n_samples)

    def build_prompt(self, example: Example) -> str:
        """
        Args:
            example: a test-set example with "description" and "solution_code".

        Returns:
            The full prompt: instructions, problem description (ending with its
            variables list), solution and the answer format (grammar and
            variable rules).
        """
        return PROMPT_TEMPLATES[self.time_or_space].format(
            time_or_space=self.time_or_space,
            description=example["description"],
            solution_code=example["solution_code"],
            answer_format=ANSWER_FORMAT_INSTRUCTIONS,
        )

    def evaluate(self, answer: str, example: Example) -> dict[str, Any]:
        """
        Score the model's answer against the ground-truth label.

        The whole answer, after removing any <think>...</think> block, must be
        one expression in the complexity grammar; nothing is searched for inside
        free text. It is correct iff its normal form is identical to the
        ground truth's (Complexity.same_as).

        Args:
            answer: the model's answer, exactly as returned.
            example: the test-set example the prompt was built from.

        Returns:
            The result row saved to the results file (the runner adds "dialog"
            and "raw"):
                pass_at_1: 100 if correct, 0 otherwise;
                answer: the model's answer exactly as returned;
                predicted_complexity, true_complexity: the answer and the label,
                    classified ({class_id, variables, expression}, where
                    expression is the normal form, None if not legal; class_id
                    -1 is a parse error and -2 unsupported);
                predicted_parse_error: why the answer is a parse error or
                    unsupported, None if legal;
                problem_id, problem_name: the problem;
                solution_id: the solution, with "_<sample index>" appended.

        Raises:
            AssertionError: if the ground-truth label is not a legal complexity (in the fragment F).
        """
        predicted = classify(clean_answer(answer))

        truth_label = example[f"{self.time_or_space}_complexity_inferred"]
        truth = classify(truth_label)
        assert truth.is_legal, f"ground truth {truth_label!r} is not a legal complexity (expected the cleaned test sets in data/round_2/)"

        return {
            "pass_at_1": 100.0 * int(predicted.same_as(truth)),
            "answer": answer,
            "predicted_complexity": predicted.to_dict(),
            "predicted_parse_error": predicted.error,
            "true_complexity": truth.to_dict(),
            "problem_id": example["problem_id"],
            "problem_name": example["problem_name"],
            "solution_id": example["solution_id"] + "_" + str(example["sample"]),
        }
