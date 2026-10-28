"""
The two tasks of ComplexityInspector(Bench) and the evaluation harness that runs them.

Modules:
    code_complexity_prediction     code complexity prediction (description + solution)
    problem_complexity_prediction  problem complexity prediction (description only)
    base_task, utils               the base task class and the pass@k helpers
    runner                         running a task: examples, requests, result rows, metrics
    eval                           the command-line entry point of the harness
    metrics/                       per-problem scores and analyses of finished runs
"""
