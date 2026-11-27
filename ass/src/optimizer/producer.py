from typing import Tuple
from typing import List

from . import Optimizer
from . import Vec
from . import FitnessCallable


class OptimizerProducer(object):
    def __init__(
        self,
        _optimizer: Optimizer,
        _fitness_function: FitnessCallable,
        _eval_budget: int,
        _termination_criteria: int,
    ):
        self.optimizer = _optimizer
        self.fitness_function = _fitness_function
        self.eval_budget = _eval_budget
        self.termination_criteria = _termination_criteria

    def optimize(self) -> Tuple[Vec, float, int, List]:

        plt_fitness_data = []
        xb: Vec = None
        fb: float = float("-inf")
        fitness_evals = 0

        def fitness_function_wrapper(*args, **kwargs) -> int:
            nonlocal fitness_evals
            fitness_evals += 1
            return self.fitness_function(*args, **kwargs)

        while fitness_evals < self.eval_budget and fb < self.termination_criteria:
            xb, fb = self.optimizer.get_best(xb, fb, fitness_function_wrapper)
            plt_fitness_data.append((fitness_evals, fb))

        return (xb, fb, fitness_evals, plt_fitness_data)
