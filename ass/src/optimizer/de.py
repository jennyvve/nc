from typing import Tuple

from numpy.random import randint
from numpy.random import uniform
from numpy.random import shuffle
from numpy import arange
from numpy import empty
from numpy import full


from . import Optimizer
from . import Vec
from . import FitnessCallable


class OptimizerDE(Optimizer):
    def __init__(
        self,
        _population_size: int,
        _bounds: Tuple[float, float],
        _scaling_factor: Tuple[float, float],
        _crossover_rate: float,
        _orde: int,
        _use_best: bool,
        *args,
        **kwargs,
    ):
        if (_orde * 2 + 1) >= _population_size:
            raise AttributeError("Orde is too high for the current population size.")
        if (
            not (0.0 < _scaling_factor[0] < 2.0)
            or not (0.0 < _scaling_factor[1] < 2.0)
            or _scaling_factor[0] == 1.0
            or _scaling_factor[1] == 1.0
            or not _scaling_factor[0] < _scaling_factor[1]
        ):
            raise AttributeError("Scaling factor should be in [0, 2)\\{1}")
        if not (0.0 < _crossover_rate < 1.0):
            raise AttributeError("Crossover rate should be in (0, 1)")
        if _population_size < 4:
            raise AttributeError("The population size must be >= 4.")

        super().__init__(*args, **kwargs)
        self.population_size = _population_size
        self.scaling_factor = _scaling_factor
        self.crossover_rate = _crossover_rate
        self.orde = _orde
        self.use_best = _use_best
        self.bounds = _bounds
        self.population = uniform(
            _bounds[0], _bounds[1], size=(_population_size, self.solution_dimension)
        )
        self.permutations = arange(_population_size)
        self.offspring = empty((_population_size, self.solution_dimension))
        self.fitness_values = full(_population_size, float("-inf"))

    def mutate(self, _xb: Vec):
        shuffle(self.permutations)
        scaling_factor = uniform(self.scaling_factor[0], self.scaling_factor[1])
        for i in range(self.population_size):
            self.offspring[i] = (
                _xb.copy()
                if self.use_best and _xb is not None
                else self.population[self.permutations[i]].copy()
            )
            for j in range(self.orde):
                x2 = self.population[
                    self.permutations[(i + 1 + j * 2) % self.population_size]
                ].copy()
                x3 = self.population[
                    self.permutations[(i + 2 + j * 2) % self.population_size]
                ].copy()
                self.offspring[i] += (x2 - x3) * scaling_factor

    def selection(
        self, _xb: Vec, _fb: float, _fitness_function: FitnessCallable
    ) -> Tuple[Vec, float]:
        for i in range(self.population_size):
            if self.fitness_values[i] <= (f := _fitness_function(self.offspring[i])):
                self.fitness_values[i] = f
                self.population[i] = self.offspring[i].copy()
                if _fb <= f:
                    _fb = f
                    _xb = self.offspring[i].copy()
        return (_xb, _fb)

    def crossover(self):
        for i in range(self.population_size):
            random_j = randint(self.solution_dimension)
            for j in range(self.solution_dimension):
                if not (uniform(0, 1) <= self.crossover_rate or random_j == j):
                    # offspring already contains the mutated vector,
                    self.offspring[i][j] = self.population[i][j].copy()

    def get_best(
        self, _xb: Vec, _fb: float, _fitness_function: FitnessCallable
    ) -> Tuple[Vec, float]:
        self.mutate(_xb)
        self.crossover()
        return self.selection(_xb, _fb, _fitness_function)
