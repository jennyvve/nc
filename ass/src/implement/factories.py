from optimizer import OptimizerPSOConstricted
from optimizer import OptimizerProducer
from optimizer import OptimizerDE

from .problem import GymProblem

from typing import Tuple


def factory_producer_pso(
    eval_budget: int,
    termination_criteria: int,
    pipe_gap: int,
    n_lidar: int,
    population_size: int,
    bounds: Tuple[float, float],
    phi_1: int,
    phi_2: int,
):
    problem = GymProblem(
        use_lidar=True,
        n_lidar=n_lidar,
        pipe_gap=pipe_gap,
        reward_limit=termination_criteria,
    )
    optimizer = OptimizerPSOConstricted(
        population_size,
        bounds,
        phi_1,
        phi_2,
        n_lidar * 2,
    )
    return OptimizerProducer(
        optimizer,
        problem.show_machine,
        eval_budget,
        termination_criteria,
    )


def factory_producer_de(
    eval_budget: int,
    termination_criteria: int,
    pipe_gap: int,
    n_lidar: int,
    population_size: int,
    bounds: Tuple[float, float],
    scaling_factor: int,
    cross_over_rate: int,
    orde: int,
    use_best: bool,
):
    problem = GymProblem(
        use_lidar=True,
        n_lidar=n_lidar,
        pipe_gap=pipe_gap,
        reward_limit=termination_criteria,
    )
    optimizer = OptimizerDE(
        population_size,
        bounds,
        scaling_factor,
        cross_over_rate,
        orde,
        use_best,
        n_lidar * 2,
    )
    return OptimizerProducer(
        optimizer,
        problem.show_machine,
        eval_budget,
        termination_criteria,
    )
