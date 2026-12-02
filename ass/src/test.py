from implement import factory_producer_de
from implement import factory_producer_pso
from implement import Tester

DEFAULT_EVAL_BUDGET = 512
DEFAULT_TERMINATION_CRITERIA = 1000
DEFAULT_PIPE_GAP = 110
DEFAULT_POPULATION_SIZE = 128
DEFAULT_BOUNDS = (-1.0, 1.0)
DEFAULT_RUNS = 30

if __name__ == "__main__":
    n_lidars = [15, 45, 90, 135, 180]
    populations = [32, 64, 128, 256]

    for orde in [1, 2, 3]:
        configuration = []
        for i, (n_lidar, pop) in enumerate(
            [(n_lidar, pop) for n_lidar in n_lidars for pop in populations]
        ):
            configuration.append(
                {
                    "id": "DE",
                    "factory": factory_producer_de,
                    "kwargs": {
                        "termination_criteria": DEFAULT_TERMINATION_CRITERIA,
                        "eval_budget": DEFAULT_EVAL_BUDGET,
                        "pipe_gap": DEFAULT_PIPE_GAP,
                        "n_lidar": n_lidar,
                        "population_size": pop,
                        "bounds": DEFAULT_BOUNDS,
                        "scaling_factor": (0.5, 0.8),
                        "cross_over_rate": 0.7,
                        "orde": orde,
                        "use_best": False,
                    },
                }
            )

        tester = Tester(configuration)
        tester.run(DEFAULT_RUNS)

    exit()
    for phi in [
        (1.3, 2.8),
        (2.05, 2.05),
        (2.8, 1.3),
    ]:
        configuration = []
        for i, (n_lidar, pop) in enumerate(
            [(n_lidar, pop) for n_lidar in n_lidars for pop in populations]
        ):
            configuration.append(
                {
                    "id": "PSO",
                    "factory": factory_producer_pso,
                    "kwargs": {
                        "termination_criteria": DEFAULT_TERMINATION_CRITERIA,
                        "eval_budget": DEFAULT_EVAL_BUDGET,
                        "pipe_gap": DEFAULT_PIPE_GAP,
                        "n_lidar": n_lidar,
                        "population_size": pop,
                        "bounds": DEFAULT_BOUNDS,
                        "phi_1": phi[0],
                        "phi_2": phi[1],
                    },
                },
            )
        tester = Tester(configuration)
        tester.run(DEFAULT_RUNS)
