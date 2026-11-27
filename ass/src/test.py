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

    for bounds in [64, 128, 256]:
        configuration = []
        for i, (n_lidar) in enumerate([(n_lidar) for n_lidar in n_lidars]):
            configuration.append(
                {
                    "id": "DE",
                    "factory": factory_producer_de,
                    "kwargs": {
                        "termination_criteria": DEFAULT_TERMINATION_CRITERIA,
                        "eval_budget": DEFAULT_EVAL_BUDGET,
                        "pipe_gap": DEFAULT_PIPE_GAP,
                        "n_lidar": n_lidar,
                        "population_size": bounds,
                        "bounds": DEFAULT_BOUNDS,
                        "scaling_factor": (0.5, 0.8),
                        "cross_over_rate": 0.7,
                        "orde": 1,
                        "use_best": True,
                    },
                }
            )

        tester = Tester(configuration)
        tester.run(DEFAULT_RUNS)

        configuration = []
        for i, (n_lidar) in enumerate([(n_lidar) for n_lidar in n_lidars]):
            configuration.append(
                {
                    "id": "PSO",
                    "factory": factory_producer_pso,
                    "kwargs": {
                        "termination_criteria": DEFAULT_TERMINATION_CRITERIA,
                        "eval_budget": DEFAULT_EVAL_BUDGET,
                        "pipe_gap": DEFAULT_PIPE_GAP,
                        "n_lidar": n_lidar,
                        "population_size": bounds,
                        "bounds": DEFAULT_BOUNDS,
                        "phi_1": 2.05,
                        "phi_2": 2.05,
                    },
                },
            )
        tester = Tester(configuration)
        tester.run(DEFAULT_RUNS)
