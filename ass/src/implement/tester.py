from os.path import exists
from os.path import basename
from os.path import splitext


from json import dump
from json import load

from collections import defaultdict

from typing import List

from textwrap import wrap

from multiprocessing import Pool

from matplotlib.pyplot import subplots


from numpy import linspace


class Tester:
    def __init__(self, _configuration):
        self.configuration = _configuration

    def store_data(self, data):
        path = "logs/tester_data_0.json"
        counter = 1
        while exists(path):
            path = f"logs/tester_data_{counter}.json"
            counter += 1

        with open(path, "w", encoding="utf-8") as f:
            dump(data, f)

    @staticmethod
    def _run_configuration(_iterations, _factory, kwargs):
        results = []

        for _ in range(_iterations):
            producer = _factory(**kwargs)
            _, fb, fitness_evals, fitness_over_time = producer.optimize()
            results.append(
                {
                    "fb": fb,
                    "fitness_evals": fitness_evals,
                    "fitness_over_time": fitness_over_time,
                }
            )
            print(
                f"{_factory.__name__}: fb: {fb}, evals: {fitness_evals}, pg: {kwargs['pipe_gap']}, nl: {kwargs['n_lidar']}, ps: {kwargs['population_size']}."
            )
        return results

    def run(self, _iterations: int):
        tasks = [
            (_iterations, config["factory"], config["kwargs"])
            for config in self.configuration
        ]

        with Pool() as pool:
            results = pool.starmap(self._run_configuration, tasks)

        data = [
            {
                "id": config["id"],
                "_iterations": _iterations,
                "kwargs": config["kwargs"],
                "results": result,
            }
            for config, result in zip(self.configuration, results)
        ]

        self.store_data(data)

    @staticmethod
    def plot_fitness_over_evals(title: str, features: List[str], path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = load(f)

        series = {}
        for config in data:
            key = (
                config["id"]
                + "."
                + ".".join([f"{f}={config['kwargs'][f]}" for f in features])
            )
            points = defaultdict(list)

            for result in config["results"]:
                for x, y in result["fitness_over_time"]:
                    points[x].append(y)

            series[key] = [(x, sum(y) / len(y)) for x, y in sorted(points.items())]

        fig, ax = subplots()
        for key, points in series.items():
            ax.plot(*zip(*points), label=key)

        ax.set_xlabel("evaluations")
        ax.set_ylabel("fitness")
        ax.set_title(title)
        ax.legend()
        ax.grid(linestyle="--", linewidth=0.5)
        fig.tight_layout()
        return fig, ax

    @staticmethod
    def plot_box_external(title: str, features: List[str], paths: List[str]):
        fig, ax = subplots()

        dict_values = {}
        for path in paths:
            with open(path, "r", encoding="utf-8") as f:
                data = load(f)

            for config in data:
                if features:
                    label = (
                        config["id"]
                        + "."
                        + ".".join([f"{f}={config['kwargs'][f]}" for f in features])
                    )
                else:
                    label = config["id"]
                if label not in dict_values:
                    dict_values[label] = []
                dict_values[label] += [result["fb"] for result in config["results"]]

        labels = [key for key in dict_values.keys()]
        values = [value for value in dict_values.values()]

        ax.boxplot(values, vert=False)

        ax.set_xlabel("best fitness")
        ax.set_title(title)
        ax.set_yticks(range(1, len(labels) + 1))
        ax.set_yticklabels(labels)
        ax.grid(linestyle="--", linewidth=0.5)
        ax.legend()
        fig.tight_layout()
        return fig, ax

    @staticmethod
    def plot_fitness_over_population(title: str, features: List[str], paths: List[str]):

        dict_values = {}
        for path in paths:
            with open(path, "r", encoding="utf-8") as f:
                data = load(f)

            for config in data:
                population_size = config["kwargs"]["population_size"]
                if features:
                    label = (
                        config["id"]
                        + "."
                        + ".".join(
                            [
                                f"{f}={config['kwargs'][f]}"
                                for f in features
                                if f in config["kwargs"]
                            ]
                        )
                    )
                else:
                    label = config["id"]
                if label not in dict_values:
                    dict_values[label] = {}
                if population_size not in dict_values[label]:
                    dict_values[label][population_size] = []

                dict_values[label][population_size] += [
                    result["fb"] for result in config["results"]
                ]

        dict_values = {
            k1: [(k2, sum(v2) / len(v2)) for k2, v2 in v1.items()]
            for k1, v1 in dict_values.items()
        }

        main_keys = {k.split(".")[0] for k in dict_values.keys()}
        main_keys = {k: e for e, k in enumerate(main_keys)}

        styles = [(".", "--"), ("*", "-")]

        fig, ax = subplots()
        for key, values in dict_values.items():
            mk = key.split(".")[0]
            style = styles[main_keys[mk]]
            ax.plot(*zip(*values), label=key, marker=style[0], linestyle=style[1])

        population_sizes = sorted(
            [
                population_size
                for values in dict_values.values()
                for population_size, a in values
            ]
        )

        ax.set_xlabel("population size")
        ax.set_title("\n".join(wrap(title)))
        ax.set_ylabel("average best-so-far fitness")
        ax.set_xticks(population_sizes)
        ax.grid(linestyle="--", linewidth=0.5)
        ax.legend()
        fig.tight_layout()
        return fig, ax

    @staticmethod
    def plot_box_internal(title: str, features: List[str], path: str):
        fig, ax = subplots()
        values = []
        labels = []
        with open(path, "r", encoding="utf-8") as f:
            data = load(f)

        for config in data:
            v = [result["fb"] for result in config["results"]]
            label = (
                config["id"]
                + "."
                + ".".join([f"{f}={config['kwargs'][f]}" for f in features])
            )
            labels.append(label)
            values.append(v)

        ax.boxplot(values, vert=False)

        ax.set_xlabel("best fitness")
        ax.set_title(title)
        ax.set_yticks(range(1, len(labels) + 1))
        ax.set_yticklabels(labels)
        ax.grid(linestyle="--", linewidth=0.5)
        ax.legend()
        fig.tight_layout()
        return fig, ax

    @staticmethod
    def plot_box_cummulate(
        title: str, features: List[str], paths1: List[str], paths2: List[str]
    ):
        fig, ax = subplots()
        dict_values = {}
        for paths in [paths1, paths2]:
            for path in paths:
                with open(path, "r", encoding="utf-8") as f:
                    data = load(f)

                for config in data:
                    if features:
                        label = (
                            config["id"]
                            + "."
                            + ".".join([f"{f}={config['kwargs'][f]}" for f in features])
                        )
                    else:
                        label = config["id"]
                    if label not in dict_values:
                        dict_values[label] = []
                    dict_values[label] += [result["fb"] for result in config["results"]]

        labels = [key for key in dict_values.keys()]
        values = [value for value in dict_values.values()]

        ax.boxplot(values, vert=False)

        ax.set_xlabel("best fitness")
        ax.set_title(title)
        ax.set_yticks(range(1, len(labels) + 1))
        ax.set_yticklabels(labels)
        ax.grid(linestyle="--", linewidth=0.5)
        ax.legend()
        fig.tight_layout()
        return fig, ax
