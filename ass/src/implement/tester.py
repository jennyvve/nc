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
from matplotlib.colors import to_rgba
from matplotlib import rc


from numpy import mean
from numpy import median
from numpy import min
from numpy import min
from numpy import sqrt

font = {"family": "monospace", "weight": "normal", "size": 14}

rc("font", **font)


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

        for i in range(_iterations):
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
                f"{i}: {_factory.__name__}: fb: {fb}, evals: {fitness_evals}, pg: {kwargs['pipe_gap']}, nl: {kwargs['n_lidar']}, ps: {kwargs['population_size']}."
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
                feature_str = ""
                if features:
                    feature_str = "." + ".".join(
                        [
                            f"{f}={config['kwargs'][f]}"
                            for f in features
                            if f in config["kwargs"]
                        ]
                    )
                if feature_str == ".":
                    feature_str = ""
                label = config["id"]
                if label not in dict_values:
                    dict_values[label] = {}
                if "" not in dict_values[label]:
                    dict_values[label][""] = {}
                if feature_str not in dict_values[label]:
                    dict_values[label][feature_str] = {}
                if population_size not in dict_values[label][feature_str]:
                    dict_values[label][feature_str][population_size] = []
                if population_size not in dict_values[label][""]:
                    dict_values[label][""][population_size] = []

                dict_values[label][feature_str][population_size] += [
                    result["fb"] for result in config["results"]
                ]
                if feature_str:
                    dict_values[label][""][population_size] += [
                        result["fb"] for result in config["results"]
                    ]

        dict_values_avg = {
            k1: {
                k2: [
                    [k3 for k3, _ in v2.items()],
                    [median(v3) for _, v3 in v2.items()],
                ]
                for k2, v2 in v1.items()
            }
            for k1, v1 in dict_values.items()
        }

        metric = {}
        for algo, features in dict_values_avg.items():
            for feature, points in features.items():
                if algo not in metric:
                    metric[algo] = {}
                for population_size, fitness_value in zip(*points):
                    if 0 not in metric[algo]:
                        metric[algo][0] = []
                    if population_size not in metric[algo]:
                        metric[algo][population_size] = []
                    metric[algo][population_size].append(fitness_value)
                    metric[algo][0].append(fitness_value)

        metric = {
            algo: {
                population_size: (mean(values), min(values), max(values), values)
                for population_size, values in population_sizes.items()
            }
            for algo, population_sizes in metric.items()
        }

        print("algo;population_size;min;mean;max;stddef")
        for algo, population_sizes in metric.items():
            for population_size, (
                smean,
                smin,
                smax,
                values,
            ) in population_sizes.items():
                stddef = sqrt(
                    sum([(v - smean) ** 2 for v in values]) / (len(values) - 1)
                )
                print(
                    f"{algo};{population_size};{smin:.2f};{smean:.2f};{smax:.2f};{stddef:.2f}"
                )

        main_keys = {k: e for e, k in enumerate(dict_values.keys())}

        styles = [("*", "-"), (".", "--"), ("v", "-.")]

        population_sizes = sorted(
            [
                x
                for values in dict_values_avg.values()
                for p in values.values()
                for x in p[0]
            ]
        )

        fig, ax = subplots()
        for key, feature, values in [
            (key, feature, values)
            for key, f in dict_values_avg.items()
            for feature, values in f.items()
        ]:
            style = styles[main_keys[key]]
            if feature == "":
                feature = ".combined"
                ax.plot(
                    *values,
                    label=key + feature,
                    marker="v",
                    linestyle="-.",
                    color="red",
                    alpha=0.4,
                )
            else:
                ax.plot(
                    *values, label=key + feature, marker=style[0], linestyle=style[1]
                )

        ax.set_xlabel("population size")
        ax.set_title("\n".join(wrap(title)))
        ax.set_ylabel("mean best-so-far fitness")
        ax.set_xticks(population_sizes)
        ax.grid(linestyle="--", linewidth=0.5)
        box = ax.get_position()

        # ax.axhline(y=160, color="grey", alpha=0.7, linestyle="--")
        ax.set_position([box.x0, box.y0, box.width * 0.8, box.height])
        ax.legend(
            bbox_to_anchor=(1, 0.5),
            loc="center left",
            ncol=1,
            fancybox=True,
            shadow=True,
        )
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
    def plot_box(title: str, features: List[str], paths: List[str]):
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
                        + ".".join(
                            [f"{f}={config['kwargs'][f]}" for f in features if f != ""]
                        )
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
