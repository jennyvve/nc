from experiment import Tester

from matplotlib.pyplot import show

from argparse import ArgumentParser

if __name__ == "__main__":
    parser = ArgumentParser(
        prog="Plotter",
        description="Plots tester data.",
    )

    parser.add_argument("-t", "--title")
    parser.add_argument("-f", "--features", nargs="+")
    parser.add_argument("-p", "--paths", nargs="+")
    args = parser.parse_args()
    Tester.plot_fitness_over_population(args.title, args.features, args.paths)
    show()
