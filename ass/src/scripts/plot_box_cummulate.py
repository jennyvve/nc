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
    parser.add_argument("-p1", "--paths1", nargs="+")
    parser.add_argument("-p2", "--paths2", nargs="+")
    args = parser.parse_args()
    Tester.plot_box_cummulate(args.title, args.features, args.paths1, args.paths2)

    show()
