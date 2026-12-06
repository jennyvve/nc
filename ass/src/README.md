run_experiments.py runs the experiments, each experiment can be configured here.
Example: $ python run_experiment.py

Package optimizer contains the implementation of the algorithms. It also implements a test producer which runs the algorithm and collects the results, puts them into json's.

Package experiment contains the experiment environment such as the problem implementation and factories to produce the optimizers. Note tester.py is a bit messy :).

The scripts folder contains some scripts to visualize the data:
Example: $ python3 plot_fitness_over_population.py -t "" -f "use_best" "orde" -p logs/sensitivity/de_use_best_true/*.json logs/sensitivity/de_use_best_false/*.json




