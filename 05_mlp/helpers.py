import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common.metrics import tss, hss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.utils import compute_sample_weight

##############################################################################################
# Activation Functions

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

def relu(x):
    return np.maximum(0,x)

def leaky_relu(x):
    return np.maximum(0.1 * x,x)

def silu(x):
    return x * sigmoid(x)

def gelu(x):
    return 0.5 * x * (1 + tanh(((2/np.pi)**0.5)*(x + 0.044715 * (x**3))))

def softplus(x):
    return np.log(1 + np.exp(x))

def plot_activation_functions():
    x = np.linspace(-10, 10,1001)

    fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize = (10,14))
    fig.suptitle("Activation Functions")


    ax1.plot(x, sigmoid(x))
    ax2.plot(x, tanh(x))
    ax3.plot(x, relu(x))
    ax4.plot(x, leaky_relu(x))
    ax5.plot(x, silu(x))
    ax6.plot(x, softplus(x))

    ax1.hlines(y=0, xmin=-5, xmax=5, colors='black', linestyles='--', linewidth=1)
    ax1.vlines(x=0, ymin=-5, ymax=5, colors='black', linestyles='--', linewidth=1)
    ax2.hlines(y=0, xmin=-5, xmax=5, colors='black', linestyles='--', linewidth=1)
    ax2.vlines(x=0, ymin=-5, ymax=5, colors='black', linestyles='--', linewidth=1)
    ax3.hlines(y=0, xmin=0, xmax=5, colors='black', linestyles='--', linewidth=1)
    ax3.vlines(x=0, ymin=-5, ymax=5, colors='black', linestyles='--', linewidth=1)
    ax4.hlines(y=0, xmin=-5, xmax=5, colors='black', linestyles='--', linewidth=1)
    ax4.vlines(x=0, ymin=-5, ymax=5, colors='black', linestyles='--', linewidth=1)
    ax5.hlines(y=0, xmin=-5, xmax=5, colors='black', linestyles='--', linewidth=1)
    ax5.vlines(x=0, ymin=-5, ymax=5, colors='black', linestyles='--', linewidth=1)
    ax6.hlines(y=0, xmin=-7, xmax=7, colors='black', linestyles='--', linewidth=1)
    ax6.vlines(x=0, ymin=-7, ymax=7, colors='black', linestyles='--', linewidth=1)

    ax1.grid(True)
    ax2.grid(True)
    ax3.grid(True)
    ax4.grid(True)
    ax5.grid(True)
    ax6.grid(True)

    ax1.set_title("Sigmoid")
    ax2.set_title("Tanh")
    ax3.set_title("ReLU")
    ax4.set_title("Leaky ReLU (alpha=0.1)")
    ax5.set_title("SiLU")
    ax6.set_title("Softplus")

    ax1.set_ylim([-.25,1.25])
    ax2.set_ylim([-1.25,1.25])
    ax3.set_ylim([-0.2, 1])
    ax4.set_ylim([-0.2, 1])
    ax5.set_ylim([-0.5, 4])
    ax6.set_ylim([-0.2, 7])

    ax1.set_xlim([-5, 5])
    ax2.set_xlim([-5, 5])
    ax3.set_xlim([-0.5, 1])
    ax4.set_xlim([-0.5, 1])
    ax5.set_xlim([-4, 4])
    ax6.set_xlim([-7, 7])

    fig.tight_layout()
    plt.show()

##############################################################################################


##############################################################################################
# Functions Relevant to the Experiment

def update_progress(current, total, bar_length=30):
    """updateProgress
            current:    the current step of training
            total:      the total number of steps
            bar_length: the number of characters of the loading bar

        Displays a simple progress bar animation as models
        are trained, that way during long training the user receives updates.
        Code is taken and adapted from a previous project of mine for CS 4500.
    """
    progress = current / total
    filled = int(progress * bar_length)
    empty = bar_length - filled

    bar = "█" * filled + "░" * empty
    percent = progress * 100

    print(f"\r{bar}  ---  {percent:.3f}%", end="")

def get_data():
    """get_data

        Notably not just load data. This function both loads
        and standardizes data, returning it in lists
        organized by split.
    """
    df = pd.read_csv('../data/p1_swansf.csv')
    Xtr, ytr = df.iloc[:, :15].to_numpy(dtype=float), df.iloc[:, 15].to_numpy()

    df = pd.read_csv('../data/p2_swansf.csv')
    Xva, yva = df.iloc[:, :15].to_numpy(dtype=float), df.iloc[:, 15].to_numpy()

    df = pd.read_csv('../data/p3_swansf.csv')
    Xts, yts = df.iloc[:, :15].to_numpy(dtype=float), df.iloc[:, 15].to_numpy()

    scaler = StandardScaler().fit(Xtr)
    Xtr, Xva, Xts = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xts)

    return [Xtr, ytr], [Xva, yva], [Xts, yts]

def get_hyperparams():
    """get_hyperparams

        Returns a dictionary containing all fixed hyperparameters
    """
    return {
    'HIDDEN_LAYERS': (256, 256),
    'LEARNING_RATE':  0.01,
    'EPOCHS':  200,
    'SEEDS': 1,
    }

def get_models(type, train, lve_axes):
    """get_models
        type:     the type of experiment being run
        train:    the training data split
        lve_axes: the tuple of axes for loss vs epoch plots

        Returns a dictionary of dictionaries containing all unfixed
        hyperparameters divided by model.
        Type 1 returns models for main experiment,
        type 2 returns models for alpha sweep.
    """
    WEIGHTS = compute_sample_weight('balanced', train[1])

    if type==1:
        return {
            "Base Model":                      {"alpha": 0,    "WEIGHTS": None, "figure": lve_axes[0, 0]},
            "Model with Class Weights":        {"alpha": 0,    "WEIGHTS": WEIGHTS,   "figure": lve_axes[1, 0]},
            "Model with L2 Regularization":    {"alpha": 0.1,  "WEIGHTS": None, "figure": lve_axes[0, 1]},
            "Model with L2 and Class Weights": {"alpha": 0.01, "WEIGHTS": WEIGHTS,   "figure": lve_axes[1, 1]},
        }

    elif type==2:
        return {
            "Alpha = 0.01":           {"alpha": 0.01,   "WEIGHTS": None, "figure": lve_axes[0, 0]},
            "Alpha = 0.1":            {"alpha": 0.1,    "WEIGHTS": None, "figure": lve_axes[0, 1]},
            "Alpha = 1":              {"alpha": 1,      "WEIGHTS": None, "figure": lve_axes[0, 2]},
            "Alpha = 10":             {"alpha": 10,     "WEIGHTS": None, "figure": lve_axes[0, 3]},
            "Alpha = 100":            {"alpha": 100,    "WEIGHTS": None, "figure": lve_axes[0, 4]},
            "Weights and Alpha = 0.01": {"alpha": 0.01, "WEIGHTS": WEIGHTS, "figure": lve_axes[1, 0]},
            "Weights and Alpha = 0.1":  {"alpha": 0.1,  "WEIGHTS": WEIGHTS, "figure": lve_axes[1, 1]},
            "Weights and Alpha = 1":    {"alpha": 1,    "WEIGHTS": WEIGHTS, "figure": lve_axes[1, 2]},
            "Weights and Alpha = 10":   {"alpha": 10,   "WEIGHTS": WEIGHTS, "figure": lve_axes[1, 3]},
            "Weights and Alpha = 100":  {"alpha": 100,  "WEIGHTS": WEIGHTS, "figure": lve_axes[1, 4]},
        }

def plot_metric_bars(titles, train_stats, val_stats, nrows, ncols, figsize):
    """plot_metric_bars
            titles:      list of model names
            train_stats: list of (tss, hss, f1) tuples, one per model
            val_stats:   list of (tss, hss, f1) tuples, one per model
            nrows:       the number of rows in each figure
            ncols:       the number of columns in each figure
            figsize:     the figure size

        Plots bar charts of metrics based on passed parameters.
        Written to be generic so as to have reusability, but could
        be improved in this regard.
    """
    LABELS = ["TSS", "HSS", "F1"]
    x = np.arange(len(LABELS))
    width = 0.38

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel() #to work on all dimensions

    for ax, title, tr, va in zip(axes, titles, train_stats, val_stats):
        #bar is shifted so that they dont stack on eachother
        b1 = ax.bar(x - width / 2, tr, width, label="Train", color='#0000FF')
        b2 = ax.bar(x + width / 2, va, width, label="Validate", color='#FF0000')
        ax.bar_label(b1, fmt="%.2f", fontsize=8, padding=2)
        ax.bar_label(b2, fmt="%.2f", fontsize=8, padding=2)

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS)
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    for ax in axes[len(titles):]:
        ax.set_visible(False)

    fig.suptitle("Classification Metrics per Model")
    fig.tight_layout()
    plt.show()

def plot_confusion_matrices(titles, conmats, split_name, nrows=2, ncols=2, figsize=(10, 9)):
    """plot_confusion_matrices
            titles:      list of model names
            conmats:     list of confusion matrices
            split_name:   the split name
            nrows:       the number of rows in each figure
            ncols:       the number of columns in each figure
            figsize:      the figure size

        Plots confusion matrices as heatmaps based on passed parameters
    """
    CLASS_LABELS = ["0", "1"]

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()   #to use on multiple dimensions

    for ax, title, cm in zip(axes, titles, conmats):
        cm = np.asarray(cm, dtype=float)

        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())

        for i in range(2):   #add text to the matrix
            for j in range(2):
                value = cm[i, j]
                text = f"{value:.0f}"
                color = "white" if value > cm.max() / 2 else "black"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=12)

        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(CLASS_LABELS)
        ax.set_yticklabels(CLASS_LABELS)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes[len(titles):]:
        ax.set_visible(False)

    fig.suptitle(f"Confusion Matrices ({split_name})")
    fig.tight_layout()
    plt.show()

def run_experiment(type=1, debug=False):
    """run_experiment
            type:   determines if experiment is alpha sweep (2) or model comparison (1)
            debug:  adds a few debug messages alongside progress bar

        Runs full experiment plotting loss vs epoch curves, metric bar charts,
        and confusion matrix plots. I tried to build it to be decently modular,
        especially in regard to multiple seeds, but as the deadline approached
        I had to prioritize functionality for this project specifically.
        It could be improved in a lot of ways I have no doubt, and its not my
        best work, but it could be far worse.
    """

    #lve --> loss vs epoch
    if  type==1:
        lve_fig, lve_axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True)
    elif type==2:
        lve_fig, lve_axes = plt.subplots(2, 5, figsize=(20, 8), sharex=True)
    else:
        print("Invalid experiment type.")
        return

    lve_fig.suptitle("Log Loss over Epochs")
    lve_fig.supxlabel("Epochs")
    lve_fig.supylabel("Log Loss")

    train, validate, test = get_data()
    models = get_models(type, train, lve_axes)
    fixed_params = get_hyperparams()

    #track metrics per model
    train_tss_per = []
    train_hss_per = []
    train_conmat_per = []
    train_f1_per = []

    val_tss_per = []
    val_hss_per = []
    val_conmat_per = []
    val_f1_per = []

    #for loading bar
    iterations = fixed_params['EPOCHS'] * fixed_params['SEEDS']

    for title, unfixed_params in models.items():
        if (debug):
            print(f"\nTraining {title}")

        unfixed_params['figure'].set_title(title)

        #for loading bar
        step = 0

        #track averages (only truly averages for multi-seeded experiment, else its just a single stat)
        ave_conmat_train = 0
        ave_tss_train = 0
        ave_hss_train = 0
        ave_f1_train = 0

        ave_conmat_val = 0
        ave_tss_val = 0
        ave_hss_val = 0
        ave_f1_val = 0

        train_loss_history = [0 for _ in range(fixed_params['EPOCHS'])]
        validation_loss_history = [0 for _ in range(fixed_params['EPOCHS'])]

        for seed in range(fixed_params['SEEDS']):
            seeded_train_loss_hist = []
            seeded_validation_loss_hist = []

            model = MLPClassifier(
                    hidden_layer_sizes=fixed_params['HIDDEN_LAYERS'],
                    solver="sgd",
                    alpha=unfixed_params["alpha"],
                    learning_rate_init=fixed_params['LEARNING_RATE'],
                    random_state=seed
                )

            for i in range(fixed_params['EPOCHS']):
                model.partial_fit(train[0], train[1], classes=[0, 1] if i==0 else None, sample_weight=unfixed_params["sw"])

                #append log loss to history
                seeded_train_loss_hist.append(log_loss(train[1], model.predict_proba(train[0])))
                seeded_validation_loss_hist.append(log_loss(validate[1], model.predict_proba(validate[0])))

                #take sum of seeds history, average later
                train_loss_history[i] += seeded_train_loss_hist[i]
                validation_loss_history[i] += seeded_validation_loss_hist[i]

                if debug:
                    step += 1
                    update_progress(step, iterations)

            #irrelevant to the project which is single seed
            if fixed_params['SEEDS'] > 1:
                unfixed_params["figure"].plot(seeded_train_loss_hist, color='#DAEDF7')
                unfixed_params["figure"].plot(seeded_validation_loss_hist, color='#FFCCCC')

            #update stats
            train_pred = model.predict(train[0])

            ave_conmat_train += confusion_matrix(train[1], train_pred, labels=[0, 1])
            ave_tss_train += tss(train[1], train_pred)
            ave_hss_train += hss(train[1], train_pred)
            ave_f1_train += f1_score(train[1], train_pred, zero_division=0)

            val_pred = model.predict(validate[0])

            ave_conmat_val += confusion_matrix(validate[1], val_pred, labels=[0, 1])
            ave_tss_val += tss(validate[1], val_pred)
            ave_hss_val += hss(validate[1], val_pred)
            ave_f1_val += f1_score(validate[1], val_pred, zero_division=0)

        if fixed_params['SEEDS'] > 1:
            #divide sums to get average of seeded runs
            train_loss_history = [x / fixed_params['SEEDS'] for x in train_loss_history]     #not np arrays so need to do it this way
            validation_loss_history = [x / fixed_params['SEEDS'] for x in validation_loss_history]
            ave_conmat_train = ave_conmat_train / fixed_params['SEEDS']
            ave_tss_train /= fixed_params['SEEDS']
            ave_hss_train /= fixed_params['SEEDS']
            ave_f1_train /= fixed_params['SEEDS']

            ave_conmat_val = ave_conmat_val / fixed_params['SEEDS']
            ave_tss_val /= fixed_params['SEEDS']
            ave_hss_val /= fixed_params['SEEDS']
            ave_f1_val /= fixed_params['SEEDS']

        #append per model stats
        train_conmat_per.append(ave_conmat_train)
        train_tss_per.append(ave_tss_train)
        train_hss_per.append(ave_hss_train)
        train_f1_per.append(ave_f1_train)

        val_conmat_per.append(ave_conmat_val)
        val_tss_per.append(ave_tss_val)
        val_hss_per.append(ave_hss_val)
        val_f1_per.append(ave_f1_val)

        unfixed_params["figure"].plot(train_loss_history, label="Expected Training Loss", color='#0000FF')
        unfixed_params["figure"].plot(validation_loss_history, label="Expected Validation Loss", color='#FF0000')

        unfixed_params["figure"].legend()

    lve_fig.tight_layout()
    plt.show()

    train_stats = list(zip(train_tss_per, train_hss_per, train_f1_per))
    val_stats   = list(zip(val_tss_per,   val_hss_per,   val_f1_per))

    if type == 1:
        plot_metric_bars(list(models.keys()), train_stats, val_stats, 2, 2, (10, 8))
        plot_confusion_matrices(list(models.keys()), train_conmat_per, "Train")
        plot_confusion_matrices(list(models.keys()), val_conmat_per, "Validation")
    else:
        plot_metric_bars(list(models.keys()), train_stats, val_stats, 2, 5, (22, 8))

def run_final_test():
    """run_final_test

        A cut down version of final experiment with
        the express purpose of running the test set. Compares
        against validation set, and is still built with intention
        of multiseeded runs though that implementation has not been
        tested fully and is not relevant to this project.
    """
    lve_fig, lve_axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True)

    lve_fig.suptitle("Log Loss over Epochs")
    lve_fig.supxlabel("Epochs")
    lve_fig.supylabel("Log Loss")

    train, validate, test = get_data()

    models = get_models(1, train, lve_axes)
    fixed_params = get_hyperparams()

    #per model stats
    val_tss_per = []
    val_hss_per = []
    val_f1_per = []

    test_tss_per = []
    test_hss_per = []
    test_conmat_per = []
    test_f1_per = []

    for title, unfixed_params in models.items():
        unfixed_params['figure'].set_title(title)

        # track averages (only truly averages for multi-seeded experiment, else its just a single stat)
        ave_tss_val = 0
        ave_hss_val = 0
        ave_f1_val = 0

        #only have conmat for test set, we already saw validation set
        ave_conmat_test = 0
        ave_tss_test = 0
        ave_hss_test = 0
        ave_f1_test = 0

        val_loss_history = [0 for _ in range(fixed_params['EPOCHS'])]
        test_loss_history = [0 for _ in range(fixed_params['EPOCHS'])]

        for seed in range(fixed_params['SEEDS']):
            seeded_val_loss_hist = []
            seeded_test_loss_hist = []

            model = MLPClassifier(
                    hidden_layer_sizes=fixed_params['HIDDEN_LAYERS'],
                    solver="sgd",
                    alpha=unfixed_params["alpha"],
                    learning_rate_init=fixed_params['LEARNING_RATE'],
                    random_state=seed
                )

            for i in range(fixed_params['EPOCHS']):
                model.partial_fit(train[0], train[1], classes=[0, 1] if i==0 else None, sample_weight=unfixed_params["sw"])
                seeded_val_loss_hist.append(log_loss(validate[1], model.predict_proba(validate[0])))
                seeded_test_loss_hist.append(log_loss(test[1], model.predict_proba(test[0])))
                val_loss_history[i] += seeded_val_loss_hist[i]
                test_loss_history[i] += seeded_test_loss_hist[i]


            if fixed_params['SEEDS'] > 1:
                unfixed_params["figure"].plot(seeded_val_loss_hist, color='#FFCCCC')
                unfixed_params["figure"].plot(seeded_test_loss_hist, color='#B5FCB5')

            val_pred = model.predict(validate[0])

            ave_tss_val += tss(validate[1], val_pred)
            ave_hss_val += hss(validate[1], val_pred)
            ave_f1_val += f1_score(validate[1], val_pred, zero_division=0)

            test_pred = model.predict(test[0])

            ave_conmat_test += confusion_matrix(test[1], test_pred, labels=[0, 1])
            ave_tss_test += tss(test[1], test_pred)
            ave_hss_test += hss(test[1], test_pred)
            ave_f1_test += f1_score(test[1], test_pred, zero_division=0)

        unfixed_params["figure"].set_xlim(min(fixed_params['EPOCHS']-1, 15), fixed_params['EPOCHS']-1)

        if fixed_params['SEEDS'] > 1:
            test_loss_history = [x / fixed_params['SEEDS'] for x in test_loss_history]     #not np arrays so need to do it this way
            val_loss_history = [x / fixed_params['SEEDS'] for x in val_loss_history]

            ave_tss_val /= fixed_params['SEEDS']
            ave_hss_val /= fixed_params['SEEDS']
            ave_f1_val /= fixed_params['SEEDS']

            ave_conmat_test = ave_conmat_test / fixed_params['SEEDS']
            ave_tss_test /= fixed_params['SEEDS']
            ave_hss_test /= fixed_params['SEEDS']
            ave_f1_test /= fixed_params['SEEDS']


        val_tss_per.append(ave_tss_val)
        val_hss_per.append(ave_hss_val)
        val_f1_per.append(ave_f1_val)

        test_conmat_per.append(ave_conmat_test)
        test_tss_per.append(ave_tss_test)
        test_hss_per.append(ave_hss_test)
        test_f1_per.append(ave_f1_test)

        unfixed_params["figure"].plot(val_loss_history, label="Expected Validation Loss", color='#FF0000')
        unfixed_params["figure"].plot(test_loss_history, label="Expected Test Loss", color='#00FF00')

        unfixed_params["figure"].legend()

    lve_fig.tight_layout()
    plt.show()

    val_stats   = list(zip(val_tss_per,   val_hss_per,   val_f1_per))
    test_stats   = list(zip(test_tss_per,   test_hss_per,   test_f1_per))


    plot_metric_bars(list(models.keys()), val_stats, test_stats, 2, 2, (10, 8))
    plot_confusion_matrices(list(models.keys()), test_conmat_per, "Test")


