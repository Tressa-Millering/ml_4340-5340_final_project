import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common.metrics import tss, hss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.utils import compute_sample_weight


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

def plotActivationFunctions():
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


def get_data():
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
    hyperparams = {
    # 'HIDDEN_LAYERS': (64,64,64,64,64,64),
    'HIDDEN_LAYERS': (3,3,3,3),
    # 'HIDDEN_LAYERS': (256, 256),
    'LEARNING_RATE':  0.01,
    'MOMENTUM':  0,
    'EPOCHS':  200,
    'SEEDS': 1,
    }

    return hyperparams

def get_models(type, train, val, lve_axes):
    sw = compute_sample_weight('balanced', train[1])

    if type==1:
        return {
            "Base Model":                      {"alpha": 0,  "sw": None, "figure": lve_axes[0, 0]},
            "Model with Class Weights":        {"alpha": 0,  "sw": sw,   "figure": lve_axes[1, 0]},
            "Model with L2 Regularization":    {"alpha": 1,  "sw": None, "figure": lve_axes[0, 1]},
            "Model with L2 and Class Weights": {"alpha": 10, "sw": sw,   "figure": lve_axes[1, 1]},
        }

    elif type==2:
        return {
            "Alpha = 0.01":           {"alpha": 0.01, "sw": None, "figure": lve_axes[0, 0]},
            "Alpha = 0.1":            {"alpha": 0.1,  "sw": None, "figure": lve_axes[0, 1]},
            "Alpha = 1":              {"alpha": 1,    "sw": None, "figure": lve_axes[0, 2]},
            "Alpha = 10":             {"alpha": 10,   "sw": None, "figure": lve_axes[0, 3]},
            "Alpha = 100":            {"alpha": 100,  "sw": None, "figure": lve_axes[0, 4]},
            "Weights and Alpha = 0.01": {"alpha": 0.01, "sw": sw, "figure": lve_axes[1, 0]},
            "Weights and Alpha = 0.1":  {"alpha": 0.1,  "sw": sw, "figure": lve_axes[1, 1]},
            "Weights and Alpha = 1":    {"alpha": 1,    "sw": sw, "figure": lve_axes[1, 2]},
            "Weights and Alpha = 10":   {"alpha": 10,   "sw": sw, "figure": lve_axes[1, 3]},
            "Weights and Alpha = 100":  {"alpha": 100,  "sw": sw, "figure": lve_axes[1, 4]},
        }


def updateProgress(current, total, bar_length=30):
    progress = current / total
    filled: int = int(progress * bar_length)
    empty: int = bar_length - filled

    bar: str = "█" * filled + "░" * empty
    percent: float = progress * 100

    print(f"\r{bar}  ---  {percent:.3f}%", end="")



def plot_metric_bars(titles, train_stats, val_stats, nrows, ncols, figsize):
    labels = ["TSS", "HSS", "F1"]
    x = np.arange(len(labels))
    width = 0.38

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    for ax, title, tr, va in zip(axes, titles, train_stats, val_stats):
        b1 = ax.bar(x - width / 2, tr, width, label="Train", color='#0000FF')
        b2 = ax.bar(x + width / 2, va, width, label="Validate", color='#FF0000')
        ax.bar_label(b1, fmt="%.2f", fontsize=8, padding=2)
        ax.bar_label(b2, fmt="%.2f", fontsize=8, padding=2)

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    for ax in axes[len(titles):]:
        ax.set_visible(False)

    fig.suptitle("Classification Metrics per Model")
    fig.tight_layout()
    plt.show()







def run_experiment(type=1, debug=False):
    if  type==1:
        lve_fig, lve_axes = plt.subplots(2, 2, figsize=(10, 10), sharey=True)
    elif type==2:
        lve_fig, lve_axes = plt.subplots(2, 5, figsize=(20, 8), sharey=True)
    else:
        print("Invalid experiment type.")
        return

    lve_fig.suptitle("Log Loss over Epochs")
    lve_fig.supxlabel("Epochs")
    lve_fig.supylabel("Log Loss")

    train, validate, test = get_data()
    models = get_models(type, train, validate, lve_axes)
    fixed_params = get_hyperparams()

    train_tss_per = []
    train_hss_per = []
    train_conmat_per = []
    train_f1_per = []

    val_tss_per = []
    val_hss_per = []
    val_conmat_per = []
    val_f1_per = []

    iterations = fixed_params['EPOCHS'] * fixed_params['SEEDS']

    for title, unfixed_params in models.items():
        if (debug):
            print(f"\nTraining {title}")

        unfixed_params['figure'].set_title(title)

        step = 0

        ave_conmat_train = 0
        ave_tss_train = 0
        ave_hss_train = 0
        ave_f1_train = 0

        ave_conmat_val = 0
        ave_tss_val = 0
        ave_hss_val = 0
        ave_f1_val = 0

        loss_history = [0 for _ in range(fixed_params['EPOCHS'])]
        vloss_history = [0 for _ in range(fixed_params['EPOCHS'])]

        for seed in range(fixed_params['SEEDS']):
            sloss_hist = []
            vsloss_hist = []

            model = MLPClassifier(
                    hidden_layer_sizes=fixed_params['HIDDEN_LAYERS'],
                    solver="sgd",
                    alpha=unfixed_params["alpha"],
                    learning_rate_init=fixed_params['LEARNING_RATE'],
                    momentum=fixed_params['MOMENTUM'],
                    random_state=seed
                )

            for i in range(fixed_params['EPOCHS']):
                model.partial_fit(train[0], train[1], classes=[0, 1] if i==0 else None, sample_weight=unfixed_params["sw"])
                sloss_hist.append(log_loss(train[1], model.predict_proba(train[0])))
                vsloss_hist.append(log_loss(validate[1], model.predict_proba(validate[0])))
                loss_history[i] += sloss_hist[i]
                vloss_history[i] += vsloss_hist[i]

                if debug:
                    step += 1
                    updateProgress(step, iterations)

            if fixed_params['SEEDS'] > 1:
                unfixed_params["figure"].plot(sloss_hist, color='#DAEDF7')
                unfixed_params["figure"].plot(vsloss_hist, color='#FFCCCC')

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

        unfixed_params["figure"].set_xlim(min(fixed_params['EPOCHS']-1, 15), fixed_params['EPOCHS']-1)

        if fixed_params['SEEDS'] > 1:
            loss_history = [x / fixed_params['SEEDS'] for x in loss_history]     #not np arrays so need to do it this way
            vloss_history = [x / fixed_params['SEEDS'] for x in vloss_history]
            ave_conmat_train = ave_conmat_train / fixed_params['SEEDS']
            ave_tss_train /= fixed_params['SEEDS']
            ave_hss_train /= fixed_params['SEEDS']
            ave_f1_train /= fixed_params['SEEDS']

            ave_conmat_val = ave_conmat_val / fixed_params['SEEDS']
            ave_tss_val /= fixed_params['SEEDS']
            ave_hss_val /= fixed_params['SEEDS']
            ave_f1_val /= fixed_params['SEEDS']

        train_conmat_per.append(ave_conmat_train)
        train_tss_per.append(ave_tss_train)
        train_hss_per.append(ave_hss_train)
        train_f1_per.append(ave_f1_train)

        val_conmat_per.append(ave_conmat_val)
        val_tss_per.append(ave_tss_val)
        val_hss_per.append(ave_hss_val)
        val_f1_per.append(ave_f1_val)

        unfixed_params["figure"].plot(loss_history, label="Expected Training Loss", color='#0000FF')
        unfixed_params["figure"].plot(vloss_history, label="Expected Validation Loss", color='#FF0000')

        unfixed_params["figure"].legend()

    lve_fig.tight_layout()
    plt.show()

    train_stats = list(zip(train_tss_per, train_hss_per, train_f1_per))
    val_stats   = list(zip(val_tss_per,   val_hss_per,   val_f1_per))

    if type == 1:
        plot_metric_bars(list(models.keys()), train_stats, val_stats, 2, 2, (10, 8))
    else:
        plot_metric_bars(list(models.keys()), train_stats, val_stats, 2, 5, (22, 8))
