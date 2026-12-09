import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common.metrics import tss, hss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.utils import compute_sample_weight

# Set seed for reproducibility
np.random.seed(0)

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
    'EPOCHS':  20,
    'TOLERANCE': 0,
    'SEEDS': 1,
    }

    return hyperparams

def get_models(type, train, lve_axes):
    sw = compute_sample_weight('balanced', train[1])

    if type==1:
        return {
            "Base Model":                      {"alpha": 0,  "sample_weights": None, "figure": lve_axes[0, 0]},
            "Model with Class Weights":        {"alpha": 0,  "sample_weights": sw,   "figure": lve_axes[1, 0]},
            "Model with L2 Regularization":    {"alpha": 1,  "sample_weights": None, "figure": lve_axes[0, 1]},
            "Model with L2 and Class Weights": {"alpha": 10, "sample_weights": sw,   "figure": lve_axes[1, 1]},
        }

    elif type==2:
        return {
            "Alpha = 0.01":           {"alpha": 0.01, "sample_weights": None, "figure": lve_axes[0, 0]},
            "Alpha = 0.1":            {"alpha": 0.1,  "sample_weights": None, "figure": lve_axes[0, 1]},
            "Alpha = 1":              {"alpha": 1,    "sample_weights": None, "figure": lve_axes[0, 2]},
            "Alpha = 10":             {"alpha": 10,   "sample_weights": None, "figure": lve_axes[0, 3]},
            "Alpha = 100":            {"alpha": 100,  "sample_weights": None, "figure": lve_axes[0, 4]},
            "Weights and Alpha = 0.01": {"alpha": 0.01, "sample_weights": sw,   "figure": lve_axes[1, 0]},
            "Weights and Alpha = 0.1":  {"alpha": 0.1,  "sample_weights": sw,   "figure": lve_axes[1, 1]},
            "Weights and Alpha = 1":    {"alpha": 1,    "sample_weights": sw,   "figure": lve_axes[1, 2]},
            "Weights and Alpha = 10":   {"alpha": 10,   "sample_weights": sw,   "figure": lve_axes[1, 3]},
            "Weights and Alpha = 100":  {"alpha": 100,  "sample_weights": sw,   "figure": lve_axes[1, 4]},
        }


def updateProgress(current, total, bar_length=30):
    progress = current / total
    filled: int = int(progress * bar_length)
    empty: int = bar_length - filled

    bar: str = "█" * filled + "░" * empty
    percent: float = progress * 100

    print(f"\r{bar}  ---  {percent:.3f}%", end="")



def run_experiment(type=1, debug=False):
    if  type==1:
        lve_fig, lve_axes = plt.subplots(2, 2, figsize=(10, 10))
    elif type==2:
        lve_fig, lve_axes = plt.subplots(2, 5, figsize=(20, 8))
    else:
        print("Invalid experiment type.")
        return

    lve_fig.suptitle("Loss over Epochs")
    lve_fig.supxlabel("Epochs")
    lve_fig.supylabel("Loss")

    train, validate, test = get_data()
    models = get_models(type, train, lve_axes)
    hyperparams = get_hyperparams()

    tss_per = []
    hss_per = []
    conmat_per = []
    f1_per = []

    iterations = hyperparams['EPOCHS'] * hyperparams['SEEDS']

    for title, params in models.items():
        if (debug):
            print(f"Training {title}")

        params['figure'].set_title(title)

        step = 0

        ave_conmat = 0
        ave_tss = 0
        ave_hss = 0
        ave_f1 = 0

        loss_history = [0 for _ in range(hyperparams['EPOCHS'])]
        vloss_history = [0 for _ in range(hyperparams['EPOCHS'])]

        for seed in range(hyperparams['SEEDS']):

            model = MLPClassifier(
                    hidden_layer_sizes=hyperparams['HIDDEN_LAYERS'],
                    solver="sgd",
                    alpha=params["alpha"],
                    learning_rate_init=hyperparams['LEARNING_RATE'],
                    momentum=hyperparams['MOMENTUM'],
                    max_iter=hyperparams['EPOCHS'],
                    tol=hyperparams['TOLERANCE'],
                    random_state=seed
                )

            for i in range(hyperparams['EPOCHS']):
                model.partial_fit(train[0], train[1], classes=[0, 1] if i==0 else None, sample_weight=params["sample_weights"])
                loss_history[i] += (log_loss(train[1], model.predict_proba(train[0])))
                vloss_history[i] += (log_loss(validate[1], model.predict_proba(validate[0])))
                if debug:
                    step += 1
                    updateProgress(step, iterations)

            if hyperparams['SEEDS'] > 1:
                params["figure"].plot(loss_history, color='#DAEDF7')
                params["figure"].plot(vloss_history, color='#FFCCCC')

            val_pred = model.predict(validate[0])

            ave_conmat += confusion_matrix(validate[1], val_pred)
            ave_tss += tss(validate[1], val_pred)
            ave_hss += hss(validate[1], val_pred)
            ave_f1 += f1_score(validate[1], val_pred)

            print()


        params["figure"].set_xlim(15, hyperparams['EPOCHS'])

        if hyperparams['SEEDS'] > 1:
            loss_history = [x / hyperparams['SEEDS'] for x in loss_history]     #not np arrays so need to do it this way
            vloss_history = [x / hyperparams['SEEDS'] for x in vloss_history]
            ave_conmat = [x // hyperparams['SEEDS'] for x in ave_conmat]
            ave_tss /= hyperparams['SEEDS']
            ave_hss /= hyperparams['SEEDS']
            ave_f1 /= hyperparams['SEEDS']

        conmat_per.append(ave_conmat)
        tss_per.append(ave_tss)
        hss_per.append(ave_hss)
        f1_per.append(ave_f1)

        params["figure"].plot(loss_history, label="Expected Training Loss", color='#0000FF')
        params["figure"].plot(vloss_history, label="Expected Validation Loss", color='#FF0000')

        params["figure"].legend()

    lve_fig.tight_layout()
    plt.show()






