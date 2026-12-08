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


def load_data():
    df = pd.read_csv('../data/p1_swansf.csv')
    Xtr, ytr = df.iloc[:, :15].to_numpy(dtype=float), df.iloc[:, 15].to_numpy()

    df = pd.read_csv('../data/p2_swansf.csv')
    Xva, yva = df.iloc[:, :15].to_numpy(dtype=float), df.iloc[:, 15].to_numpy()

    df = pd.read_csv('../data/p3_swansf.csv')
    Xts, yts = df.iloc[:, :15].to_numpy(dtype=float), df.iloc[:, 15].to_numpy()

    return [Xtr, ytr], [Xva, yva], [Xts, yts]


def standardize_data(to_fit, reference=None):
    if (reference is None):
        reference = to_fit



    means = reference.mean(axis=0)
    sdvs = reference.std(axis=0)

    return (to_fit - means) / sdvs



def run_experiment():
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle("Loss over Epochs")
    fig.supxlabel("Epochs")
    fig.supylabel("Loss")

    train, validate, test = load_data()

    # HIDDEN_LAYERS = (64, 64, 64, 64, 64, 64)
    HIDDEN_LAYERS = (3,3,3,3)
    LEARNING_RATE = 0.01
    MOMENTUM = 0
    BATCH_SIZE = 256
    EPOCHS = 200
    TOLERANCE = 0

    SEEDS = 50

    data = [train, validate, test]
    model_list = []

    MODELS = {
        "Base Model":                      {"alpha": 0, "sample_weights": None, "figure": ax1},
        # "Model with Class Weights":        {"alpha": 0, "sample_weights": compute_sample_weight('balanced', train[1]), "figure": ax2},
        # "Model with L2 Regularization":    {"alpha": 1, "sample_weights": None, "figure": ax3},
        # "Model with L2 and Class Weights": {"alpha": 10, "sample_weights": compute_sample_weight('balanced', train[1]), "figure": ax4},
    }

    scaler = StandardScaler().fit(train[0])
    train[0], validate[0], test[0] = scaler.transform(train[0]), scaler.transform(validate[0]), scaler.transform(test[0])

    upper_lim = 0
    for m, params in MODELS.items():
        exp_loss = [0 for _ in range(EPOCHS)]
        exp_vloss = [0 for _ in range(EPOCHS)]
        AveTSS = 0
        AveHSS = 0
        print(f"METRICS FOR {m}")

        for seed in range(SEEDS):
            loss_history = []
            vloss_history = []

            model = MLPClassifier(
                    hidden_layer_sizes=HIDDEN_LAYERS,
                    solver="sgd",
                    alpha=params["alpha"],
                    batch_size=BATCH_SIZE,
                    learning_rate_init=LEARNING_RATE,
                    momentum=MOMENTUM,
                    max_iter=EPOCHS,
                    tol=TOLERANCE,
                    random_state=seed
                )

            for i in range(EPOCHS):
                model.partial_fit(train[0], train[1], classes=[0, 1] if i==0 else None, sample_weight=params["sample_weights"])
                loss_history.append(log_loss(train[1], model.predict_proba(train[0])))
                vloss_history.append(log_loss(validate[1], model.predict_proba(validate[0])))
                exp_loss[i] += loss_history[i]
                exp_vloss[i] += vloss_history[i]

            params["figure"].plot(loss_history, color='#DAEDF7')
            params["figure"].plot(vloss_history, color='#FFCCCC')

            upper_lim = max(upper_lim, max(loss_history), max(vloss_history))
            params["figure"].set_ylim(0, upper_lim*1.1)

            model_list.append(model)
            val_pred = model.predict(validate[0])
            con_matrix = confusion_matrix(validate[1], val_pred)

        exp_loss = [x / SEEDS for x in exp_loss]
        exp_vloss = [x / SEEDS for x in exp_vloss]
        params["figure"].plot(exp_loss, label="Expected Training Loss", color='#0000FF')
        params["figure"].plot(exp_vloss, label="Expected Validation Loss", color='#FF0000')
        params["figure"].legend()

        print(con_matrix)
        print("TSS: ", tss(validate[1], val_pred))
        print("HSS: ", hss(validate[1], val_pred))
        print()



    fig.tight_layout()
    plt.show()
    return data, model_list
