import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
RANDOM_STATE = 42

df = pd.read_csv("spambase.data", header=None)
X = df.iloc[:, :-1   ].values
y = df.iloc[:, -1].values
print("Размер выборки:", X.shape, "| доля спама:", round(y.mean(), 3))
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, random_state=RANDOM_STATE, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_tmp
)
print("train / val / test:", len(X_train), len(X_val), len(X_test))

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

perc = Perceptron(random_state=RANDOM_STATE, max_iter=1000)
perc.fit(X_train_s, y_train)
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                    random_state=RANDOM_STATE)
mlp.fit(X_train_s, y_train)

for name, model in [("Perceptron", perc), ("MLPClassifier", mlp)]:
    pred = model.predict(X_val_s)
    print(f"\n{name}: val accuracy = {accuracy_score(y_val, pred):.4f}")
    print(classification_report(y_val, pred, target_names=["не спам", "спам"]))

def acc(model):
    model.fit(X_train_s, y_train)
    return (accuracy_score(y_train, model.predict(X_train_s)),
            accuracy_score(y_val, model.predict(X_val_s)))

def plot_results(xs, results, title, xlabel, fname, log=False):
    tr = [r[0] for r in results]
    te = [r[1] for r in results]
    plt.figure(figsize=(7, 4))
    if log:
        plt.semilogx(xs, tr, "o-", label="train")
        plt.semilogx(xs, te, "s-", label="val")
    else:
        plt.plot(xs, tr, "o-", label="train")
        plt.plot(xs, te, "s-", label="val")
    plt.xlabel(xlabel)
    plt.ylabel("accuracy")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

etas = [0.0001, 0.001, 0.01, 0.1, 1.0]
res = [acc(Perceptron(eta0=e, random_state=RANDOM_STATE, max_iter=1000)) for e in etas]
plot_results(etas, res, "Perceptron: влияние eta0", "eta0", "perc_eta0.png", log=True)
print("\nPerceptron, eta0:", dict(zip(etas, [round(r[1], 4) for r in res])))
lrs = [0.0001, 0.001, 0.01, 0.1]
res = [acc(MLPClassifier((64, 32), learning_rate_init=lr, max_iter=500,
                         random_state=RANDOM_STATE)) for lr in lrs]
plot_results(lrs, res, "MLP: влияние learning_rate_init", "learning_rate_init",
             "mlp_lr.png", log=True)
print("MLP, learning_rate_init:", dict(zip(lrs, [round(r[1], 4) for r in res])))

alphas = [1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0]
res = [acc(Perceptron(penalty="l2", alpha=a, random_state=RANDOM_STATE, max_iter=1000))
       for a in alphas]
plot_results(alphas, res, "Perceptron: L2-регуляризация", "alpha", "perc_alpha.png", log=True)
print("Perceptron, alpha:", dict(zip(alphas, [round(r[1], 4) for r in res])))
res = [acc(MLPClassifier((64, 32), alpha=a, max_iter=500, random_state=RANDOM_STATE))
       for a in alphas]
plot_results(alphas, res, "MLP: L2-регуляризация", "alpha", "mlp_alpha.png", log=True)
print("MLP, alpha:", dict(zip(alphas, [round(r[1], 4) for r in res])))

solvers = ["lbfgs", "sgd", "adam"]
print("\nMLP, solver:")
for s in solvers:
    tr, te = acc(MLPClassifier((64, 32), solver=s, max_iter=500, random_state=RANDOM_STATE))
    print(f"  {s:6s} train={tr:.4f} val={te:.4f}")
print("MLP, activation:")
for a in ["identity", "logistic", "tanh", "relu"]:
    tr, te = acc(MLPClassifier((64, 32), activation=a, max_iter=500, random_state=RANDOM_STATE))
    print(f"  {a:8s} train={tr:.4f} val={te:.4f}")
plt.figure(figsize=(7, 4))
for s in ["sgd", "adam"]:
    m = MLPClassifier((64, 32), solver=s, max_iter=300, random_state=RANDOM_STATE)
    m.fit(X_train_s, y_train)
    plt.plot(m.loss_curve_, label=s)
plt.xlabel("эпоха")
plt.ylabel("loss")
plt.title("MLP: кривая обучения")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("mlp_loss.png", dpi=150)
plt.close()

print("\nMLP, hidden_layer_sizes:")
for h in [(16,), (64,), (64, 32), (128, 64, 32)]:
    tr, te = acc(MLPClassifier(h, max_iter=500, random_state=RANDOM_STATE))
    print(f"  {str(h):15s} train={tr:.4f} val={te:.4f}")

best_p = max(
    (Perceptron(eta0=e, alpha=a, penalty="l2", random_state=RANDOM_STATE, max_iter=1000)
     for e in etas for a in alphas),
    key=lambda m: acc(m)[1],
)
best_m = max(
    (MLPClassifier((64, 32), learning_rate_init=lr, alpha=a, max_iter=500,
                   random_state=RANDOM_STATE)
     for lr in lrs for a in [1e-4, 1e-2, 1e-1]),
    key=lambda m: acc(m)[1],
)
print("\nЛучший Perceptron:", best_p.get_params()["eta0"], best_p.get_params()["alpha"])
print("Лучший MLP:", best_m.get_params()["learning_rate_init"], best_m.get_params()["alpha"])
for name, model in [("Perceptron", best_p), ("MLPClassifier", best_m)]:
    pred = model.predict(X_test_s)
    print(f"{name}: test accuracy = {accuracy_score(y_test, pred):.4f}")
    print(classification_report(y_test, pred, target_names=["не спам", "спам"]))