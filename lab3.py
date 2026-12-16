import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline

train_df = pd.read_csv("blogData_train.csv", header=None)
test_files = glob.glob("blogData_test-*.csv")
test_df = pd.concat([pd.read_csv(f, header=None) for f in test_files],
                    ignore_index=True)
print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)
X_full = train_df.iloc[:, :-1].values
y_full = train_df.iloc[:, -1].values


def manual_train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    idx = np.random.permutation(len(X))
    split = int(len(X) * (1 - test_size))
    tr, te = idx[:split], idx[split:]
    return X[tr], X[te], y[tr], y[te]
X_train, X_test, y_train, y_test = manual_train_test_split(
    X_full, y_full, test_size=0.2, random_state=42
)
print("Обучающая:", X_train.shape, " Тестовая:", X_test.shape)


lin = make_pipeline(StandardScaler(), LinearRegression())
lin.fit(X_train, y_train)
print("\nЛИНЕЙНАЯ РЕГРЕССИЯ")
print("Train MSE:", mean_squared_error(y_train, lin.predict(X_train)))
print("Test  MSE:", mean_squared_error(y_test,  lin.predict(X_test)))
print("Train R2 :", r2_score(y_train, lin.predict(X_train)))
print("Test  R2 :", r2_score(y_test,  lin.predict(X_test)))


np.random.seed(0)
i_tr = np.random.choice(len(X_train), 5000, replace=False)
i_te = np.random.choice(len(X_test), 1500, replace=False)
Xtr_s, ytr_s = X_train[i_tr], y_train[i_tr]
Xte_s, yte_s = X_test[i_te], y_test[i_te]

corr = np.abs([np.corrcoef(X_train[:, j], y_train)[0, 1]
               for j in range(X_train.shape[1])])
corr = np.nan_to_num(corr)
top_idx = np.argsort(corr)[-20:]
Xtr_s = Xtr_s[:, top_idx]
Xte_s = Xte_s[:, top_idx]

degrees = range(1, 4)
train_r2, test_r2 = [], []
for d in degrees:
    m = make_pipeline(StandardScaler(),
                      PolynomialFeatures(degree=d, include_bias=False),
                      LinearRegression())
    m.fit(Xtr_s, ytr_s)
    train_r2.append(r2_score(ytr_s, m.predict(Xtr_s)))
    test_r2.append(r2_score(yte_s, m.predict(Xte_s)))
    print(f"degree={d}: train R2={train_r2[-1]:.3f}, test R2={test_r2[-1]:.3f}")

plt.figure(figsize=(8, 5))
plt.plot(list(degrees), train_r2, 'o-', label='Train R2')
plt.plot(list(degrees), test_r2,  's-', label='Test R2')
plt.xlabel("Степень полинома"); plt.ylabel("R²")
plt.title("Полиномиальная регрессия")
plt.ylim(-1, 1)
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("poly_degree.png", dpi=300)
plt.show()

alphas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
r2_tr, r2_te = [], []
for a in alphas:
    m = make_pipeline(StandardScaler(), Ridge(alpha=a, max_iter=1000))
    m.fit(X_train, y_train)
    r2_tr.append(r2_score(y_train, m.predict(X_train)))
    r2_te.append(r2_score(y_test,  m.predict(X_test)))
    print(f"alpha={a}: train R2={r2_tr[-1]:.3f}, test R2={r2_te[-1]:.3f}")

plt.figure(figsize=(8, 5))
plt.plot(alphas, r2_tr, 'o-', label='Train R2')
plt.plot(alphas, r2_te, 's-', label='Test R2')
plt.xscale('log')
plt.xlabel("alpha (log scale)"); plt.ylabel("R²")
plt.title("Ridge")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("ridge_alpha.png", dpi=300)
plt.show()

best = int(np.argmax(r2_te))
print("\nRIDGE")
print(f"Лучший alpha = {alphas[best]}, Test R2 = {r2_te[best]:.4f}")