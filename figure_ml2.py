import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

num_rows = 500
x1_vals = np.linspace(-0.6, 0.6, num_rows)
x2_vals = np.linspace(-0.6, 0.6, num_rows)
y_vals = np.tan(x1_vals + x2_vals) * np.sin(x1_vals)
df = pd.DataFrame({'x1': x1_vals, 'x2': x2_vals, 'y': y_vals})
df.to_csv('data.csv', index=False)

df_loaded = pd.read_csv('data.csv')

x2_const = 0.2
df_x1 = df_loaded.iloc[(df_loaded['x2'] - x2_const).abs().argsort()[:1]]
plt.figure(figsize=(8, 4))
plt.plot(df_loaded['x1'], np.tan(df_loaded['x1'] + df_x1['x2'].values[0]) * np.sin(df_loaded['x1']), color='blue')
plt.scatter(df_x1['x1'], df_x1['y'], color='red')
plt.title(f'График y от x1 при x2 ≈ {x2_const}')
plt.grid(True)
plt.show()

x1_const = 0.2
df_x2 = df_loaded.iloc[(df_loaded['x1'] - x1_const).abs().argsort()[:1]]
plt.figure(figsize=(8, 4))
plt.plot(df_loaded['x2'], np.tan(df_x2['x1'].values[0] + df_loaded['x2']) * np.sin(df_x2['x1'].values[0]), color='red')
plt.scatter(df_x2['x2'], df_x2['y'], color='blue')
plt.title(f'График y от x2 при x1 ≈ {x1_const}')
plt.grid(True)
plt.show()


print("Статистика:")
print(df_loaded.describe().loc[['mean', 'min', 'max']])
mean_x1 = df_loaded['x1'].mean()
mean_x2 = df_loaded['x2'].mean()
filtered_df = df_loaded[(df_loaded['x1'] < mean_x1) | (df_loaded['x2'] < mean_x2)]
filtered_df.to_csv('filtered_data.csv', index=False)
print(f"\nОтфильтровано строк: {len(filtered_df)}")

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
X1, X2 = np.meshgrid(x1_vals, x2_vals)
Y = np.tan(X1 + X2) * np.sin(X1)

surf = ax.plot_surface(X1, X2, Y, cmap='viridis', edgecolor='none', alpha=0.9)
fig.colorbar(surf, shrink=0.5, aspect=5)

ax.set_title('3D поверхность y = tan(x1 + x2) * sin(x1)')
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
plt.show()