import pandas as pd

from nn import NN_Isa

df = pd.read_csv("test_data.csv")
feat_names = df.columns.tolist()[2:31]
# 
# df = pd.read_csv("Results/path_results_40.csv")
# feat_names = df.columns.tolist()[:29]

baseline_alg = "algo_solver_obj"
target_alg = "algo_heuristic_obj"

isa = NN_Isa(df=df, feat_names=feat_names, target_alg=target_alg, baseline_alg=baseline_alg)

isa.run()

res = isa.model(isa.X_tensor)
isa.plot()

#
# threshold = 0.05
# colors = ['b' if el <= 0.5 - threshold else ('k' if 0.5 - threshold < el <= 0.5 + threshold else 'r')  for el in y_]
#
# colors_quadratic = (y_ - 0.5) ** 2
# colors_quadratic = (colors_quadratic - colors_quadratic.min()) / (colors_quadratic.max() - colors_quadratic.min())
#
# plt.scatter(z[:, 0], z[:, 1], marker="o", c=colors, s=2)
# plt.show()
#
# plt.scatter(z[:, 0], z[:, 1], marker="o", c=y_, s=4, cmap='autumn')
# plt.show()
#
# np.unique_counts(colors)
#

#
# res.shape[0]