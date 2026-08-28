import pandas as pd

from nn import NN_Isa

df = pd.read_csv("small_instances_exponential.csv")

cols = ['n agents', 'mean resource capacity', 'max cluster size', 'k',
        'n clusters',
       'similarity index',
        'min cluster similarity index',
       'max mean intercluster similarity', 'silhouette score',
       'global congestion absolute',
       'global congestion ratio max', 'cross congestion absolute',
       'cross congestion rate', 'cross congestion share',
         'gap' ]


df = df[cols]
# time result 'speedup'

df['inv_gap'] = 1 - df['gap']

df.columns
feat_names = df.columns.tolist()[:-2]
# 
# df = pd.read_csv("Results/path_results_40.csv")
# feat_names = df.columns.tolist()[:29]

baseline_alg = "inv_gap"
target_alg = "gap"

isa = NN_Isa(df=df, feat_names=feat_names, target_alg=target_alg, baseline_alg=baseline_alg)

isa.run(epochs=150)

res = isa.model(isa.X_tensor)
isa.plot(0.01)

df[df.gap<0.5].shape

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