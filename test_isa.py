import pandas as pd
import numpy as np
from IsaInterface.isa import ISA

df = pd.read_csv("test_data.csv")
df = pd.read_csv("Results/path_results_40.csv")


df["instance"] = np.array(range(df.shape[0])).astype(str)
# instance_col_name = df.columns.tolist()[1]
instance_col_name = 'instance'
# feat_names = df.columns.tolist()[2:31]
feat_names = df.columns.tolist()[:29]

alg_names = ["algo_solver_obj", "algo_heuristic_obj", "algo_ga_obj"]


#parameters:
#-max_perf:true, we want to maximize the value of the objective function
#-epsilon:an algorithm is considered to be good if its performance is within the 1% of the best algorithm in that instance
#sifted=replace(options.sifted,rho=0.2)
#partial =0, epsilon=0.1 and rho =0.2


custom_options = {
    'perf': {'max_perf': True, 'abs_perf': False, 'epsilon': 0.05},  # Changed from 0.05
    'parallel': {'n_cores': 18},
    'sifted': {'rho': 0.3, 'k': 7}
}

# Apply all updates in a single expression


#Construction of the Instance Space
isa = ISA(df, instance_col_name, feat_names, alg_names, custom_options)
isa.run(verbose=True)
isa.isa.model.pythia.accuracy

