import os
import random
import time

import numpy as np
import pandas as pd
import statistics as st
from Path.Solver.genetic_heuristic_solver import GeneticHeuristic
from Path.Instance.instance import Instance
from Path.Solver.genetic_solver import Genetic
from Path.Solver.solver import GlobalSolver
import pickle as pk

'''
    SCRIPT FOR THE NUMERICAL EXPERIMENTS OF THE GA AND THE GA+LS ON THE PATH NPP
'''

columns = ['run', 'commodities', 'paths',
           'obj_exact', 'obj_h', 'obj_ga',
           'GAP_h', 'GAP_ga', 'mip_GAP', 'status',
           'time_exact', 'time_h', 'time_ga', 'h_iter', 'partial']

columns_features=['feature_commodities', 'feature_paths', 'feature_mean_users','feature_stdev_users', 'feature_max_users','feature_min_users',
            'feature_mean_cp', 'feature_var_cp', 'feature_min_cp','feature_max_cp',
            'feature_mean_cod', 'feature_var_cod', 'feature_min_cod','feature_max_cod',
            'feature_mean_LP', 'feature_var_Lp', 'feature_min_Lp','feature_max_Lp',
            'feature_mean_Mp', 'feature_var_Mp', 'feature_min_Mp','feature_max_Mp',
            'feature_partial',
            'feature_1_mean','feature_1_var','feature_2_mean','feature_2_var', 'feature_3_mean','feature_3_var',
            'algo_solver', 'algo_heuristic', 'algo_ga',
            'algo_solver_obj','algo_heuristic_obj','algo_ga_obj', 'solver_gap'
                  ]
#'obj_exact', 'obj_h', 'obj_ga'
POPULATION = 128
off_size = int(POPULATION / 2)
ITERATIONS = 100_000
MUTATION_RATE = 0.02

H_EVERY = 100

TIME_LIMIT = 60
VERBOSE = False
N_THREADS = None
row = 0
run = 0

problems = []

df = pd.DataFrame(columns=columns_features)
for partial in [True]:
    for n_commodities in [40]: #range(5,91,5):
        for n_paths in [40]: #range(5,91,5):
            for run in range(1000, 2000):
                print("\nProblem ", 'Partial' if partial else 'Complete', n_commodities, n_paths, run)

                iteration_time = time.time()
                random.seed(run)
                np.random.seed(run)

                npp = Instance(n_paths=n_paths, n_commodities=n_commodities, partial=partial, seed=run)
                #problems.append(npp)
                #with open('problems.pkl', 'wb') as var_file:
                    #pk.dump(problems, var_file)
                #


                c_od_vals = [commodity.c_od for commodity in npp.commodities]
                c_p_vals = [commodity.c_p for commodity in npp.commodities]
                M_p_vals = [commodity.M_p for commodity in npp.commodities]
                L_p = [path.L_p for path in npp.paths]
                N_p = [path.N_p for path in npp.paths]
                c_p_vals2 = [list(commodity.c_p.values()) for commodity in npp.commodities]
                c_p = []
                for i in c_p_vals2:
                    for j in i:
                        c_p.append(j)
                M_p = []
                M_p_vals2 = [list(commodity.M_p.values()) for commodity in npp.commodities]
                for i in M_p_vals2:
                    for j in i:
                        M_p.append(j)

                users=npp.n_users

                s1=[]
                s2=[]
                s3=[]
                c_p_com=[]
                for k in range(n_commodities):
                    for i in range(n_paths):
                        #costo dei percorsi a pagamento per la comodity k
                        c_p_com.append(c_p[n_paths*k+i])

                    s1.append(st.mean(c_p_com)/c_od_vals[k])
                    s2.append(max(c_p_com)/c_od_vals[k])
                    s3.append(min(c_p_com)/c_od_vals[k])
                    c_p_com=[]
                feat_1_mean=st.mean(s1)
                feat_1_var=st.stdev(s1)
                feat_2_mean=st.mean(s2)
                feat_2_var=st.stdev(s2)
                feat_3_mean=st.mean(s3)
                feat_3_var=st.stdev(s3)




                recombination_size = int(n_paths / 2)

                genetic_h = GeneticHeuristic(npp, POPULATION, off_size, MUTATION_RATE, recombination_size, heuristic_every=H_EVERY,
                                              verbose=VERBOSE,
                                              n_threads=N_THREADS, seed=run)

                genetic_h.run(ITERATIONS)

                g = Genetic(npp, POPULATION, off_size, MUTATION_RATE, recombination_size, verbose=VERBOSE, n_threads=N_THREADS, seed=run)
                g.run(ITERATIONS)
                # print(g.time, g.best_val)



                solver = GlobalSolver(npp, verbose=VERBOSE, time_limit=genetic_h.time)
                solver.solve()
                # #gap_g_h = 1 - genetic_h.best_val / solver.obj
                # #gap_g = 1 - g.best_val / solver.obj
                print(partial, n_commodities, n_paths, run, genetic_h.heuristic_iterations)
                print(genetic_h.time, solver.time, '||',g.best_val,  genetic_h.best_val, solver.obj, '|',
                      1 - genetic_h.best_val / solver.obj, solver.final_gap, '|', time.time() - iteration_time, '\n')
                #
                # #df.loc[row] = [run, n_commodities, n_paths,
                #                #solver.obj, genetic_h.best_val, g.best_val,
                #                #gap_g_h, gap_g, solver.final_gap, solver.m.status,
                #                #solver.time, genetic_h.time, g.time, genetic_h.heuristic_iterations, partial]
                # df.loc[row] = [n_commodities, n_paths,
                #                st.mean(c_p), st.stdev(c_p), min(c_p), max(c_p),
                #                st.mean(c_od_vals), st.stdev(c_od_vals), min(c_od_vals), max(c_od_vals),
                #                st.mean(L_p), st.stdev(L_p), min(L_p), max(L_p),
                #                st.mean(M_p), st.stdev(M_p), min(M_p), max(M_p),
                #                partial,
                #                solver.time, genetic_h.time, g.time,
                #                solver.obj,genetic_h.best_val,g.best_val]
                df.loc[row] = [n_commodities, n_paths, st.mean(users),st.stdev(users), max(users),min(users),
                                st.mean(c_p), st.stdev(c_p), min(c_p), max(c_p),
                                st.mean(c_od_vals), st.stdev(c_od_vals), min(c_od_vals), max(c_od_vals),
                                st.mean(L_p), st.stdev(L_p), min(L_p), max(L_p),
                                st.mean(M_p), st.stdev(M_p), min(M_p), max(M_p),
                                partial,
                                feat_1_mean, feat_1_var, feat_2_mean, feat_2_var, feat_3_mean, feat_3_var,
                               solver.time, genetic_h.time, g.time,
                                solver.obj,genetic_h.best_val,g.best_val, solver.final_gap
                               ]
                row += 1

            if not os.path.exists('Results'):
                os.makedirs('Results')
            df.to_csv('Results/path_results_40_.csv', index=False)