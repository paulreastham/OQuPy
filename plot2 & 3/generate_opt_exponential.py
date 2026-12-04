import oqupy
import oqupy.operators as op
import numpy as np
import matplotlib.pyplot as plt
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import minimize,Bounds

import oqupy as oqupy
from oqupy.iTEBD_TEMPO_useoqupybath import iTEBD_TEMPO_oqupy
from oqupy.process_tensor import TTInvariantProcessTensor
from oqupy.tti_tempo import TTITempo
import numpy as np
import matplotlib.pyplot as plt

import pickle
import dill
import os

def infidandgrad(paras):


    reshapedparas = np.expand_dims(paras,1)

    eoinscode=oqupy.state_gradient(system=system,
        initial_state=initial_state,
        target_derivative=target_derivative.T,
        process_tensors=[process_tensor_tebd],
        parameters=reshapedparas,
        num_steps= num_steps)
    fs=eoinscode['final_state']
    gps=eoinscode['gradient']
    fidelity=np.sum(fs*target_derivative.T)

    return 1-fidelity.real,(-1.0*gps.real).tolist()
    

for alpha in [0.03]:

    omega_cutoff = 2.0*np.pi*5.0
    wq0 = 2.0*np.pi*5.0
    temperature = 0.0
    epsrel = 10**(-8) 
    dt = 1./omega_cutoff/np.sqrt(3)/4
    dkmax = 10000
    lbx_val = 2.0*np.pi*4.0 /2
    ubx_val = 2.0*np.pi*7.0 /2 # divided by 2 because h_x = wq/2


    initial_state = op.spin_dm('mixed')
    target_state = op.spin_dm('x-')
    target_derivative = target_state.T
       
    correlations = oqupy.PowerLawSD(alpha=alpha,
                                zeta=1,
                                cutoff=omega_cutoff,
                                cutoff_type='exponential',
                                temperature=temperature)
   
    bath = oqupy.Bath(op.sigma("z")/2.0, correlations)
    parameters=oqupy.TempoParameters(dt=dt,epsrel=epsrel,dkmax=dkmax)


    pt=TTITempo(bath,start_time=0.0,parameters=parameters)
    process_tensor_tebd = pt.get_process_tensor()

    name = 'alpha{}wc{}wq0{}exponential'.format(alpha,round(omega_cutoff/2/np.pi,2),round(wq0/2/np.pi,2))
    name_replaced = name.replace('.','-')
    name_path = os.path.dirname(__file__)+'/pt/'+name_replaced+".processTensor"       
    pt_file = open(name_path,'wb')
    dill.dump(process_tensor_tebd, pt_file)
    pt_file.close()
    
    def discrete_hamiltonian(hx):
        return hx*op.sigma('x')
    system = oqupy.ParameterizedSystem(discrete_hamiltonian)


    for t_max in [0.495]:

        num_steps = int(t_max/dt)

        h_x_0 = np.expand_dims(np.ones(2*num_steps)*wq0,1)/2
        
        lbx=[lbx_val for i in range(2*num_steps)]
        ubx=[ubx_val for i in range(2*num_steps)]


        class CallbackFunctor:
            def __init__(self, obj_fun):
                self.best_fun_vals = [np.inf]
                self.best_sols = []
                self.num_calls = 0
                self.obj_fun = obj_fun
            
            def __call__(self, x):
                fun_val = self.obj_fun(x)[0]
                self.num_calls += 1
                self.best_sols.append(x)
                self.best_fun_vals.append(fun_val)

            def save_sols(self, filename):
                sols = np.array([sol for sol in self.best_sols])
                np.savetxt(filename, sols)

        cb = CallbackFunctor(infidandgrad)

        optimization_result = minimize(
                                fun=infidandgrad,
                                x0=np.array(h_x_0[:,0]),
                                method='L-BFGS-B',
                                jac=True,
                                bounds=Bounds(lbx,ubx),
                                options = {'disp':True,'ftol':1e-99,'gtol': 1e-8,'maxiter': 10},
                                callback=cb)


        name = 'alpha{}tmax{}wc{}wq0{}exponential'.format(alpha,round(t_max,3),round(omega_cutoff/2/np.pi,2),round(wq0/2/np.pi,2))
        name_replaced = name.replace('.','-')
        name_path = os.path.dirname(__file__)+'/opt/'+name_replaced

        dict_run = {'optimization_result': optimization_result,
                    'optimization_convergence': cb.best_fun_vals,
                    'parameters': parameters}

        opt_file = open(name_path,'wb')
        pickle.dump(dict_run, opt_file)
        opt_file.close()

