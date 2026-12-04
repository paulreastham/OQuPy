import oqupy
import oqupy.operators as op
import numpy as np
import matplotlib.pyplot as plt
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import minimize,Bounds


import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps 

from scipy import special

import os
import pickle


#plt.style.use('physrev') # Set full path to if physrev.mplstyle is not in the same in directory as the notebook
plt.rcParams['figure.dpi'] = "300"

omega_cutoff = 2.0*np.pi*5.0
temperature = 0.0

epsrel1 = 10**(-8)
dt1 = 1./omega_cutoff/np.sqrt(3)/4

epsrel2 = 10**(-10) # required to converge alpha = 0.003
dt2 = 1./omega_cutoff/np.sqrt(3)/4

epsrel3 = 10**(-8) # required for alpha = 0.6, 1.2.
dt3 = 1./omega_cutoff/np.sqrt(3)/4/10



dkmax = 50000
lbx_val = 1.0*np.pi*4.0
ubx_val = 1.0*np.pi*7.0


initial_state = op.spin_dm('mixed')
target_state = op.spin_dm('x-')
target_derivative = target_state.T


# --------------------------------

alpha_vec = [0.003, 0.03, 0.3]
color_list = ['b','g','r']


opt_vec = []
unopt_vec = []

for j in range(0,np.size(alpha_vec)):
    
    alpha = alpha_vec[j]
    t_max_vec = np.linspace(0,0.33/alpha,11)[1:]

    if j==0:      # takes care of the different tempo parameters required to converge the alpha=0.003 result
        epsrel = epsrel2
        dt = dt2
    elif j >2:
        epsrel = epsrel3
        dt = dt3
    else:
         epsrel = epsrel2
         dt = dt2

    correlations = oqupy.PowerLawSD(alpha=alpha,
                                    zeta=1,
                                    cutoff=omega_cutoff,
                                    cutoff_type='exponential',
                                    temperature=temperature)
    bath = oqupy.Bath(op.sigma("z")/2.0, correlations)
    parameters=oqupy.TempoParameters(dt=dt,epsrel=epsrel,dkmax=dkmax)

    pt=oqupy.TTITempo(bath,start_time=0.0,parameters=parameters)
    process_tensor_tebd = pt.get_process_tensor()

    def discrete_hamiltonian(hx):
            return hx*op.sigma('x')
    system = oqupy.ParameterizedSystem(discrete_hamiltonian)

    res_vec = []


    for t_max in t_max_vec:

        name = 'alpha{}tmax{}'.format(alpha,round(t_max,3))
        name_replaced = name.replace('.','-')
        name_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'opt', name_replaced)

        opt_file = open(name_path, 'rb')    
        dict_run = pickle.load(opt_file)

        num_steps = int(t_max/dt)
        

        h_x_0 = np.expand_dims(np.ones(2*num_steps)*omega_cutoff,1)/2
        h_x_opt = np.expand_dims(dict_run['optimization_result'].x,1)


        grad_res_opt = oqupy.state_gradient(
            system=system,
            initial_state=initial_state,
            target_derivative=target_derivative,
            process_tensors=[process_tensor_tebd],
            num_steps=num_steps,
            parameters=h_x_opt,
            only_dynamics=True)

        dynamics_opt = grad_res_opt['dynamics']


        
        t, s_x_opt = dynamics_opt.expectations(op.sigma('x'), real=True)

        res_vec.append(s_x_opt[-1])
        

    grad_res_0 = oqupy.state_gradient(
        system=system,
        initial_state=initial_state,
        target_derivative=target_derivative,
        process_tensors=[process_tensor_tebd],
        num_steps=int(t_max_vec[-1]/dt),
        parameters=h_x_0,
        only_dynamics=True)
    dynamics_0 = grad_res_0['dynamics']
    t, s_x_0 = dynamics_0.expectations(op.sigma('x'), real=True)

    unopt_vec.append(s_x_0)
    opt_vec.append(res_vec)
    # Polaron ground state

    pol = np.log10((1-np.exp(-alpha*(-1+2*np.exp(1)*(-special.expi(-1)))))/2)


name = 'multiple_alpha_data'
name_replaced = name.replace('.','-')
name_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name_replaced)

dict_run = {'constant': unopt_vec,
            'opt': opt_vec}

opt_file = open(name_path,'wb')
pickle.dump(dict_run, opt_file)
opt_file.close()


