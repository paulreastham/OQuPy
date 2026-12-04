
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
#from oqupy.iTEBD_TEMPO_useoqupybath import iTEBD_TEMPO_oqupy
#from oqupy.process_tensor import TTInvariantProcessTensor
#from oqupy.tti_tempo import TTITempo
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps 

from scipy import special

import os
import pickle

#plt.style.use('physrev') 
plt.rcParams['figure.dpi'] = "300"


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

opt_file = open(os.path.join(SCRIPT_DIR, 'multiple_alpha_data'), 'rb')    
dict_run = pickle.load(opt_file)

alpha_vec = [0.003, 0.03, 0.3]
color_list = ['b','g','r']



for j in range(0,len(alpha_vec)):

    alpha = alpha_vec[j]
    s_x_0 = np.array(dict_run['constant'][j])
    res_vec = dict_run['opt'][j]
    t_max = 0.33/alpha
    num_steps = len(s_x_0)
    t = np.linspace(0,t_max,num = num_steps)
    num_steps_opt = len(res_vec)
    t_max_vec = np.linspace(0,0.33/alpha,11)[1:]

    pol = ((1-np.exp(-alpha*(-1+2*np.exp(1)*(-special.expi(-1)))))/2)

    plt.figure(1)
    plt.plot(alpha*t_max_vec,(np.abs(1+np.array(res_vec))/2),label=r'$\alpha={}$'.format(alpha), color= color_list[j], linestyle='solid')
    plt.plot(alpha*t, (np.abs((1+s_x_0)/2)),color= color_list[j],linestyle='dashed')
    plt.scatter(alpha*t_max_vec,(np.abs(1+np.array(res_vec))/2), c  = color_list[j], marker='o', s = 5 )
    plt.scatter(alpha*t_max-0.004,pol, c  = color_list[j], marker='x', s = 10 )
    plt.legend( prop={'size': 6})
    plt.tight_layout()
    plt.xlabel(r'$\alpha t_f\,(\mathrm{ns})$')
    plt.ylabel(r'$P_+$')
    plt.yscale('log')
    plt.ylim([10**-4.0,10**0.0])


plt.savefig(os.path.join(SCRIPT_DIR, "longpaper_fig1.pdf"),bbox_inches='tight')


plt.show()
