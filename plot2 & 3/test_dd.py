import sys
import os 

# Paths relative to this script, so it runs from any directory.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))  # use this repo's oqupy
import pickle 
import dill

import oqupy
import oqupy.operators as op
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation

plt.style.use(os.path.join(SCRIPT_DIR, '..', 'physrev.mplstyle'))
plt.rcParams['figure.dpi'] = "300"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import minimize,Bounds


# ----------------- Parameters --------------

# --- Bath ----

omega_cutoff = 5.0*2*np.pi
wq0 = 5.0*2*np.pi

alpha = 0.03
temperature = 0.0 
t_max = 11.0
dt = 1./omega_cutoff/np.sqrt(3)/2
num_steps = int(t_max/dt)
t_list = np.linspace(0,t_max,num_steps)
dt_half = dt/2 # Accounts for the fact that we use half-time propagators.
num_steps_half = int(t_max/dt_half)
t_list_half = np.linspace(0,t_max,num_steps_half)

N=6000
c = 3*omega_cutoff/N

def omega_k(k):
    return c*np.abs(k)
def g_k(k):
    return np.sqrt(2*alpha*c*omega_k(k))*np.sqrt(np.exp(-omega_k(k)/omega_cutoff))

wk_vec = np.array([omega_k(k) for k in range(0,N)])
gk_vec = np.array([g_k(k) for k in range(0,N)])

# TDVP functions

def fw(f_vec,wq):
    return np.exp(1j*dt_half*(wq+wk_vec))*f_vec+gk_vec/2/(wq+wk_vec)*(np.exp(1j*dt_half*(wq+wk_vec))-1)

def cost(wq_vec):
    
    f_t_vec= np.zeros([N,num_steps_half],dtype=complex)
    f_t_vec[:,0] = -0.5*gk_vec/(wq_vec[0]+wk_vec)
    
    for t in np.arange(0,num_steps_half-1):
        
        f_t_vec[:,t+1] = fw(f_t_vec[:,t],wq_vec[t])

    return -np.exp(-2*np.linalg.norm(f_t_vec[:,-1])**2) 

def cost_vec(wq_vec):

    f_t_vec= np.zeros([N,num_steps_half],dtype=complex)
    f_t_vec[:,0] = -0.5*gk_vec/(wq_vec[0]+wk_vec)
    
    for t in np.arange(0,num_steps_half-1):
        
        f_t_vec[:,t+1] = fw(f_t_vec[:,t],wq_vec[t])

    return [-np.exp(-2*np.linalg.norm(f_t_vec[:,t])**2) for t in np.arange(0,num_steps_half)]

def tdvp_sol(wq_vec):

    f_t_vec= np.zeros([N,len(wq_vec)],dtype=complex)
    f_t_vec[:,0] = -0.5*gk_vec/(wq_vec[0]+wk_vec)
    
    for t in np.arange(0,len(wq_vec)-1):
        
        f_t_vec[:,t+1] = fw(f_t_vec[:,t],wq_vec[t])

    return f_t_vec


# TDVP calculation


name = 'alpha{}tmax{}wc{}wq0{}exponential'.format(alpha,round(t_max,3),round(omega_cutoff/2/np.pi,2),round(wq0/2/np.pi,2))
name_replaced = name.replace('.','-')
name_path = os.path.join(SCRIPT_DIR, 'opt', name_replaced)  


opt_file = open(name_path, 'rb')    
dict_run = pickle.load(opt_file)
opt_file.close()

x0 = dict_run['optimization_result'].x

resTDVP = cost_vec(2*x0+0.0001) # factor of 2 due to the fact that we removed the 1/2 from the Hamiltonian.
f_t_vec = tdvp_sol(2*x0+0.0001)

print(np.shape(f_t_vec))

ratio = (wk_vec*np.abs(f_t_vec[:,0])**2) /( wk_vec*np.abs(f_t_vec[:,-1])**2)
# plt.plot(wk_vec/2/np.pi,wk_vec*np.abs(f_t_vec[:,0])**2,label = 'polaron')
# plt.plot(wk_vec/2/np.pi,wk_vec*np.abs(f_t_vec[:,-1])**2, label = 'final time')
plt.plot(wk_vec/2/np.pi,ratio, label = 'final time')
plt.legend()
plt.xlabel(r'$\omega_k$')
plt.ylabel(r'$f_k$')
# plt.plot(t_list_half, np.log10((1+np.array(resTDVP))/2), c = 'tab:gray',label='TDVP', linestyle = 'solid')
plt.show()

