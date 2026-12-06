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
sigma = 1.0*np.pi

alpha = 0.03
temperature = 0.0 
t_max = 11.0
dt = 1./omega_cutoff/np.sqrt(3)/2
num_steps = int(t_max/dt)
t_list = np.linspace(0,t_max,num_steps)
dt_half = 1./omega_cutoff/np.sqrt(3)/4 # Accounts for the fact that we use half-time propagators.
num_steps_half = int(t_max/dt_half)
t_list_half = np.linspace(0,t_max,num_steps_half)

N=5000
c = 3*omega_cutoff/N

def omega_k(k):
    return c*np.abs(k)
def g_k(k):
    w = omega_k(k)
    # return np.sqrt(2*alpha*c*omega_k(k))*np.sqrt(1/(1+(omega_cutoff**2/omega_k(k)-omega_k(k))**2/sigma**2)*np.exp(-omega_k(k)/omega_cutoff)
    return np.sqrt(2*alpha*c*w*w**2/(w**2+(omega_cutoff**2/sigma-w**2/sigma)**2)*np.exp(-w/omega_cutoff))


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

    f_t_vec= np.zeros([N,num_steps_half],dtype=complex)
    f_t_vec[:,0] = -0.5*gk_vec/(wq_vec[0]+wk_vec)
    
    for t in np.arange(0,num_steps_half-1):
        
        f_t_vec[:,t+1] = fw(f_t_vec[:,t],wq_vec[t])

    return f_t_vec


# TDVP calculation


name = 'alpha0-013tmax11-0wc5-0sigma0-5test'
name_replaced = name.replace('.','-')
name_path = os.path.join(SCRIPT_DIR, 'opt', name_replaced)  


opt_file = open(name_path, 'rb')    
dict_run = pickle.load(opt_file)
opt_file.close()

x0 = dict_run['optimization_result'].x

resTDVP = cost_vec(2*x0+0.0001) # factor of 2 due to the fact that we removed the 1/2 from the Hamiltonian.


# --------------- Plots  ------------------

import matplotlib.gridspec as gridspec

# Magnetization and optimal protocol, with TDVP comparison, and protocol PSD

a=0.15
b=0.03
w = 0.7
h = 0.25
print( np.log10((1+np.array(resTDVP))/2)[-1])
fig, axs = plt.subplots(3, figsize=(3,4))
axs[0].plot(t_list_half, np.log10((1+np.array(resTDVP))/2), c = 'tab:gray',label='TDVP', linestyle = 'solid')
# axs[0].plot(t,np.log10((1+s_x_opt)/2),'k', label = 'TEMPO',linestyle = 'dashed')
axs[0].get_xaxis().set_visible(False)
axs[0].set_ylabel(r'$\log(P_+)$')
axs[0].set_yticks([0,-1,-2,-3,-4])
axs[0].set_ylim([-5.2,-2.2])
axs[0].set_xlim([7.5,11.1])
axs[1].plot(t_list_half[0:num_steps_half],x0/2/np.pi*2)
axs[1].set_xlabel(r'$t \, (\mathrm{ns})$')
axs[1].set_ylabel(r'$\omega_q/2\pi \,(\mathrm{GHz})$')
axs[1].set_yticks([4,5,6,7])
axs[1].set_xlim([7.5,11.1])


data = x0 - np.mean(x0)
ps = np.abs(np.fft.fft(data))**2
time_step = dt_half
freqs = np.fft.fftfreq(data.size, time_step)
idx = np.argsort(freqs)
axs[2].plot(freqs[idx], ps[idx]/10000, color = 'k')
axs[2].set_xlim([0,20])
axs[2].set_xlabel(r'$\omega/2\pi\,(\mathrm{GHz})$')
axs[2].set_ylabel(r'$\mathrm{PSD \,(a.u.)}$')

def j_function(w):
        if w > omega_cutoff/5:
            return 2*alpha*w*w**2/(w**2+(omega_cutoff**2/sigma-w**2/sigma)**2)*np.exp(-w/omega_cutoff)
        else: 
            return 0

w_list = np.linspace(0,20,1000)
j_list = [j_function(2*np.pi*w-omega_cutoff) for w in w_list]

axs2 = axs[2].twinx()
axs2.plot(w_list,j_list, color = 'r')
axs2.set_xlim([0,20])
axs2.set_ylabel(r'$J(\omega-\omega_q^0)$', color = 'r')
axs2.tick_params(axis ='y', labelcolor = 'red') 




for ax in axs:
    ax.legend(fontsize='5')

axs[0].set_position([a,1-b-h,w,h])
axs[1].set_position([a,1-b-2*h,w,h])
axs[2].set_position([a,1-b-3*h-0.13,w,h])


for ax, label in zip(axs,['(a)','(b)','(c)']):
    ax.text(
    0.2, 0.7, label, transform=(
        ax.transAxes + ScaledTranslation(-20/72, +7/72, fig.dpi_scale_trans)),
    fontsize='small', va='bottom', fontfamily='serif')

plt.savefig(os.path.join(SCRIPT_DIR, "longpaper_fig4_lorentzian.pdf"),bbox_inches='tight')
# plt.tight_layout(h_pad = 0.0)
plt.show()



# final phase of oscillators

plt.figure()

wq_prot = 2*x0
f_0_vec = -0.5*gk_vec/(wq_prot[0]+wk_vec)
f_sol = tdvp_sol(wq_prot+0.0001)
y_sol = np.array([(f_sol[:,j]-f_0_vec) for j in range(0,num_steps_half)]).T
angles = np.angle(y_sol)[:,-1]/np.pi
angles[np.abs(np.diff(angles, append=0)) > 0.5] = np.nan


plt.plot((wk_vec+omega_cutoff)/2/np.pi, angles)
plt.xlim([0,20])
plt.ylim([-1,1])
plt.xlabel(r'$(\omega_k+\omega_q^0)/2\pi \,(\mathrm{GHz})$')
plt.ylabel(r'$\mathrm{arg} (q_k(t_f))/\pi $')
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "longpaper_fig5_lorentzian.pdf"),bbox_inches='tight')
plt.show()




# # final amplitude of oscillators

# plt.figure()

# wq_prot = 2*x0
# f_sol = tdvp_sol(wq_prot+0.0001)


# plt.plot(t_list_half,np.linalg.norm(f_sol,axis=0)**2)
# plt.show()
