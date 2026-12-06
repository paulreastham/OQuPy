import sys
import os 

# Paths relative to this script, so it runs from any directory.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))  # use this repo's oqupy
import pickle 

import oqupy
import oqupy.operators as op
import numpy as np
import matplotlib.pyplot as plt

plt.style.use(os.path.join(SCRIPT_DIR, '..', 'physrev.mplstyle'))
plt.rcParams['figure.dpi'] = "300"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import minimize,Bounds



# ----------------- Parameters --------------

# --- Bath ----

omega_cutoff = 5.0*2*np.pi
alpha = 0.03
temperature = 0.0
t_max = 11.0
dt = 1./omega_cutoff/np.sqrt(3)/2 
num_steps = int(t_max/dt)
t_list = np.linspace(0,t_max,num_steps)
dt_half = 1./omega_cutoff/np.sqrt(3)/4 # Accounts for the fact that we use half-time propagators.
num_steps_half = int(t_max/dt_half)
t_list_half = np.linspace(0,t_max,num_steps_half)


name = 'alpha{}tmax{}'.format(alpha,t_max)
name_replaced = name.replace('.','-')
name_path = os.path.join(SCRIPT_DIR, name_replaced)

opt_file = open(name_path, 'rb')    
dict_run = pickle.load(opt_file)

x0 = dict_run['optimization_result'].x

a = oqupy.operators.destroy(3)


correlations = oqupy.PowerLawSD(alpha=alpha,
                                zeta=1.0,
                                cutoff=omega_cutoff,
                                cutoff_type='exponential',
                                temperature=temperature)
bath = oqupy.Bath((a+np.conjugate(a.T))/2.0, correlations)
parameters=oqupy.TempoParameters(dt=dt,epsrel=1e-8,dkmax=5000)
pt=oqupy.TTITempo(bath,start_time=0.0,parameters=parameters)

process_tensor_tebd = pt.get_process_tensor()

def discrete_hamiltonian(hx):
        return 2*hx*np.conjugate(a.T)@a + omega_cutoff/10.0/2.0*np.conjugate(a.T)@np.conjugate(a.T)@a@a

system = oqupy.ParameterizedSystem(discrete_hamiltonian)

h_x_0 = np.expand_dims(np.ones(2*num_steps)*omega_cutoff/2,1)
h_x_opt = np.expand_dims(dict_run['optimization_result'].x,1)



initial_state = np.diag([0.5,0.5,0])
# initial_state = np.diag([1.0,1.0,1.0,0])/3
target_state = np.diag([1,0,0])


target_derivative = target_state.T

grad_res_0 = oqupy.state_gradient(
    system=system,
    initial_state=initial_state,
    target_derivative=target_derivative,
    process_tensors=[process_tensor_tebd],
    num_steps=num_steps,
    parameters=h_x_0,
    only_dynamics=True)

dynamics_0 = grad_res_0['dynamics']


t, p0_0 = dynamics_0.expectations(np.diag([1,0,0]), real=True)
t, p1_0 = dynamics_0.expectations(np.diag([0,1,0]), real=True)
t, p2_0 = dynamics_0.expectations(np.diag([0,0,1]), real=True)
# t, p3_0 = dynamics_0.expectations(np.diag([0,0,0,1,0]), real=True)


grad_res_opt = oqupy.state_gradient(
    system=system,
    initial_state=initial_state,
    target_derivative=target_derivative,
    process_tensors=[process_tensor_tebd],
    num_steps=num_steps,
    parameters=h_x_opt,
    only_dynamics=True)

dynamics_opt = grad_res_opt['dynamics']

t, p0_opt = dynamics_opt.expectations(np.diag([1,0,0]), real=True)
t, p1_opt = dynamics_opt.expectations(np.diag([0,1,0]), real=True)
t, p2_opt = dynamics_opt.expectations(np.diag([0,0,1]), real=True)

# p0_opt = p0_0
# p1_opt = p1_0
# p2_opt = p2_0
# p3_opt = p3_0

import scipy, math
from scipy import special

N=10000
c = 10*omega_cutoff/N

def omega_k(k):
    return c*np.abs(k)
def g_k(k):
    return np.sqrt(2*alpha*c*omega_k(k))*np.exp(-omega_k(k)/2/omega_cutoff)

wk_vec = np.array([omega_k(k) for k in range(0,N)])
gk_vec = np.array([g_k(k) for k in range(0,N)])

X=0.0
for i in range(0,10):
    fk_vec = -gk_vec/2/(omega_cutoff+3*omega_cutoff/10.0*X+wk_vec)
    X = np.linalg.norm(fk_vec)**2

p0_pol = 1+np.sum([ ((-1)**p)/(math.factorial(p))*X**(p)*special.factorial2(2*(p)-1) for p in range(1,22)])
p1_pol = np.sum([ ((-1)**p)/(math.factorial(p))*X**(p+1)*special.factorial2(2*(1+p)-1) for p in range(0,22)])
p2_pol = np.sum([ ((-1)**p)/(2*math.factorial(p))*X**(p+2)*special.factorial2(2*(2+p)-1) for p in range(0,22)])
p3_pol = np.sum([ ((-1)**p)/(3*2*math.factorial(p))*X**(p+3)*special.factorial2(2*(3+p)-1) for p in range(0,22)])

a=0.2
b=0.03
w = 0.7
h = 0.5

fig, axs = plt.subplots(2, figsize=(3,2.5))


axs[0].plot(t,(p1_0),'k', label = 'P1x1',linestyle = 'solid')
axs[0].plot(t,(p2_0),'C0', label = 'P2x2',linestyle = 'solid')

# axs[0].plot(t,np.log10(p0_0),'k', label = 'P1x1',linestyle = 'solid')
# axs[0].plot(t,np.log10(p3_0),'C0', label = 'P2x2',linestyle = 'solid')


axs[0].axhline(y=(p1_pol), color = 'k', linestyle = 'dashed', label = 'Polaron')
axs[0].axhline(y=(p2_pol), color = 'C0', linestyle = 'dashed')



axs[0].set_xlabel(r'$t\, (\mathrm{ns})$')
axs[0].set_ylabel(r'$P_n$')
axs[0].set_yscale('log')
axs[0].set_yticks([1e0,1e-2,1e-4])
axs[0].get_xaxis().set_visible(False)
axs[0].xaxis.tick_top()
axs[0].xaxis.set_label_position('top') 
axs[0].text(0.9, 0.95, '(a)', transform=axs[0].transAxes,
      fontsize=8, fontweight='bold', va='top')

axs[1].plot(t,(p1_opt),'k', label = r'$P_1$',linestyle = 'solid')
axs[1].plot(t,(p2_opt),'C0', label = r'$P_2$',linestyle = 'solid')
axs[1].set_yscale('log')
axs[1].set_yticks([1e0,1e-2,1e-4,1e-6])
axs[1].set_xlabel(r'$t\, (\mathrm{ns})$')
axs[1].set_ylabel(r'$P_n$')
axs[1].text(0.9, 0.95, '(b)', transform=axs[1].transAxes,
      fontsize=8, fontweight='bold', va='top')
axs[1].legend( prop={'size': 6})
plt.tight_layout(h_pad = 0.0, w_pad = 0.0)

plt.savefig(os.path.join(SCRIPT_DIR, "longpaper_fig6.pdf"),bbox_inches='tight')
plt.show()