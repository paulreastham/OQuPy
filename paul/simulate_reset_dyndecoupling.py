import sys
sys.path.insert(0,'/Users/easthamp/OQuPy')

import oqupy
import oqupy.operators as op
import scipy.integrate as spi
import numpy as np

from oqupy.tti_tempo import TTITempo
import matplotlib.pyplot as plt
from scipy import special

#plt.style.use('physrev') # Set full path to if physrev.mplstyle is not in the same in directory as the notebook
#plt.rcParams['figure.dpi'] = "300"

omega_cutoff = 2.0*np.pi*5.0
temperature = 0.0

epsrel1 = 10**(-8)
dt1 = 1./omega_cutoff/np.sqrt(3)/4

epsrel2 = 10**(-10) # required to converge alpha = 0.003
dt2 = 1./omega_cutoff/np.sqrt(3)/4

# epsrel3 = 10**(-8) # required for alpha = 0.6, 1.2.
# dt3 = 1./omega_cutoff/np.sqrt(3)/4/10

alpha=0.03
dt=dt1
epsrel=epsrel1

dkmax = 50000
lbx_val = 1.0*np.pi*4.0
ubx_val = 1.0*np.pi*7.0


# --------------------------------

t_max=0.33/alpha

correlations = oqupy.PowerLawSD(alpha=alpha,
                                zeta=1,
                                cutoff=omega_cutoff,
                                cutoff_type='exponential',
                                temperature=temperature)
bath = oqupy.Bath(op.sigma("z")/2.0, correlations)
parameters=oqupy.TempoParameters(dt=dt,epsrel=epsrel,dkmax=dkmax)

pt=TTITempo(bath,start_time=0.0,parameters=parameters)
process_tensor_tebd = pt.get_process_tensor()

#%%
hx=omega_cutoff



#initial_state = op.spin_dm('mixed')
initial_state = op.spin_dm('x-')
sys = oqupy.System(hx*op.sigma('x')/2)

numsteps=int(t_max/dt)

dyn = oqupy.compute_dynamics(system=sys,
                             initial_state=initial_state,
                             num_steps=numsteps,
                             process_tensor=process_tensor_tebd)

#%%
ctrls = oqupy.Control(2)
cstep=1 # add a control every this many steps
cpunitry=op.sigma('x')
cop=op.left_right_super(cpunitry,cpunitry)
#cop=np.identity(4)
#%%

for step in range(int(numsteps/2),numsteps,cstep):
    ctrls.add_single(int(step),cop)

#sys = oqupy.System(0*np.identity(2))
dync = oqupy.compute_dynamics(system=sys,
                             initial_state=initial_state,
                             num_steps=numsteps,
                             process_tensor=process_tensor_tebd,
                             control=ctrls)



#%%
t, sx0 = dyn.expectations(op.sigma('x'), real=True)
t, sxc = dync.expectations(op.sigma('x'), real=True)

fig,ax=plt.subplots(1)

pol = np.log10((1-np.exp(-alpha*(-1+2*np.exp(1)*(-special.expi(-1)))))/2)
#ax.plot(t,np.log10(0.5+sx0/2))
ax.plot(t,sx0)
ax.plot(t,sxc)
ax.set_ylim(-1.2,1.2)
#ax.hlines(pol,t.min(),t.max(),linestyle='dotted')
# %%
