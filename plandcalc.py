# %%
import oqupy
import oqupy.operators as op
import scipy.integrate as spi
import numpy as np

from oqupy.tti_tempo import TTITempo
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import minimize,Bounds

pt_parameters = {'epsrel':10**(-7),
                 'alpha':0.1,
                 'omega_cutoff':1,                 
                 'temp':0.131,
                 'dt':0.2} #0.25

omega_cutoff = pt_parameters['omega_cutoff']
alpha = pt_parameters['alpha']
temperature = pt_parameters['temp']
epsrel = pt_parameters['epsrel']
dt=pt_parameters['dt']

# spectral density (without cutoff)
def j(w):
    return 2*alpha*w

# %%

correlations = oqupy.PowerLawSD(alpha=alpha,
                                zeta=1,
                                cutoff=omega_cutoff,
                                cutoff_type='exponential',
                                temperature=temperature)
bath = oqupy.Bath(op.sigma("z")/2.0, correlations)
parameters=oqupy.TempoParameters(dt=dt,epsrel=epsrel,dkmax=500)

# %%
u=0.01
correlationscf=oqupy.counting_bath_correlations.CustomCountingSD_analytical(j_function=j,cutoff=omega_cutoff,u=u,
                                                 cutoff_type='exponential',temperature=temperature)

bathcf = oqupy.Bath(op.sigma("z")/2.0, correlationscf)

# %%
# Demonstration of TTI-TEMPO with heat markerss
# Calculates the heat absorption by a qubit, initially in equilibrium with the bath at splitting inisplit,
# as that splitting is reduced to zero over a time t_prot

pt_var=TTITempo(bath,start_time=0.0,parameters=parameters)
process_tensor_var = pt_var.get_process_tensor()

pt_varcf=TTITempo(bathcf,start_time=0.0,parameters=parameters)

process_tensor_varcf = pt_varcf.get_process_tensor()

# %%
# set up a linear ramp starting in thermal equilibrium at splitting inisplit
inisplit=1.0
# choose initial state to be thermal equilibrium given hamiltonian inisplit*(sigmax/2)
z=2*np.cosh(inisplit/(2*temperature))
pupx=np.exp(-inisplit/(2*temperature))/z
pdnx=np.exp(+inisplit/(2*temperature))/z

rhoini=oqupy.operators.spin_dm('x+')*pupx+oqupy.operators.spin_dm('x-')*pdnx

for t_prot in [300]:

   fig,axs=plt.subplots(3)

   num_steps=int(t_prot/dt)

   def hx(t):
      return inisplit*(1-t/t_prot)
   
   def hamiltonian_t(t):
      return op.sigma('x')*hx(t)/2

   system = oqupy.TimeDependentSystem(hamiltonian_t)

   # compute dynamics

   dynamics=oqupy.compute_dynamics(
   process_tensor=[process_tensor_var],        
   system=system,
   initial_state=rhoini,
   start_time=0,
   num_steps=num_steps)
   t, s_x = dynamics.expectations(op.sigma('x'), real=True)

   # compute heats

   dynamicscf = oqupy.compute_dynamics(
   process_tensor=[process_tensor_varcf],        
   system=system,
   initial_state=rhoini,
   start_time=0,
   num_steps=num_steps)

   heats=dynamicscf.states.trace(axis1=1,axis2=2).imag/u

   axs[0].plot(t,heats,label=t_prot)
   axs[0].set_xlabel(r'$t$')
   axs[0].set_ylabel(r'$\langle Q \rangle$')
   axs[1].plot(t,s_x)
   axs[1].set_xlabel(r'$t$')
   axs[1].set_ylabel(r'$\langle \sigma_x \rangle$')
   axs[2].plot(t,[hx(tme) for tme in t])
   plt.legend()
   plt.show()


# %%
def vneumannentropy(rho):
    probs=np.linalg.eigvalsh(rho)
    return -np.sum(probs*(np.log(probs)))

# %%
# landauer limit
ll=temperature*(vneumannentropy(dynamics.states[-1])-vneumannentropy(rhoini))
print('Landauer limit ',ll)
print('Achieved Q ',-heats[-1])
print('Percentage of Landauer achieved ',-100*heats[-1]/ll)
# dynamics using a switched coupling using a PT
# with a constant Hamiltonian
# in comparison to a constant coupling
# %%
tf=50
num_steps=int(tf/dt)
inisplit=1.0
# choose initial state to be thermal equilibrium given hamiltonian inisplit*(sigmax/2)
if (temperature>0):
    z=2*np.cosh(inisplit/(2*temperature))
    pupx=np.exp(-inisplit/(2*temperature))/z
    pdnx=np.exp(+inisplit/(2*temperature))/z
else:
    pupx=0
    pdnx=1

# time-dependent system-environment coupling
# compute the dynamics of a qubit with constant splitting, 
# for (i)time-independent system-environment coupling, and (ii)a smooth switch on
# of the system-environment coupling

rhoini=oqupy.operators.spin_dm('x+')*pupx+oqupy.operators.spin_dm('x-')*pdnx

system=oqupy.System(inisplit*op.sigma('x')/2)

# %%
# smooth switching function
lamconst=2
def smswitch(t):
    if t<=tf:
        return (0.1+0.9*(t**lamconst/(t**(lamconst)+(tf-t)**(lamconst))))
    else:
        return 1.0
smv=np.vectorize(smswitch)
alpha_tramp=smv(np.arange(num_steps)*dt)

# %%
pttempotest=oqupy.pt_tempo_compute(bath=bath,
                             start_time=0,
                             end_time=50,
                             parameters=parameters,
                             alpha_t=np.ones(num_steps),
                             extra_dim=True)
pttempotestswitch=oqupy.pt_tempo_compute(bath=bath,
                             start_time=0,
                             end_time=50,
                             parameters=parameters,
                             alpha_t=alpha_tramp,
                             extra_dim=True)

dynamicspttest=oqupy.compute_dynamics(
    process_tensor=pttempotest,        
    system=system,
    initial_state=rhoini,
    start_time=0)

dynamicspttestswitch=oqupy.compute_dynamics(
    process_tensor=pttempotestswitch,        
    system=system,
    initial_state=rhoini,
    start_time=0)

t,sx=dynamicspttest.expectations(op.sigma('x'),real=True)
t2,sx2=dynamicspttestswitch.expectations(op.sigma('x'),real=True)

poldp=spi.quad(lambda x: correlations.spectral_density(x)/(4.0*(x+inisplit)**2),0,30)[0]
polpred=-np.exp(-2*poldp)

fig,ax=plt.subplots(1)
ax.plot(t,sx,'o',label='Constant coupling')
ax.plot(t2,sx2,label='Smooth switch')
ax.axhline(polpred,label='Polaron result')
ax.legend()
plt.show()

# %%
# Comparison of the heat transfers at the final time 
# in the two cases above

pttempotestheat=oqupy.pt_tempo_compute(bath=bathcf,
                             start_time=0,
                             end_time=tf,
                             parameters=parameters,
                             alpha_t=np.ones(num_steps),
                             extra_dim=True)

pttempotestheatswitch=oqupy.pt_tempo_compute(bath=bathcf,
                             start_time=0,
                             end_time=tf,
                             parameters=parameters,
                             alpha_t=alpha_tramp,
                             extra_dim=True)

heatdynamicspttest=oqupy.compute_dynamics(
    process_tensor=pttempotestheat,        
    system=system,
    initial_state=rhoini,
    start_time=0)

heatdynamicspttestswitch=oqupy.compute_dynamics(
    process_tensor=pttempotestheatswitch,        
    system=system,
    initial_state=rhoini,
    start_time=0)
# %%
finalheatnoswit=heatdynamicspttest._states[-1].trace().imag/u
finalheatswit=heatdynamicspttestswitch._states[-1].trace().imag/u

polht=spi.quad(lambda x: correlations.spectral_density(x)*x/(4.0*(x+1.0)**2),0,30)[0]

print("Final heats: constant coupling = ", finalheatnoswit, " smooth switch = ", finalheatswit)
print("Polaron = ",polht)

# %%
# Tempo version of the dynamics with the constant/smooth switch couplings
# Should produce the same results as above but much slower 
runtempo=False
if runtempo:
    temporesnoramp=oqupy.tempo_compute(system=system,bath=bath,
                                initial_state=rhoini,
                                start_time=0,
                                end_time=50,
                                parameters=parameters,
                                alpha_t=np.ones(num_steps))

    temporesramp=oqupy.tempo_compute(system=system,
                                bath=bath,
                                initial_state=rhoini,
                                start_time=0,
                                end_time=50,
                                alpha_t=alpha_tramp,
                                parameters=parameters)
    
    t,sx=temporesnoramp.expectations(op.sigma('x'))
    t2,sx2=temporesramp.expectations(op.sigma('x'))

    fig,ax=plt.subplots(1)
    ax.plot(t,sx,'o',label='Constant coupling')
    ax.plot(t2,sx2,label='Ramp')
    ax.legend()
    ax.set_ylim(-1,-0.9)
    ax2=ax.twinx()
    ax2.set_ylim(0,1)
    #ax2.plot(t,alpha_tramp,label='Coupling function')
    ax2.legend()

    plt.show()

# %%
# tempo version of the heats with the constant/smooth switch
# this allows the heat to be computed at any time, not just the final one

runtempoheats=False
if runtempoheats:
    temporesheatnoramp=oqupy.tempo_compute(system=system,bath=bathcf,
                                initial_state=rhoini,
                                start_time=0,
                                end_time=tf,
                                parameters=parameters,
                                alpha_t=np.ones(num_steps))

    temporesheatramp=oqupy.tempo_compute(system=system,bath=bathcf,
                                initial_state=rhoini,
                                start_time=0,
                                end_time=tf,
                                parameters=parameters,
                                alpha_t=alpha_tramp)
else:
    temporesheatnoramp=heatdynamicspttest
    temporesheatramp=heatdynamicspttestswitch


heats=temporesheatnoramp.states.trace(axis1=1,axis2=2).imag/u
heatsramp=temporesheatramp.states.trace(axis1=1,axis2=2).imag/u

fig,ax=plt.subplots(1)
polht=spi.quad(lambda x: correlations.spectral_density(x)*x/(4.0*(x+1.0)**2),0,30)[0] # heat transferred in polaron
polht2=spi.quad(lambda x: correlations.spectral_density(x)*x/(2.0*(x+1.0)**2),0,30)[0]
ax.plot(temporesheatnoramp._times,heats,label='Instant switch')
ax.plot(temporesheatramp._times,heatsramp,label='Smooth switch')
ax.axhline(polht)
ax.axhline(polht2)
#ax.axhline(2*polht)
#ax.set_ylim(0,0.05)
ax.legend()
plt.show()




# %%
