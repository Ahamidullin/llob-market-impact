"""Plot a completed run from its CSV tables."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

out=Path(sys.argv[1])
plt.style.use('style.mplstyle')
s=np.genfromtxt(out/'scaling.csv',delimiter=',',names=True)
r=s['r']
blue='#0061ad'
fig,axs=plt.subplots(1,2,figsize=(9,4.55),layout='constrained')
for ax in axs:
    ax.set(xscale='log',yscale='log',xlim=(.1,1000),xlabel=r'$m_0/J$')
    ax.set_box_aspect(1)
    ax.xaxis.set_major_locator(FixedLocator([.1,1,10,100,1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    ax.tick_params(which='both',top=True,right=True)
for ax,key,weak,strong,ylim,ylabel,labels in [
    (axs[0],'Y',np.sqrt(r/np.pi),np.sqrt(2)*np.ones_like(r),(.2,1.7),r'$I(Q)/\sqrt{DQ/J}$',
     [r'$A/\sqrt{r}$',r'$\sqrt{2}$',r'$\sqrt{r/\pi}$']),
    (axs[1],'A',r/np.sqrt(np.pi),np.sqrt(2*r),(.05,100),r'$I(Q)/\sqrt{DT}$',
     [r'$A$',r'$\sqrt{2r}$',r'$r/\sqrt{\pi}$'])]:
    ax.plot(r,s[key],color=blue,label=labels[0])
    ax.plot(r,strong,':',lw=1.6,color=blue,label=labels[1])
    ax.plot(r,weak,'--',lw=1.15,color='#373e42',label=labels[2])
    ax.set(ylim=ylim,ylabel=ylabel)
    ticks=[1] if key=='Y' else [.1,1,10,100]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    ax.legend(loc='lower right',frameon=False,fontsize=9)
def export(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(out/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
export(fig,'figure2')
b=np.genfromtxt(out/'book.csv',delimiter=',',names=True)
fig,ax=plt.subplots(figsize=(6,3),layout='constrained')
ax.axhline(0,color='.8',lw=.8)
ax.axvline(0,color='.8',lw=.8)
ax.plot(b['y'],b['phi'],color=blue,label='Стационарный профиль (4)')
ax.plot(b['y'],b['phi_linear'],'--',lw=1.3,color='#354349',label='Касательная (6)')
ax.set(xlabel=r'$y$  (ед. цены)',ylabel=r'$\varphi$  (объём / цена)',ylim=(-1.5,1.5))
ax.legend(frameon=False,fontsize=9)
export(fig,'stationary')
