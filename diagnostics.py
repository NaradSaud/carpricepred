"""Plot held-out accuracy and errors for the selected run."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def draw(out):
    p = pd.read_csv(out/'predictions.csv')
    actual = p.actual_usd / 1000
    pred = p.predicted_usd / 1000
    fig, (a,b) = plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={'width_ratios':[1,1]})
    fig.subplots_adjust(left=.085,right=.975,bottom=.19,top=.80,wspace=.46)
    fig.suptitle(f'LightGBM   /   {len(p):,} held-out listings', x=.05, ha='left',fontsize=20,weight='bold')
    a.hexbin(actual,pred,xscale='log',yscale='log',bins='log',mincnt=1,gridsize=65,cmap='Blues',linewidths=.1)
    a.plot([1,500],[1,500],color='#be302d',lw=1.5,ls='--')
    a.set(xlabel='Listed price ($ thousands)',ylabel='Predicted price ($ thousands)')
    ticks=[1,5,10,25,50,100,250,500]
    a.set_xticks(ticks,labels=ticks)
    a.set_yticks(ticks,labels=ticks)
    a.set_title('Predicted vs listed price',loc='left',weight='bold')
    groups = pd.cut(actual, [0,10,20,30,50,100,np.inf],labels=['≤10','10–20','20–30','30–50','50–100','>100'])
    errors = p.residual_usd.abs().groupby(groups,observed=True).mean()
    bars=b.barh(errors.index.astype(str),errors,color='#136a78')
    b.bar_label(bars,labels=[f'${x:,.0f}' for x in errors],padding=5)
    b.set_xlim(0,errors.max()*1.36)
    b.set(xlabel='Mean absolute error (USD)',ylabel='Listed price ($ thousands)')
    b.set_title('Typical error by price band',loc='left',weight='bold')
    b.spines[['top','right']].set_visible(False)
    fig.text(.06,.03,'Darker cells contain more listings. The dashed line marks perfect predictions. Both price axes on the left use a log scale.',fontsize=10)
    fig.savefig(out/'diagnostics.png',dpi=150)
    plt.close(fig)

if __name__ == '__main__':
    draw(Path('artifacts/selected'))
