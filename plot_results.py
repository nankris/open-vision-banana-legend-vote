import json, csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
p=Path(__file__).resolve().parent / 'results'
with (p/'vote_curve.csv').open() as f: rows=list(csv.DictReader(f))
x=[int(r['k']) for r in rows]; y=[100*float(r['miou']) for r in rows]; mean=100*float(rows[0]['single_mean']); sd=100*float(rows[0]['single_std'])
fig,ax=plt.subplots(figsize=(7,4)); ax.plot(x,y,'o-',label='Cumulative vote'); ax.axhline(mean,ls='--',color='gray',label='Single-pass mean'); ax.axhspan(mean-sd,mean+sd,color='gray',alpha=.2,label='Single-pass ±1 SD'); ax.set(xlabel='Number of passes',ylabel='Dataset mIoU (%)',xticks=x); ax.legend(); fig.tight_layout(); fig.savefig(p/'vote_curve.png',dpi=180); plt.close(fig)
_need=['example_image.png','example_gt.png','example_vote_1.png', f'example_vote_{max(x)}.png']
if all((p/n).exists() for n in _need):
    meta=json.load(open(p/'run_info.json')); k=max(x); palette=np.array([[0,0,0],[128,64,128],[244,35,232],[70,70,70],[190,153,153],[250,170,30],[107,142,35],[70,130,180],[220,20,60],[0,0,142],[0,60,100],[0,0,70],[119,11,32],[0,0,230]],dtype=np.uint8)
    def color(name):
     a=np.array(Image.open(p/name)); return palette[np.where(a==255,0,a+1)]
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    for ax,img,title in zip(axes,[Image.open(p/'example_image.png'),color('example_gt.png'),color('example_vote_1.png'),color(f'example_vote_{k}.png')],['Input','Ground truth','Single pass',f'{k}-pass vote']): ax.imshow(img); ax.set_title(title); ax.axis('off')
    fig.tight_layout(); fig.savefig(p/'grid.png',dpi=150); plt.close(fig)
else:
    print('Skipping results/grid.png: example images are not shipped (COCO licence). The vote-curve chart was still written.')
