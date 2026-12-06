# Legend-vote semantic segmentation with Open Vision Banana 4B.
# Point DATA_ROOT at a directory that already contains a licensed copy of
# the selected images: meta.json plus {image_id:012d}.jpg and {image_id:012d}_gt.png.
# Images and annotations are not included in this repository.
# OUT defaults to ./output. Example:
#   DATA_ROOT=data_sel OUT=output python run.py
PALETTE='[[8, 4, 249], [10, 255, 2], [255, 0, 13], [2, 204, 254], [111, 108, 10], [114, 0, 88], [255, 249, 23], [42, 254, 183], [13, 117, 248], [255, 8, 232], [255, 186, 205], [1, 77, 78], [255, 255, 182], [119, 0, 1], [255, 148, 8], [255, 7, 137], [8, 148, 4], [1, 21, 62], [4, 2, 115], [255, 121, 108], [52, 28, 2], [206, 162, 253], [130, 203, 178], [174, 255, 110], [130, 109, 140], [165, 82, 230], [5, 72, 13], [177, 145, 110], [191, 172, 5], [4, 133, 209], [167, 94, 9], [255, 255, 255], [215, 103, 173], [162, 72, 87], [119, 171, 86], [255, 177, 109], [0, 255, 255], [6, 82, 255], [245, 5, 79], [188, 19, 254], [30, 248, 118], [70, 65, 150], [17, 135, 93], [157, 188, 212], [255, 253, 120], [160, 4, 152], [168, 255, 4], [178, 251, 165], [132, 183, 1], [1, 136, 159], [220, 77, 1], [32, 0, 177], [101, 55, 0], [1, 84, 130], [176, 1, 73], [246, 104, 142], [228, 203, 255], [255, 99, 233], [119, 146, 111], [155, 95, 192], [97, 0, 35], [190, 1, 25], [255, 216, 177], [61, 7, 52], [182, 106, 80], [107, 66, 71], [32, 192, 115], [152, 239, 249], [254, 169, 147], [97, 222, 42], [138, 184, 254], [27, 36, 49], [254, 1, 177], [252, 192, 6], [34, 66, 199], [31, 9, 84], [4, 216, 178], [55, 62, 2], [187, 63, 63], [194, 0, 120], [152, 86, 141], [125, 127, 124], [136, 151, 23], [226, 202, 118], [200, 172, 169], [240, 131, 58], [200, 127, 137], [139, 136, 248], [86, 132, 174], [168, 60, 9], [172, 126, 4], [2, 193, 77], [140, 255, 219], [15, 155, 142], [185, 204, 129], [131, 101, 57], [78, 81, 139], [99, 45, 233], [42, 126, 25], [102, 124, 62], [168, 125, 194], [244, 208, 84], [145, 9, 81], [2, 216, 233], [208, 228, 41], [109, 90, 207], [217, 79, 245], [75, 0, 110], [253, 177, 71], [123, 88, 4], [45, 254, 84], [101, 171, 124], [5, 71, 42], [198, 159, 89], [110, 203, 60], [201, 76, 190], [191, 119, 246], [65, 2, 0], [201, 100, 59], [1, 115, 113], [41, 70, 91], [153, 117, 112], [108, 52, 97], [255, 223, 34], [184, 255, 235], [255, 249, 208], [255, 105, 175], [255, 71, 76], [208, 254, 29], [170, 166, 98], [172, 187, 13], [222, 12, 98], [152, 94, 43], [255, 114, 76], [249, 115, 6], [221, 133, 215], [113, 170, 52], [130, 202, 252], [58, 229, 127], [149, 46, 143], [155, 229, 170], [1, 101, 252], [128, 249, 173], [254, 130, 140], [60, 65, 66], [199, 71, 103], [197, 201, 199], [116, 40, 2], [6, 177, 196], [239, 64, 38], [81, 101, 114], [209, 255, 189], [126, 30, 156], [254, 75, 3], [99, 139, 39], [211, 182, 131], [212, 255, 255], [78, 5, 80], [40, 124, 55], [204, 253, 127], [81, 112, 215], [165, 163, 145], [113, 159, 145], [117, 253, 99], [200, 118, 6], [10, 221, 8], [247, 2, 42], [1, 56, 106], [57, 173, 72], [203, 157, 6], [245, 4, 201], [134, 119, 95], [75, 97, 19], [24, 5, 219], [157, 2, 22], [6, 180, 139], [67, 107, 173], [115, 74, 101], [164, 190, 92], [111, 194, 118], [97, 225, 96], [117, 141, 163], [255, 171, 15], [143, 182, 123], [212, 106, 126], [254, 70, 165], [171, 126, 76], [172, 134, 168], [140, 0, 52], [190, 1, 60], [149, 163, 166], [253, 255, 82], [36, 188, 168], [214, 72, 215], [252, 134, 170], [196, 85, 8], [142, 229, 63], [3, 57, 248], [85, 57, 204], [194, 146, 161]]'
import os, sys, subprocess, time, json, csv, random, base64, io, zipfile, traceback
os.environ['OMP_NUM_THREADS']='4'
os.environ['TOKENIZERS_PARALLELISM']='false'
OUT=os.environ.get('OUT','output'); os.makedirs(OUT,exist_ok=True)
class Tee:
 def __init__(self, stream): self.stream=stream
 def write(self,s): self.stream.write(s); self.stream.flush(); open(OUT+'/log.txt','a').write(s)
 def flush(self): self.stream.flush()
sys.stdout=Tee(sys.stdout); sys.stderr=Tee(sys.stderr)
try:
 import numpy as np, torch, diffusers, transformers
 from PIL import Image
 from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
 print('versions',torch.__version__,diffusers.__version__,transformers.__version__,'GPUs',torch.cuda.device_count(),flush=True)
 assert torch.cuda.is_available(), 'GPU unavailable'
 ds=os.environ.get('DATA_ROOT','data_sel')
 print('data_root_env', ds, 'listing', list(os.listdir(ds)) if os.path.isdir(ds) else 'MISSING', flush=True)
 if os.path.isfile(os.path.join(ds,'meta.json')):
  root=ds
 elif os.path.isdir(os.path.join(ds,'data_sel')) and os.path.isfile(os.path.join(ds,'data_sel','meta.json')):
  root=os.path.join(ds,'data_sel')
 elif os.path.isfile(os.path.join(ds,'data.zip')):
  with zipfile.ZipFile(os.path.join(ds,'data.zip')) as z: z.extractall(os.path.join(OUT,'data')); root=os.path.join(OUT,'data','data_sel')
 elif os.path.isfile('data.zip'):
  with zipfile.ZipFile('data.zip') as z: z.extractall(os.path.join(OUT,'data')); root=os.path.join(OUT,'data','data_sel')
 else:
  raise FileNotFoundError('DATA_ROOT must contain meta.json, a data_sel/ folder, or data.zip; got '+ds)
 print('data_root', root, 'meta_ok', os.path.isfile(root+'/meta.json'), flush=True)
 meta=json.load(open(root+'/meta.json')); classes=meta['classes']; nclass=len(classes)
 palette=np.array(json.loads(PALETTE),dtype=np.int32)[:nclass]
 model='FunAILab/Open-Vision-Banana'; ckpt='final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer'
 trans=Flux2Transformer2DModel.from_pretrained(model,subfolder=ckpt,revision='558ea8abe9818b2f72932f6a828cc28e58ccbc6b',torch_dtype=torch.float16)
 pipe=Flux2KleinPipeline.from_pretrained('black-forest-labs/FLUX.2-klein-base-4B',transformer=trans,revision='a3b4f4849157f664bdbc776fd7453c2783562f4d',torch_dtype=torch.float16)
 pipe.enable_model_cpu_offload()
 def confusion(gt,pred):
  good=gt!=255; idx=gt[good].astype(np.int64)*(nclass+1)+np.where(pred[good]==255,nclass,pred[good]).astype(np.int64)
  return np.bincount(idx,minlength=nclass*(nclass+1)).reshape(nclass,nclass+1)
 def miou(cm):
  tp=np.diag(cm[:,:nclass]); union=cm.sum(1)+cm[:,:nclass].sum(0)-tp
  return float(np.mean(tp[union>0]/union[union>0]))
 def one(im,gt,i,j):
  seed=100000+i*100+j; rng=random.Random(seed); perm=list(range(nclass)); rng.shuffle(perm); cols=palette[perm]
  mapping={c:[int(x) for x in col] for c,col in zip(classes,cols)}
  prompt=('[TASK: SEMANTIC_SEGMENTATION] Generate a semantic segmentation visualization of the input image, using this color mapping: '+json.dumps(mapping)+' Color each pixel of a listed class with its color and leave everything else black. Output only the segmentation visualization image.')
  t=time.monotonic(); pred=pipe(prompt=prompt,image=im,guidance_scale=3.5,num_inference_steps=28,generator=torch.Generator(device='cuda').manual_seed(seed)).images[0]; sec=time.monotonic()-t
  arr=np.array(pred.resize(im.size,Image.Resampling.NEAREST).convert('RGB'),dtype=np.int32)
  if arr.max()==0: raise RuntimeError('all-black output: possible fp16 numerical failure')
  # Chunk to keep host memory bounded. Include black as an explicit void target.
  pal=np.vstack([cols,[0,0,0]]); flat=arr.reshape(-1,3); decoded=np.empty(len(flat),np.uint8)
  for start in range(0,len(flat),32768):
   d=((flat[start:start+32768,None,:]-pal[None,:,:])**2).sum(2); idx=d.argmin(1); decoded[start:start+len(idx)]=np.where(idx==nclass,255,idx)
  dec=decoded.reshape(gt.shape); return dec,sec,seed,miou(confusion(gt,dec))
 def load(i):
  image_id=meta['images'][i]['image_id']; name=f'{image_id:012d}'; im=Image.open(root+'/'+name+'.jpg').convert('RGB'); gt=np.array(Image.open(root+'/'+name+'_gt.png')); return image_id,im,gt
 image_id,im,gt=load(0)
 # Explicit 512-pixel short side, both dimensions multiples of 16.
 def resize(im,gt):
  w,h=im.size; scale=512/min(w,h); size=(round(w*scale/16)*16,round(h*scale/16)*16)
  return im.resize(size,Image.Resampling.LANCZOS),np.array(Image.fromarray(gt).resize(size,Image.Resampling.NEAREST))
 im,gt=resize(im,gt); pilots=[]
 for j in range(2):
  dec,sec,seed,score=one(im,gt,0,j); pilots.append((dec,sec,seed,score)); print('PILOT',j,'seconds',sec,'miou',score,flush=True)
 # Keep within approximately 2.5 hours, reserving 20 minutes for startup and saving.
 meansec=np.mean([p[1] for p in pilots]); budget=6600; nimg=min(20,int(budget/(20*meansec)))
 kmax=20
 if nimg<8:
  nimg=8; kmax=max(2,min(20,int(budget/(nimg*meansec))))
 print('plan',nimg,'images',kmax,'passes each, pilot mean seconds',meansec,flush=True)
 ks=[k for k in [1,3,5,10,20] if k<=kmax]; rows=[]; totals={k:np.zeros((nclass,nclass+1),np.int64) for k in ks}; pass_totals=[np.zeros((nclass,nclass+1),np.int64) for j in range(kmax)]
 for i in range(nimg):
  image_id,im,gt=load(i); im,gt=resize(im,gt); counts=np.zeros((nclass+1,*gt.shape),dtype=np.uint8)
  for j in range(kmax):
   dec,sec,seed,score=pilots[j] if i==0 and j<2 else one(im,gt,i,j)
   idx=np.where(dec==255,nclass,dec); np.put_along_axis(counts,idx[None,:,:],np.take_along_axis(counts,idx[None,:,:],axis=0)+1,axis=0)
   pass_totals[j]+=confusion(gt,dec); rows.append({'image_id':image_id,'pass':j+1,'seed':seed,'seconds':sec,'image_miou':score})
   if j+1 in ks:
    vote=counts.argmax(axis=0).astype(np.uint8); vote[vote==nclass]=255; totals[j+1]+=confusion(gt,vote)
    if i==0 and (j==0 or j+1==max(ks)): Image.fromarray(vote).save(OUT+f'/example_vote_{j+1}.png')
   print('image',i+1,'/',nimg,'pass',j+1,'/',kmax,'seconds',round(sec,2),'miou',round(score,4),flush=True)
   with open(OUT+'/per_pass.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
  if i==0: im.save(OUT+'/example_image.png'); Image.fromarray(gt).save(OUT+'/example_gt.png')
 with open(OUT+'/vote_curve.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['k','miou','single_mean','single_std','n_images','seconds_per_pass']); w.writeheader(); single=[miou(c) for c in pass_totals]
  for k in ks: w.writerow({'k':k,'miou':miou(totals[k]),'single_mean':np.mean(single),'single_std':np.std(single),'n_images':nimg,'seconds_per_pass':np.mean([x['seconds'] for x in rows])})
 json.dump({'classes':classes,'n_images':nimg,'passes':kmax,'pilot_seconds':list(map(float,[p[1] for p in pilots])),'model':model,'checkpoint':ckpt,'torch':torch.__version__,'diffusers':diffusers.__version__,'transformers':transformers.__version__,'device':torch.cuda.get_device_name(0),'elapsed_note':'per-pass inference only','metric':'dataset pooled class IoU; GT void ignored; prediction void counts as false negative; mean over classes with nonzero union'},open(OUT+'/run_info.json','w'),indent=2)
 print('COMPLETE',flush=True)
except Exception:
 traceback.print_exc(); raise
