"""Run with python -X utf8 -B verify.py. Verification and extraction only."""
from pathlib import Path
import sys, csv, hashlib, base64
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from scripts import figure_evidence as ev
from src.model import NvidiaSobelCNN
from src.dip.roi import crop_road
out = here/'evidence'
out.mkdir(exist_ok=True)

def table(name, header, rows, delim=','):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        w = csv.writer(f, delimiter=delim, lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)

def raster(name, a):
    if a.dtype != np.uint8:
        assert a.min() >= 0 and a.max() <= 1
        a = np.rint(255*a).astype('uint8')
    if a.ndim == 3:
        a = cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(out/(name+'.png')), a)

def shape(v):
    return 'x'.join(map(str,v.shape))

torch.set_num_threads(1)
torch.set_grad_enabled(False)
trace = ev.trace()  # independent assertions, including kernel values and strict checkpoint digest
ckpt = ev.ROOT/'simulator_experiments/nvidia_sobel_recovery/best_model.pth'
net = NvidiaSobelCNN().eval()
net.load_state_dict(torch.load(ckpt,weights_only=True,map_location='cpu'),strict=True)
assert 'sobel' not in net.state_dict() and not net.sobel.requires_grad
layers, capture = [], {}
def record(layer,args,result):
    v=args[0]
    if isinstance(layer, nn.Conv2d) and not capture:
        capture['concat']=v
    fields=[getattr(layer,k,('-',))[0] for k in ('kernel_size','stride','padding')]
    layers.append([type(layer).__name__,shape(v),shape(result),*fields,
                   sum(p.numel() for p in layer.parameters() if p.requires_grad)])
for m in [*net.features,*net.regressor]:
    m.register_forward_hook(record)
def whole(m,args,result):
    capture.update(x=args[0],y=result)
net.register_forward_hook(whole)
env=dict(model=net,cv2=cv2,torch=torch,np=np,base64=base64,crop_road=crop_road)
ev.run_nodes([ev.definition(ev.DRIVE,'predict')],env)
pred = env['predict'](base64.b64encode((ev.SAMPLES/'011290.jpg').read_bytes()))
x,joined = capture['x'],capture['concat']
gray=.299*x[:,:1]+.587*x[:,1:2]+.114*x[:,2:3]
g=F.conv2d(F.pad(gray,(1,)*4,mode='replicate'), net.sobel)
E=g.square().sum(1,keepdim=True).sqrt().clamp(0,1)
assert torch.equal(joined,torch.cat((x,E),1))
assert shape(x)=='1x3x66x200' and shape(capture['y'])=='1'
assert sum(r[-1] for r in layers)==trace.total
table('model_architecture.tsv','module input_NCHW output_NCHW kernel stride padding trainable',
    [['RGB+fixed_Sobel',shape(x),shape(joined),3,1,'replicate_1',0]]+layers+
    [['squeeze(1)',layers[-1][2],shape(capture['y']),'-','-','-',0]],'\t')
for name,a in zip(('frame','roi','rgb'),trace.planes[:3]):
    raster(name,a)
for name,plane in [('gray',gray[0,0]),('gx',g[0,0]),('gy',g[0,1]),('edge',E[0,0])]:
    raster(name, ((plane+1)/2 if name.startswith('g') and len(name)==2 else plane).numpy())
np.savez_compressed(out/'planes.npz',rgb=x.numpy(),gray=gray.numpy(),G=g.numpy(),E=E.numpy())
views,labels,offset,dx=ev.recovery()
assert offset==.2 and dx==-14 and np.allclose(labels,[.05,-.15,-.35,-.15,-.29,.29])
names='left center right original shifted mirrored'.split()
for n,v in zip(names,views): raster(n,v)
table('recovery.csv','view label',zip(names,labels))
roles=ev.split()
assert [i for i,r in enumerate(roles) if r=='val']==[3,10,17]
assert [i for i,r in enumerate(roles) if r=='test']==[5,12,19]
table('split.csv','block role',enumerate(roles))
table('speed.csv','absolute_command target_mph',zip(*ev.control()))
hist, selected, paired=ev.records()
table('validation.csv','row experiment epoch mae turn balanced straight',
      [[i,k,int(r['epoch']),r['mae'],r['turn_mae'],r['balanced_mae'],r['straight_mae']]
       for i,(k,r) in enumerate(zip(ev.PUBLIC,selected),1)])
table('paired.csv','seed control unsharp roi40 leaky',
      [[seed,*[paired[k][seed] for k in ev.PAIRS]] for seed in sorted(paired['control'])])
for name,a,b in [('sharpen','control','unsharp'),('activation','roi40','roi40_leaky')]:
    table(name+'.csv','row seed before after delta',
        [[i,s,paired[a][s],paired[b][s],paired[b][s]-paired[a][s]]
         for i,s in enumerate(sorted(paired[a]),1)])
(out/'trace.txt').write_text(f"""torch {torch.__version__}, OpenCV {cv2.__version__}, numpy {np.__version__}
{ckpt.name} sha256 {hashlib.sha256(ckpt.read_bytes()).hexdigest()}
{net}
trainable {trace.total}
011290.jpg raw {pred}
Sobel buffer {net.sobel}
Conv1 input exactly equals concatenation of x and reconstructed E.
Gx, Gy preview encodes [-1,1] at [0,255]. Other scalar PNGs use [0,1].
See planes.npz for unquantized float32 arrays (NCHW, G order x then y).
""",encoding='utf8')
from statistics import mean, stdev
assert all(not isinstance(m,(nn.modules.batchnorm._BatchNorm,nn.MaxPool2d,nn.AvgPool2d,nn.AdaptiveAvgPool2d)) for m in net.modules())
assert isinstance(net.regressor[-1],nn.Linear) and net.regressor[-1].out_features==1
assert all(m.alpha==1 for m in net.modules() if isinstance(m,nn.ELU))
assert ev.control()==([0,.03,.06,.10,.20,.30,.60,1],[30,30,25,20,16,13,10,8])
assert [min(range(4),key=lambda i:selected[i][k]) for k in ('mae','turn_mae','balanced_mae')]==[1,2,1]
assert len(hist)==24 and min(hist,key=lambda r:r['balanced_mae'])['epoch']==17
table('summary.csv','condition mean sd',[[k,mean(paired[k].values()),stdev(paired[k].values())] for k in ev.PAIRS])
for code,first,last in [('crop25','control','unsharp'),('crop40','roi40','roi40_leaky')]:
    table(code+'.csv','condition s42 s123 s2026 s3407',[[i,*[paired[key][seed] for seed in sorted(paired[key])]] for i,key in enumerate((first,last))])
for n in ['031970','033850','011290','022570','road-000430','road-000780','overlay-000430','overlay-000780']:
    ev.read_image(n+'.jpg')
print('Verified public runs, four seed pairs per contrast, controller knots and model trace.')
