import numpy as np
from PIL import Image, ImageFilter
W,H=264,78
def smooth_noise(shape,scale,rng):
    small=rng.random((max(2,shape[0]//scale[0]),max(2,shape[1]//scale[1])))
    im=Image.fromarray((small*255).astype('uint8')).resize((shape[1],shape[0]),Image.BICUBIC)
    return np.asarray(im,dtype=float)/255
def edge(n,rng,amp):
    w=np.cumsum(rng.normal(0,1,n));w-=np.linspace(w[0],w[-1],n)
    w=np.convolve(w,np.ones(3)/3,'same');w=w/ (np.abs(w).max()+1e-6)*amp
    w+=rng.normal(0,amp*.35,n)  # small fibrous jitter
    return w
for k,seed in enumerate([7,21]):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[0:H,0:W].astype(float)
    base=np.array([224,212,190],float)
    low=smooth_noise((H,W),(26,40),rng)-.5          # blotchy density
    crepe=smooth_noise((H,W),(1,3),rng)-.5          # fine across-width wrinkles
    crepe=np.asarray(Image.fromarray(((crepe+.5)*255).astype('uint8')).filter(ImageFilter.GaussianBlur(.6)),float)/255-.5
    grain=rng.normal(0,1,(H,W))*.5
    shade=low*14+crepe*9+grain*3
    rgb=base[None,None,:]+shade[...,None]
    # slightly darker along long edges
    d=np.minimum(y,H-1-y);rgb-= (np.clip(3-d,0,3)*5)[...,None]
    alpha=0.80+low*0.10+crepe*0.04
    # torn ends
    pad=10
    le=pad+edge(H,rng,4.5); re=W-pad+edge(H,rng,4.5)
    m=(x>=le[:,None])&(x<=re[:,None])
    soft=np.clip(np.minimum(x-le[:,None],re[:,None]-x)+0.8,0,1)
    a=np.clip(alpha*soft*m,0,1)
    # torn edge fibers a bit lighter/more opaque
    near=np.clip(1-np.minimum(np.abs(x-le[:,None]),np.abs(x-re[:,None]))/2.5,0,1)
    rgb+=near[...,None]*6
    out=np.dstack([np.clip(rgb,0,255),a*255]).astype('uint8')
    Image.fromarray(out,'RGBA').save(f'images/tape/tape-{k+1}.webp',quality=82,method=6)
    Image.fromarray(out,'RGBA').save(f'/tmp/claude-0/shots/tape-{k+1}.png')
