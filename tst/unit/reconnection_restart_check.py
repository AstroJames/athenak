"""Read uniform 2-D, five-variable Newtonian MHD native checkpoints for tests."""
from pathlib import Path
import struct,json,sys
import numpy as np
def scan(path,assemble=False):
    path=Path(path)
    with path.open('rb') as f:prefix=f.read(40000)
    o=prefix.index(b'<par_end>\n')+10;header=prefix[:o].decode()
    with path.open('rb') as f:f.seek(o);meta=f.read(280)
    nmb,level=struct.unpack_from('<2i',meta,0);size=struct.unpack_from('<9d',meta,8)
    mesh=struct.unpack_from('<19i',meta,80);ind=struct.unpack_from('<19i',meta,156)
    time,dt,cycle=struct.unpack_from('<2di',meta,232)
    with path.open('rb') as f:
        f.seek(o+252);loc=np.frombuffer(f.read(nmb*16),dtype='<i4').reshape(nmb,4).copy();f.read(nmb*4);stride,=struct.unpack('<Q',f.read(8));offset=f.tell()
    assert offset+nmb*stride==path.stat().st_size
    ng,nx,ny,nz=ind[:4];assert nz==1 and ny>1
    sx,sy=nx+2*ng,ny+2*ng
    expected=8*(5*sx*sy+(sx+1)*sy+sx*(sy+1)+2*sx*sy);assert stride==expected
    assert np.all(loc[:,3]==level)
    mapping=np.memmap(path,mode='r',dtype='u1')
    qglobal=np.empty((mesh[2],mesh[1],8)) if assemble else None
    mins=[np.inf,np.inf];divmax=0.;scaled=0.;seen=set()
    for mb in range(nmb):
        at=offset+mb*stride
        def arr(shape):
            nonlocal at
            n=int(np.prod(shape));a=np.ndarray(shape,dtype='<f8',buffer=mapping,offset=at);at+=8*n;return a
        u=arr((5,sy,sx));bx=arr((sy,sx+1));by=arr((sy+1,sx));bz=arr((2,sy,sx));assert at==offset+(mb+1)*stride
        b=np.stack([.5*(bx[:,:-1]+bx[:,1:]),.5*(by[:-1,:]+by[1:,:]),.5*(bz[0]+bz[1])])
        ua=u[:,ng:ng+ny,ng:ng+nx];ba=b[:,ng:ng+ny,ng:ng+nx]
        assert np.isfinite(ua).all() and np.isfinite(ba).all()
        rho=ua[0];p=(5/3-1)*(ua[4]-.5*(np.sum(ua[1:4]**2,axis=0)/rho+np.sum(ba*ba,axis=0)))
        mins[0]=min(mins[0],float(rho.min()));mins[1]=min(mins[1],float(p.min()))
        dx=(size[3]-size[0])/mesh[1];dy=(size[4]-size[1])/mesh[2]
        div=((bx[:,1:]-bx[:,:-1])/dx+(by[1:]-by[:-1])/dy)[ng:ng+ny,ng:ng+nx]
        divmax=max(divmax,float(abs(div).max()));scaled=max(scaled,float(abs(div).max())*min(dx,dy)/max(1.,float(abs(ba).max())))
        if assemble:
            ii,jj=int(loc[mb,0])*nx,int(loc[mb,1])*ny;assert (ii,jj) not in seen;seen.add((ii,jj))
            q=np.concatenate([rho[None],ua[1:4]/rho,p[None],ba]).transpose(1,2,0)
            qglobal[jj:jj+ny,ii:ii+nx]=q
    assert mins[0]>0 and mins[1]>0 and scaled<2e-10
    result={'file':str(path),'nmb':nmb,'nx':mesh[1],'ny':mesh[2],'time':time,'dt':dt,'cycle':cycle,'rho_min':mins[0],'p_min':mins[1],'max_divB':divmax,'scaled_divB':scaled,'bytes':path.stat().st_size}
    if assemble:assert len(seen)*nx*ny==mesh[1]*mesh[2]
    return result,qglobal,header
if __name__=='__main__':
    result,_,_=scan(sys.argv[1]);print(json.dumps(result,indent=2))
