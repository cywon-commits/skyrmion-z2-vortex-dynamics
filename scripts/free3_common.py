"""Shared pieces for the free three-body analysis (skyrmion + two free canting zeros, no pins):
the relaxed equilibrium (size constraint kappa, fixed edge ring), and three locators:
  - flux centre of the skyrmion: X = sum w_j b_j / sum b_j, b = solid angle of n = -S_A on the A-sublattice triangles
    (the coordinate conjugate to G_X);
  - far-field (phase-dipole) centre of the zeros: covariant canting gradient u on B-C bonds, F' = i conj(u_x + i u_y) fitted in
    an annulus to a Laurent series after the skyrmion's own field is subtracted; a_{-2} = -2 s0 dZ (s0 = +1, calibrated);
  - amplitude centroid of each zero (Gaussian weight in the canting amplitude, as free_three_body.py).
setup(g, R, k, kap) builds the disk and the locator functions into the caller's namespace (returns a dict);
equilibrium(ns) relaxes the free state.  See phase_dipole.py for the derivation and the static calibration."""
import numpy as np
from scipy.optimize import minimize
from defect_dyn_common import *
from lin_modes_core import slow_modes, sense
def setup(g,R,k,kap=0.005,off=(0.31,0.17)):
    """off: lattice offset of the disk; the skyrmion is set up at the origin, so off = (0, 0) puts its centre on an A site
    (a C3 centre of the lattice)"""
    D=Disk(g,k*R,off=off); A=D.sub==0; B=D.sub==1; Cs=D.sub==2; BC=~A; rs=R/np.sqrt(3); c=1/(2*g); A_c=3*np.sqrt(3)/2
    GX=4*np.pi*(2*c-1)/A_c; Gv=4*np.pi*(1-c)/A_c
    # ---- covariant gradient of the canting phase ------------------------------------------------------------------------------
    bonds=[]                                     # (site, neighbour) for B->C and C->B, with complete neighbour triples only
    for sb,ot in ((1,2),(2,1)):
        k_=np.where(D.sub==sb)[0]; nb=D.nbr[k_]; ok=(nb>=0)
        isot=np.zeros_like(ok); isot[ok]=D.sub[nb[ok]]==ot; full=isot.sum(1)==3
        for i,row,m in zip(k_[full],nb[full],isot[full]): bonds.append((i,row[m]))
    gs=np.array([b[0] for b in bonds]); gn=np.array([b[1] for b in bonds])          # (M,), (M,3)
    dvec=D.pos[gn]-D.pos[gs][:,None,:]
    def cov_grad(S):
        n=D.local_n(S); t=S-np.sum(S*n,1)[:,None]*n; e=unit(t+1e-300); e[Cs]*=-1
        ei=e[gs][:,None,:]; ej=e[gn]; nb_=unit(n[gs][:,None,:]+n[gn])
        th=np.arctan2(np.sum(nb_*np.cross(ei,ej),-1),np.sum(ei*ej,-1))
        u=(2/3)*np.sum(dvec*th[...,None],1); return u[:,0]+1j*u[:,1]
    # ---- skyrmion flux on the A-sublattice triangles --------------------------------------------------------
    triA=D.triangles(0)
    cenA=D.pos[triA].mean(1)@np.array([1,1j])
    # ---- far-field fit --------------------------------------------------------------------------------------------------------
    MS=np.arange(-5,4)
    def sky_field(db,w,sel,cen,btot,s0,chunk=800):
        """change of F' from the skyrmion flux change db on the triangles (centroids cen, complex), at the annulus sites
        (A-triangle centroids fall on B/C sites; a uniformly charged triangle gives no field at its own centre)"""
        ws=w[sel]; out=np.zeros(len(ws),complex)
        for i in range(0,len(ws),chunk):
            d=ws[i:i+chunk,None]-cen[None,:]; ad=np.abs(d)
            out[i:i+chunk]=np.where(ad>0.3,1/np.where(ad>0.3,d,1),0)@db       # a triangle centred on the site: no net field there
        return 2*s0/btot*out
    def dipole(dU,w,sel,dWs,s0):
        """dU: covariant-gradient change (complex) at the sites; w: their complex positions relative to the core; dWs: skyrmion part
        (sky_field) at the selected sites.  Returns dZ (complex: mean shift of the two zeros) and the relative fit residual."""
        W=1j*np.conj(dU[sel])-dWs
        M=np.stack([w[sel]**m for m in MS],1); a=np.linalg.lstsq(M,W,rcond=None)[0]
        res=np.linalg.norm(M@a-W)/np.linalg.norm(W); return -a[list(MS).index(-2)]/(2*s0),res
    def flux(S):
        n=-S; return solid(n[triA[:,0]],n[triA[:,1]],n[triA[:,2]])
    # ---- skyrmion template fit ------------------------------------------------------------------------------------------------
    offA=[(1,1),(2,-1),(1,-2),(-1,-1),(-2,1),(-1,2)]; nA=np.stack([D.look(*o) for o in offA],1)
    def core_fit(S0,dS,X0,rad=2.5):
        a=np.where(A&(np.hypot(*(D.pos-X0).T)<rad*R)&(nA>=0).all(1))[0]
        d=D.pos[nA[a]]-D.pos[a][:,None,:]; dSn=S0[nA[a]]-S0[a][:,None,:]
        grad=np.einsum("mkd,mkc->mdc",d,dSn)/9.                                       # d_x S, d_y S at each A site
        T=[-grad[:,0,:],-grad[:,1,:]]+[np.cross(np.eye(3)[i],S0[a]) for i in range(3)]
        M=np.stack([t.ravel() for t in T],1); co=np.linalg.lstsq(M,dS[a].ravel(),rcond=None)[0]
        return co[0]+1j*co[1],co[2:]                                                  # complex shift, rotation (bx, by, bz)
    def zeros_amp(S,prev,rad=3.0):
        p=D.amp(S,D.local_n(S)); out=[]
        for z in prev:
            sel=np.where(BC&(np.sum((D.pos-z)**2,1)<rad*rad))[0]; ww=np.exp(-(p[sel]/(0.35*D.sth))**2)
            out.append((ww[:,None]*D.pos[sel]).sum(0)/ww.sum())
        return np.array(out)
    def pfx(x): return f"({x.real:+.3f},{x.imag:+.3f})"

    return dict(locals())
def equilibrium(ns,phase=0.,ring="all",axis=0.,rho0=None):
    """phase: rotate the canting vector of the initial ansatz (edge ring included) about n by this angle (rad).
    axis: angle (rad) of the pair axis in the initial ansatz (0: along x; a start off a symmetry axis avoids relaxing onto
    a symmetric saddle when the skyrmion centre sits on a C3 point).
    ring: "all" holds every spin of the edge ring r > Rd - 2 (default); "A" holds only its A sites, so the canting (B, C) at the
    edge is free and the far canting phase can turn while the n texture stays held; "BC" holds only its B, C sites (n free there)"""
    D,A,R,k,kap,rs,BC=ns["D"],ns["A"],ns["R"],ns["k"],ns["kap"],ns["rs"],ns["BC"]; zeros_amp=ns["zeros_amp"]
    if rho0: rs=rho0                               # initial pair half-length (default R/sqrt 3); selects the branch reached
    # ---------------- free three-body equilibrium (as free_three_body.py) ------------------------------------------------------
    n=bp(D.pos,R); S=D.ansatz(R,[rs*np.exp(1j*axis),-rs*np.exp(1j*axis)]); S[A]=-n[A]
    bad=~np.isfinite(S).all(1)                     # ansatz frame singular points (n = +-x) landing exactly on a site
    if bad.any(): S[bad]=np.where(A[bad,None],-n[bad],n[bad])
    if phase:
        t=S-np.sum(S*n,1)[:,None]*n; par=S-t; S=par+np.cos(phase)*t+np.sin(phase)*np.cross(n,t)
    w_=lambda Az: ((1+Az)/2)**2; Phi0=w_(S[A,2]).sum()
    mov=np.hypot(*D.pos.T)<k*R-2
    if ring=="A": mov=mov|BC
    if ring=="BC": mov=mov|A
    idx=np.where(mov)[0]; St=S.copy()
    def f(v):
        V=v.reshape(-1,3); nr=np.linalg.norm(V,axis=1)[:,None]; u=V/nr; St[idx]=u; H=D.Jm@St; dP=w_(St[A,2]).sum()-Phi0
        H[A,2]+=kap*dP*(1+St[A,2])/2; Hf=H[idx]
        return 0.5*np.sum(St*(D.Jm@St))+0.5*kap*dP**2,((Hf-np.sum(Hf*u,1)[:,None]*u)/nr).ravel()
    r=minimize(f,S[idx].ravel(),jac=True,method="L-BFGS-B",options=dict(maxiter=100000,maxfun=200000,gtol=1e-10,ftol=1e-18,maxcor=40))
    St[idx]=unit(r.x.reshape(-1,3)); S0=St.copy()
    dP=w_(S0[A,2]).sum()-Phi0; H0=D.Jm@S0; H0[A,2]+=kap*dP*(1+S0[A,2])/2
    onz=np.zeros(D.N); onz[A]=kap*dP/2; pz=np.zeros(D.N); pz[A]=(1+S0[A,2])/2
    def centre(S): ww=w_(S[A,2]); return (ww[:,None]*D.pos[A]).sum(0)/ww.sum()
    X0=centre(S0); p0=D.amp(S0,D.local_n(S0))
    # global start for the zero locator (2026-12-20): the two deepest minima of the canting amplitude inside r < 3R, at least 4
    # apart.  The earlier start (+-rs on the x axis, window 3) missed zeros farther than the window and returned a spurious centroid.
    cand=np.where(BC&(np.hypot(*(D.pos-X0).T)<3*R))[0]; i1=cand[np.argmin(p0[cand])]
    far=cand[np.sum((D.pos[cand]-D.pos[i1])**2,1)>16.]; i2=far[np.argmin(p0[far])]
    Z0=np.array([D.pos[i1],D.pos[i2]]); Z0=Z0[np.argsort(-Z0[:,0])]
    for _ in range(5): Z0=zeros_amp(S0,list(Z0))
    return dict(S0=S0,H0=H0,onz=onz,pz=pz,idx=idx,X0=X0,Z0=Z0,centre=centre,mov=mov,dP=dP)
def frame(ns,eq,r1=2.,r2f=0.7):
    """reference quantities for the locators about the equilibrium: flux, annulus sites (r1 R .. r2f Rd around X0)"""
    X0=eq["X0"]; R,k=ns["R"],ns["k"]; b0=ns["flux"](eq["S0"]); cen=ns["cenA"]-(X0[0]+1j*X0[1])
    w=(ns["D"].pos[ns["gs"]]-X0)@np.array([1,1j]); sel=(np.abs(w)>r1*R)&(np.abs(w)<r2f*k*R)
    return dict(b0=b0,btot=b0.sum(),cen=cen,w=w,sel=sel,sel3=(np.abs(w)>3*R)&(np.abs(w)<r2f*k*R))
def measure(ns,eq,fr,dS,eps=0.01):
    """complex (x, y) amplitudes of the coordinates in a linear mode dS(t) = Re(dS e^{i w t}) (central differences):
    X flux centre, Z dipole mean zero (annulus from 2R; Z3 from 3R), Za amplitude-centroid mean zero, da differential (z1 - z2)/2,
    XA A_z centroid, Xt A-template shift, b template rotation; res = worst relative fit residual of the dipole fit"""
    S0=eq["S0"]; X0=eq["X0"]; Z0=eq["Z0"]; sc=eps/np.abs(dS).max(); out={}
    for part,dd in (("re",np.real(dS)),("im",np.imag(dS))):
        Sp=unit(S0+sc*dd); Sm=unit(S0-sc*dd)
        Xt,bt=ns["core_fit"](S0,(Sp-Sm)/(2*sc),X0)
        db=(ns["flux"](Sp)-ns["flux"](Sm))/(2*sc); Xf=(fr["cen"]@db)/fr["btot"]
        dU=(ns["cov_grad"](Sp)-ns["cov_grad"](Sm))/(2*sc)
        Z,res=ns["dipole"](dU,fr["w"],fr["sel"],ns["sky_field"](db,fr["w"],fr["sel"],fr["cen"],fr["btot"],1),1)
        Z3,_=ns["dipole"](dU,fr["w"],fr["sel3"],ns["sky_field"](db,fr["w"],fr["sel3"],fr["cen"],fr["btot"],1),1)
        XA=(eq["centre"](Sp)-eq["centre"](Sm))/(2*sc); Za=(ns["zeros_amp"](Sp,list(Z0))-ns["zeros_amp"](Sm,list(Z0)))/(2*sc)
        out[part]=dict(X=Xf,Xt=Xt,b=bt,Z=Z,Z3=Z3,res=res,XA=XA[0]+1j*XA[1],z1=Za[0,0]+1j*Za[0,1],z2=Za[1,0]+1j*Za[1,1])
    vec=lambda key: np.array([out["re"][key].real+1j*out["im"][key].real, out["re"][key].imag+1j*out["im"][key].imag])
    m={key:vec(key) for key in ("X","Xt","XA","Z","Z3","z1","z2")}
    m["Za"]=0.5*(m["z1"]+m["z2"]); m["da"]=0.5*(m["z1"]-m["z2"])
    m["b"]=np.array([out["re"]["b"][j]+1j*out["im"]["b"][j] for j in range(3)]); m["res"]=max(out["re"]["res"],out["im"]["res"])
    return m
def rat(a,b):
    """complex projection of the amplitude vector a on b (a ~ rat b)"""
    return np.vdot(b,a)/np.vdot(b,b)
