"""Closed-form reduction of the two-coordinate gyro model (relative translation X, global rotation beta) to two frequencies.
With isotropic stiffnesses K_X, K_beta and the gyro couplings G_X, G_beta (opposite senses) and C (X-beta), the eigenvalue
condition (K_X - w G_X)(K_beta + w G_beta) = w^2 C^2 (w > 0: counterclockwise) gives
    (1 + eta) w^2 - (w_X0 - w_b0) w - w_X0 w_b0 = 0,   w_X0 = K_X/G_X,  w_b0 = K_beta/G_beta,  eta = C^2/(G_X G_beta),
    w_ccw = [(w_X0 - w_b0) + sqrt((w_X0 - w_b0)^2 + 4(1 + eta) w_X0 w_b0)] / (2(1 + eta)),   w_cw = w_ccw - (w_X0 - w_b0)/(1 + eta).
Coefficients for a Belavin-Polyakov core of size R in a fixed-edge disk of radius R_D = x R, envelope psi = J0(j r/R_D):
    G_X    = 4 pi s x^2/(1 + x^2)                         (BP charge inside the disk)
    G_beta = s int psi^2 n_z = s pi R^2 [x^2 J1(j)^2 - 4 L(x)],   L(x) = int_0^x J0(j y/x)^2 y/(1 + y^2) dy -> ln x + l0
    C      = s pi int (-psi') n_perp r dr = 2 pi s R kC(x),        kC -> 1   (Moebius: dX = R beta/2)
    K_beta = rho_B int |grad psi|^2 (1 - n_perp^2/2) = pi rho_B j^2 J1(j)^2 [1 - kK(x)],   kK = O(1/x^2)
             + (mu/A_c) int psi^2 (1 - n_z)(1 + 3 n_z)/4      (only for the lattice runs: size-constraint multiplier mu)
    K_X    = kfac * London sqrt(Kxx Kyy) + K_bd,  London = 3 sqrt2 pi rho_n/R^2,
             K_bd = 32 pi rho_B R^2/R_D^4: the fixed edge keeps the BP tail; moving the core by X changes w = R/(z - X) by R X/z^2,
             which the edge cancels with the regular harmonic (antiholomorphic) correction -R X zbar^2/R_D^4, costing
             8 rho_B int |d_zbar dw|^2 = 16 pi rho_B R^2 X^2/R_D^4.  Its cross term with the rotation vanishes (angular factor e^{-2i phi}).
s = (2c - 1)/A_c, rho_B = sqrt(rho_e-axis rho_nu), rho_n = g s_c^2/sqrt3.
usage: python3 two_mode_formula.py g R [kfac=1] [mu_file] [nobd]   (mu_file: lines "RdR mu" for the lattice comparison)"""
import numpy as np, sys
from scipy.integrate import quad
from scipy.special import j0, j1
g,R=float(sys.argv[1]),float(sys.argv[2]); kfac=float(sys.argv[3]) if len(sys.argv)>3 else 1.
A_c=3*np.sqrt(3)/2; c=1/(2*g); s=(2*c-1)/A_c; rho_B=np.sqrt(np.sqrt(3)/2*c*(c+g)/np.sqrt(3)); rho_n=g*(1-c*c)/np.sqrt(3)
j=2.404825557695773; J1j=j1(j); KL=kfac*3*np.sqrt(2)*np.pi*rho_n/R**2
nobd="nobd" in sys.argv
mus={}
if len(sys.argv)>4 and sys.argv[4]!="nobd":
    for line in open(sys.argv[4]):
        a,b=line.split(); mus[float(a)]=float(b)
def coeffs(RD,mu=0.):
    x=RD/R; psi=lambda r: j0(j*r/RD); dpsi=lambda r: -j/RD*j1(j*r/RD)
    nz=lambda r:(r*r-R*R)/(r*r+R*R); npp=lambda r: 2*R*r/(r*r+R*R)
    GX=4*np.pi*s*x*x/(1+x*x)
    Gb=s*2*np.pi*quad(lambda r: psi(r)**2*nz(r)*r,0,RD,limit=200)[0]
    C=s*np.pi*quad(lambda r: -dpsi(r)*npp(r)*r,0,RD,limit=200)[0]
    Kb=rho_B*2*np.pi*quad(lambda r: dpsi(r)**2*(1-npp(r)**2/2)*r,0,RD,limit=200)[0]
    Kb+=mu/A_c*2*np.pi*quad(lambda r: psi(r)**2*(1-nz(r))*(1+3*nz(r))/4*r,0,RD,limit=200)[0]
    return x,GX,Gb,C,Kb
def freqs(GX,Gb,C,Kb,RD):
    KX=KL+(0. if nobd else 32*np.pi*rho_B*R*R/RD**4)
    wX,wb,eta=KX/GX,Kb/Gb,C*C/(GX*Gb); d=wX-wb
    wp=(d+np.sqrt(d*d+4*(1+eta)*wX*wb))/(2*(1+eta)); return wp,wp-d/(1+eta),eta,wX,wb
wL=3*np.sqrt(2)*np.pi*rho_n/R**2/(4*np.pi*s)
print(f"g={g} R={R} kfac={kfac}: s={s:.4f} rho_B={rho_B:.4f}  London w_X={wL:.5f}")
print(" Rd/R   x=R_D/R  G_X    G_beta  [s pi R^2 x^2 J1^2]  C/(2 pi s R)  K_beta/(pi rho_B j^2 J1^2)  eta    w_ccw/London  w_cw/typeB")
for RdR in (3,4,5,6,8,10,15,20,40):
    RD=RdR*R-1.5; mu=mus.get(float(RdR),0.)
    x,GX,Gb,C,Kb=coeffs(RD,mu); wp,wm,eta,wX,wb=freqs(GX,Gb,C,Kb,RD)
    wB=rho_B*j*j/(s*RD*RD)
    print(f" {RdR:4.0f}  {x:6.2f}  {GX:.3f}  {Gb:8.2f}  [{s*np.pi*R*R*x*x*J1j**2:8.2f}]   {C/(2*np.pi*s*R):.3f}        {Kb/(np.pi*rho_B*j*j*J1j**2):.3f}            "
          f"{eta:.3f}   {wp/wL:.2f}          {abs(wm)/wB:.2f}")
# asymptotics of L(x) = int_0^x J0(j y/x)^2 y/(1+y^2) dy = ln x + l0 + O(ln x/x^2)
l0=quad(lambda u: (j0(j*u)**2-1)/u,0,1)[0]
print(f"L(x) -> ln x + l0, l0 = int_0^1 (J0(j u)^2 - 1)/u du = {l0:.4f};  so G_beta ~ s pi R^2 [x^2 J1^2 - 4 (ln x + {l0:.3f})],  J1(j)^2 = {J1j**2:.4f}")
