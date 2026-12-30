"""MF5.2 (Pacejka 2002) pure and combined slip at camber 0 with OCD's parameter names, for car v3's tyre fit. Magnitudes for alpha, kappa >= 0
(OCD's PKY1 is negative, ISO sign: |K_ya| is used). Checked against OCD's own tyre forces in a v3 steer ramp at 45 m/s: front |Fy| within
0.3 %, rear within 2.5 % (median; the rear's slip-ratio side force terms)."""
import numpy as np

def _g(p, k, d=0.0):
    v = p.get(k, d)
    return np.asarray(v, float) if np.ndim(v) else float(v)

def fy0(p, fz, alpha):
    fz0 = _g(p, 'FNOMIN') * _g(p, 'LFZO', 1)
    dfz = (fz - fz0) / fz0
    shy = (_g(p, 'PHY1') + _g(p, 'PHY2') * dfz) * _g(p, 'LHY', 1)
    ay = alpha + shy
    cy = _g(p, 'PCY1') * _g(p, 'LCY', 1)
    muy = (_g(p, 'PDY1') + _g(p, 'PDY2') * dfz) * _g(p, 'LMUY', 1)
    dy = muy * fz
    ey = (_g(p, 'PEY1') + _g(p, 'PEY2') * dfz) * (1 - (_g(p, 'PEY3')) * np.sign(ay)) * _g(p, 'LEY', 1)
    ey = np.minimum(ey, 1.0)
    kya = abs(_g(p, 'PKY1')) * fz0 * np.sin(_g(p, 'PKY4', 2.0) * np.arctan(fz / (_g(p, 'PKY2') * fz0))) * _g(p, 'LKY', 1)
    by = kya / (cy * dy)
    svy = fz * (_g(p, 'PVY1') + _g(p, 'PVY2') * dfz) * _g(p, 'LVY', 1) * _g(p, 'LMUY', 1)
    return dy * np.sin(cy * np.arctan(by * ay - ey * (by * ay - np.arctan(by * ay)))) + svy

def fx0(p, fz, kappa):
    fz0 = _g(p, 'FNOMIN') * _g(p, 'LFZO', 1)
    dfz = (fz - fz0) / fz0
    shx = (_g(p, 'PHX1') + _g(p, 'PHX2') * dfz) * _g(p, 'LHX', 1)
    kx = kappa + shx
    cx = _g(p, 'PCX1') * _g(p, 'LCX', 1)
    mux = (_g(p, 'PDX1') + _g(p, 'PDX2') * dfz) * _g(p, 'LMUX', 1)
    dx = mux * fz
    ex = (_g(p, 'PEX1') + _g(p, 'PEX2') * dfz + _g(p, 'PEX3') * dfz ** 2) * (1 - _g(p, 'PEX4') * np.sign(kx)) * _g(p, 'LEX', 1)
    ex = np.minimum(ex, 1.0)
    kxk = fz * (_g(p, 'PKX1') + _g(p, 'PKX2') * dfz) * np.exp(_g(p, 'PKX3') * dfz) * _g(p, 'LKX', 1)
    bx = kxk / (cx * dx)
    svx = fz * (_g(p, 'PVX1') + _g(p, 'PVX2') * dfz) * _g(p, 'LVX', 1) * _g(p, 'LMUX', 1)
    return dx * np.sin(cx * np.arctan(bx * kx - ex * (bx * kx - np.arctan(bx * kx)))) + svx

def combined(p, fz, alpha, kappa, shift=0.0):
    """MF5.2 combined slip (gamma 0) as OCD's mf_52.cpp: Fx = Gxa Fx0(kappa), Fy = Gyk Fy0 + SVyk. kappa keeps its sign (PEX4 makes Fx0
    asymmetric); the weights are even in alpha and kappa. shift: a horizontal shift of Fy0's slip angle (OCD's S_Hy = PHY1 LHY, car v3's
    camber thrust): Fy0 at alpha + shift, the weights at alpha, as OCD."""
    fz0 = _g(p, 'FNOMIN') * _g(p, 'LFZO', 1)
    dfz = (fz - fz0) / fz0
    bxa = _g(p, 'RBX1') * np.cos(np.arctan(_g(p, 'RBX2') * kappa)) * _g(p, 'LXAL', 1)
    cxa = _g(p, 'RCX1'); exa = _g(p, 'REX1') + _g(p, 'REX2') * dfz
    shxa = _g(p, 'RHX1')
    a_s = alpha + shxa
    gxa = np.cos(cxa * np.arctan(bxa * a_s - exa * (bxa * a_s - np.arctan(bxa * a_s)))) / np.cos(cxa * np.arctan(bxa * shxa - exa * (bxa * shxa - np.arctan(bxa * shxa))))
    byk = _g(p, 'RBY1') * np.cos(np.arctan(_g(p, 'RBY2') * (alpha - _g(p, 'RBY3')))) * _g(p, 'LYKA', 1)
    cyk = _g(p, 'RCY1'); eyk = _g(p, 'REY1') + _g(p, 'REY2') * dfz
    shyk = _g(p, 'RHY1') + _g(p, 'RHY2') * dfz
    ks = kappa + shyk
    gyk = np.cos(cyk * np.arctan(byk * ks - eyk * (byk * ks - np.arctan(byk * ks)))) / np.cos(cyk * np.arctan(byk * shyk - eyk * (byk * shyk - np.arctan(byk * shyk))))
    muy = (_g(p, 'PDY1') + _g(p, 'PDY2') * dfz) * _g(p, 'LMUY', 1)
    dvyk = muy * fz * (_g(p, 'RVY1') + _g(p, 'RVY2') * dfz) * np.cos(np.arctan(_g(p, 'RVY4') * alpha))
    svyk = dvyk * np.sin(_g(p, 'RVY5') * np.arctan(_g(p, 'RVY6') * kappa)) * _g(p, 'LVYKA', 1)
    return gxa * fx0(p, fz, kappa), gyk * fy0(p, fz, alpha + shift) + svyk
