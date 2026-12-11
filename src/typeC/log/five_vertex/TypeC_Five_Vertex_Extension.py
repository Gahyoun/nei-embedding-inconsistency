"""Analytic phase boundaries and a local stress-gap check for Type C.

Run with Python and mpmath. Optionally use --plot FIGURE.png to render the
phase boundary and the two modes on the c=1 section using Matplotlib.
"""

import argparse
from fractions import Fraction

import mpmath as mp

from TypeC_Five_Vertex_Certificate import pair_intervals, sqrt_interval, stress_interval, verify


def outer(c):
    base = c*c + 11
    omega = 2*(3-c)/(base + mp.sqrt(base**2 - 4*(3-c)**2))
    a = (c+omega)/(2*(1-omega**2))
    b = (1+c*omega)/(2*(1-omega**2))
    near = 1/(1-omega)
    far = 2/(1+omega)
    e = mp.sqrt(near**2-(a-b)**2)
    return a, b, e, near*far/(2*e)


def outer_loss(c, a, b, e):
    near = mp.sqrt(e**2+(a-b)**2)
    far = mp.sqrt(e**2+(a+b)**2)
    return (2*a-c)**2 + (2*b-1)**2 + 2*(near-1)**2 + 2*(far-2)**2


def planar_loss(c, a, b, e, y):
    hub_outer = mp.sqrt(a*a+y*y)
    hub_inner = mp.sqrt(b*b+(e-y)**2)
    return outer_loss(c,a,b,e) + 2*(hub_outer-1)**2 + 2*(hub_inner-1)**2


def symmetric_slice(hub):
    """Return rim radius, alternating height, hub height and optimal loss at c=1."""
    boundary = 1/mp.sqrt(2)
    if hub < boundary:
        factor = (4+2*hub/mp.sqrt(1+2*hub**2))/5
        radius = hub*factor
        alternating = mp.sqrt(1-2*hub**2)*factor/2
        loss = mp.mpf('0.8')*(mp.sqrt(1+2*hub**2)-2*hub)**2
        return radius, alternating, mp.mpf(0), loss
    diagonal = 2*min(1,hub)
    radius = (mp.sqrt(2)+diagonal)/4
    height = mp.sqrt(max(0,hub**2-radius**2))
    loss = 4*(mp.sqrt(2)*radius-1)**2 + 2*(2*radius-diagonal)**2
    return radius, mp.mpf(0), height, loss


def verify_extended_bound():
    # c=2 gives the largest radius on the phase boundary. Bound it from
    # above with rational arithmetic and enclose all infeasible cases in
    # [1.87,2] x [1,1.05], where a single trial bounds stress by 1/10.
    _, upper = sqrt_interval(Fraction(221))
    omega_lower = 2/(15+upper)
    inverse_radius_sq = (1+omega_lower)**2 - (1-omega_lower)**2/4
    assert inverse_radius_sq > Fraction(20,21)**2
    for hub in (Fraction(1),Fraction(21,20)):
        trial = pair_intervals(Fraction(1),Fraction(4,7),Fraction(1,6),Fraction(5,6),Fraction(187,100),hub)
        assert stress_interval(trial)[1] < Fraction(1,10)


def local_coefficients():
    c_star = mp.findroot(lambda c:outer(c)[3]-1, (mp.mpf('1.85'),mp.mpf('1.90')))
    a,b,e,_ = outer(c_star)
    A,B = mp.sqrt(1-a*a),mp.sqrt(1-b*b)
    separation = mp.matrix([a*B,b*A,A*B])
    hessian = mp.matrix([
        [mp.diff(lambda x,y,z:outer_loss(c_star,x,y,z), (a,b,e),
                 tuple(int(k==i)+int(k==j) for k in range(3))) for j in range(3)]
        for i in range(3)
    ])
    stiffness = e*e/(A*A+B*B+4*(separation.T*mp.lu_solve(hessian,separation))[0])
    slope = 2*mp.diff(lambda c:outer(c)[3],c_star)
    gap_coefficient = stiffness*slope*slope/2

    def radial_loss(c):
        return outer_loss(c,*outer(c)[:3])

    print('c* =',mp.nstr(c_star,24))
    print('hub height squared coefficient =',mp.nstr(slope,24))
    print('planar gap coefficient =',mp.nstr(gap_coefficient,24))
    curvature = mp.diff(radial_loss,c_star,2)
    print('F* second derivative below/above:',mp.nstr(curvature,24),mp.nstr(curvature+2*gap_coefficient,24))
    for delta_str in ('.01','.001','.0001','.00001'):
        delta = mp.mpf(delta_str)
        c = c_star-delta

        def gradient(*values):
            return [mp.diff(lambda value:planar_loss(c,*values[:i],value,*values[i+1:]),values[i])
                    for i in range(4)]

        planar = mp.findroot(gradient,(a,b,e,A),tol=mp.mpf('1e-48'))
        quotient = (planar_loss(c,*planar)-radial_loss(c))/delta**2
        assert abs(quotient-gap_coefficient) < delta/8
        print(delta_str,'normalized planar gap',mp.nstr(quotient,21))


def verify_symmetric_slice():
    boundary = 1/mp.sqrt(2)
    for h in (*map(mp.mpf,('.5','.6','.7','.7072','.85','1','1.1')),boundary):
        radius,z,height,loss = symmetric_slice(h)
        near,far,spoke = mp.sqrt(2*radius**2+4*z*z),2*radius,mp.sqrt(radius**2+z*z+height*height)
        d = 2*min(h,1)
        assert abs(loss-4*(near-1)**2-2*(far-d)**2-4*(spoke-h)**2) < mp.mpf('1e-50')
        near_weight,far_weight,hub_weight = 1-1/near,1-d/far,1-h/spoke
        derivatives = (8*(near_weight+far_weight)+4*hub_weight,16*near_weight+4*hub_weight,4*hub_weight)
        for squared_variable, derivative in zip((radius**2,z*z,height*height),derivatives):
            if squared_variable > 0:
                assert abs(derivative) < mp.mpf('1e-50')
            else:
                assert derivative >= -mp.mpf('1e-50')


def draw(destination):
    import matplotlib.pyplot as plt
    import numpy as np

    color = ('#1a5890','#ab472d')
    with plt.rc_context({'font.family':'DejaVu Sans','mathtext.default':'it','axes.unicode_minus':False}):
        fig, (ax,bx) = plt.subplots(2,1,figsize=(3.75,4.95),layout='constrained')
        c = np.linspace(1.72,2,201)
        threshold = np.array([float(outer(mp.mpf(str(x)))[3]) for x in c])
        ax.fill_between(c,1,np.maximum(1,threshold),color=color[1],alpha=.12,linewidth=0)
        ax.fill_between(c,np.maximum(1,threshold),1.055,color=color[0],alpha=.12,linewidth=0)
        ax.plot(c,np.where(threshold>=1,threshold,np.nan),color='#28303a',alpha=.65,lw=1)
        ax.text(1.801,1.035,'Rank 3',color=color[0],fontsize=9)
        ax.text(1.985,1.008,'Rank 2',ha='right',color=color[1],fontsize=9)
        ax.set(xlim=(1.72,2),ylim=(1,1.055),xlabel='Shortcut cost $c$',ylabel='Spoke cost $H$')
        ax.set_title(r'(a) Rank boundary for $H\geq1$',loc='left',fontsize=10)

        h = np.linspace(.54,.91,211)
        rows = [symmetric_slice(mp.mpf(str(x))) for x in h]
        bx.plot(h,[float(r[1]) for r in rows],color=color[1],alpha=.65,lw=1.4,label='Alternating rim')
        bx.plot(h,[float(r[2]) for r in rows],color=color[0],alpha=.65,lw=1.4,label='Hub height')
        bx.axvline(1/np.sqrt(2),color='#28303a',lw=.8,ls='--',alpha=.65)
        bx.set(xlabel='Spoke cost $H$',ylabel='Out-of-plane amplitude',xlim=(.54,.91),ylim=(-.018,.46))
        bx.legend(frameon=False,loc='upper left',fontsize=8)
        bx.set_title('(b) Exact modes at $c=1$',loc='left',fontsize=10)
        for axis in (ax,bx):
            axis.spines[['top','right']].set_visible(False)
            axis.tick_params(labelsize=8,direction='in')
        fig.savefig(destination,dpi=320)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot')
    args = parser.parse_args()
    mp.mp.dps = 65
    verify()
    verify_extended_bound()
    verify_symmetric_slice()
    local_coefficients()
    limit = outer(mp.mpf(2))[3]
    print('largest transition spoke cost =',mp.nstr(limit,24))
    for h in map(mp.mpf,('1.01','1.02','1.04')):
        c_star = mp.findroot(lambda c:outer(c)[3]-h,(mp.mpf('1.87'),mp.mpf(2)))
        print('H =',h,'c* =',mp.nstr(c_star,20))
    if args.plot:
        draw(args.plot)
