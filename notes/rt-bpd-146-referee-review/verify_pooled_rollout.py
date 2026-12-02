"""Offline exact checks for the second BPD referee note. Python 3.12 and SymPy."""
import sympy as sp


Q = sp.Rational
I = sp.eye


def norm2(matrix):
    return sp.expand(sum(entry**2 for entry in matrix))


def zero(matrix):
    return all(sp.cancel(a) == 0 for a in matrix)


def two_read_loss(W, K, S):
    return sum(norm2((W**j-K**j)*S) for j in (1, 2))


def full_support():
    P = sp.diag(1, 0, 0)
    W = sp.Matrix([[2,0,1], [0,1,0], [0,0,0]])
    K = P*W
    assert W.rank()==2 and K.rank()==1 and P*W*(I(3)-P)!=sp.zeros(3)
    assert P*W*(I(3)-P)*W==sp.zeros(3)
    for j in range(1,6):
        assert K**j==P*W**j and norm2(W**j-K**j)==1
    P = sp.diag(1,0)
    D = sp.diag(1,-1)
    rotated = sp.ones(2)/2
    assert D*D.T+D**2*(D**2).T==2*I(2)
    assert P*D*(I(2)-P)*D==sp.zeros(2)
    assert norm2(rotated*D*(I(2)-rotated)*D)==1
    turn = sp.Matrix([[0,-1],[1,0]])
    assert turn.charpoly().as_expr().subs(sp.Symbol("lambda"),sp.Symbol("u"))==sp.Symbol("u")**2+1
    assert two_read_loss(turn,P*turn,I(2))==3
    print("Full support: singular W, a tied leading plane, and a real rotation checked.")


def local_coefficient():
    e,x,y,z=sp.symbols("e x y z",real=True)
    W=sp.Matrix([[2,e],[0,1]])
    C=W*W.T+W**2*(W**2).T
    assert C==sp.Matrix([[20+10*e**2,4*e],[4*e,2]])
    gap=C[0,0].subs(e,0)-C[1,1].subs(e,0)
    slope=C[0,1].diff(e).subs(e,0)/gap
    assert slope==Q(2,9)
    P0=sp.diag(1,0)
    P=P0+e*sp.Matrix([[0,slope],[slope,0]])
    defect=(P*W*(I(2)-P)*W).diff(e).subs(e,0)
    assert defect==sp.Matrix([[0,Q(7,9)],[0,0]])
    tilt=sp.Matrix([[0,z],[z,0]])
    H=sp.Matrix([[x,y],[2*z,0]])
    W0=W.subs(e,0)
    K0=P0*W0
    model=gap*z**2+norm2(tilt*W0-H)+norm2(defect+tilt*W0**2-K0*H-H*K0)
    assert sp.expand(model-(17*x*x+(z-y)**2+(Q(7,9)+z-2*y)**2+18*z*z))==0
    sol=sp.solve([model.diff(v) for v in (x,y,z)],(x,y,z),dict=True)[0]
    assert sol=={x:0,y:Q(37,117),z:Q(1,117)}
    assert model.subs(sol)==Q(14,117) and model.subs({x:0,y:0,z:0})==Q(49,81)
    # An actual rank-one path with the predicted optimal first derivative.
    K=sp.Matrix([1,Q(3,13)*e])*sp.Matrix([[2,Q(20,13)*e]])
    tau=(sp.trace(C)-sp.sqrt((C[0,0]-C[1,1])**2+4*C[0,1]**2))/2
    assert sp.series(two_read_loss(W,K,I(2))-tau,e,0,3).removeO()==Q(14,117)*e**2
    print("Sharp perturbation coefficients: pooled 49/81, optimized 14/117, ratio 18/91.")


def closure_tests(S,X,Y):
    B=(I(S.rows)-S*S.pinv())*X
    E=Y-X*S.pinv()*X
    return X.row_join(Y).rank(), X.col_join(Y).rank(), B.col_join(E).rank()


def closure_examples():
    for d,s,k in [(3,2,2),(5,3,3),(5,4,2),(2,2,1)]:
        S=I(d)[:,:s]
        rank=min(k,s)
        X=S*sp.diag(*([1]*rank+[0]*(s-rank)))
        assert closure_tests(S,X,sp.zeros(d,s))==(rank,rank,rank)
        assert d-s<rank
    S=sp.Matrix([[2,1],[1,3],[0,0],[0,1]])
    U=sp.Matrix([[1,0],[1,1],[0,2],[1,-1]])
    K=U*sp.Matrix([[1,0,2,-1],[0,2,-1,1]])
    X,Y=K*S,K**2*S
    B=(I(4)-S*S.pinv())*X
    E=Y-X*S.pinv()*X
    lift=X*S.pinv()+E*B.pinv()
    assert zero(lift*S-X) and zero(lift*X-Y) and lift.rank()<=2
    assert all(n<=2 for n in closure_tests(S,X,Y))
    print("Three closure ranks and the exact finite lift checked on rational matrices.")


def teacher_obstruction(s,h,k):
    d=s+h
    m=min(k,s)
    S=I(d)[:,:s]
    W=sp.zeros(d)
    for i in range(h):
        W[s+i,i]=2
    W[0,h]=Q(1,4)
    fixed=list(range(h+1,m))
    for i in fixed:
        W[i,i]=2
    extra=[i for i in range(1,s) if i not in fixed][:k-m+1]
    for i,g in enumerate(extra):
        W[g,s+i]=2
    keep=set(range(s,d)) | set(fixed) | set(extra)
    P=sp.diag(*[int(i in keep) for i in range(d)])
    A=W*S
    B=W*A
    C=A*A.T+B*B.T
    assert C.is_diagonal() and len(keep)==k
    assert min(C[i,i] for i in keep)>max(C[i,i] for i in range(d) if i not in keep)
    X,Y=P*A,P*B
    cols,rows,hidden=closure_tests(S,X,Y)
    hankel=S.row_join(X).col_join(X.row_join(Y))
    assert max(cols,rows)<=k and hidden>h and hankel.rank()==s+hidden
    assert norm2(A-X)+norm2(B-Y)==Q(1,16)
    # Change both state coordinates and starting directions, including a shear.
    G=I(d)
    G[0,-1]=3
    R=I(s)
    R[-1,0]=2
    after=(G*S*R).row_join(G*X*R).col_join((G*X*R).row_join(G*Y*R))
    assert after.rank()==hankel.rank()
    if (s,h,k)==(2,1,2):
        z=sp.Symbol("z")
        gram=hankel.T*hankel
        assert sp.expand(gram.charpoly(z).as_expr()-
                         (z-20)*(z-1)*(z**2-Q(21,4)*z+Q(1,4)))==0


def sharp_threshold():
    for triple in [(2,1,2),(3,1,2),(3,2,4),(5,2,3),(4,3,6)]:
        teacher_obstruction(*triple)
    assert (10**2+100**2)/2>(10*2+100*2)+(2**2+2**2)
    print("Five teacher obstruction fixtures checked exactly, including k above the input rank.")


def metric_transport():
    W=sp.Matrix([[0,2,0],[1,0,0],[0,0,0]])
    S=I(3)[:,:2]
    K=sp.Matrix([1,2,-1])*sp.Matrix([[0,1,2]])
    G=sp.Matrix([[1,2,0],[0,1,3],[0,0,1]])
    metric=G.inv().T*G.inv()
    changed_W=G*W*G.inv()
    changed_K=G*K*G.inv()
    raw=sp.Integer(0)
    transported=sp.Integer(0)
    for j in (1,2):
        error=(changed_W**j-changed_K**j)*G*S
        transported+=sp.trace(error.T*metric*error)
        raw+=norm2(error)
    assert transported==two_read_loss(W,K,S) and raw!=transported
    original=K.T*K
    changed=metric.inv()*changed_K.T*metric*changed_K
    assert changed==G*original*G.inv()
    print("Non-orthogonal basis change preserves the two-read cost and the metric norm spectrum.")


def extra_coordinate():
    t,x,r,z=sp.symbols("t x r z",positive=True)
    H=sp.Matrix([[2*t,2],[1,2*t]])
    M=H*H.T
    assert sp.expand(sp.trace(M)**2-4*M.det()-9*(1+16*t**2))==0
    # 32/5 - gain is (after r=sqrt(1+16t^2)) a positive multiple of (r-5)^2.
    gain=(4*x+Q(5,2)+Q(3,2)*r)/(1+x)
    assert sp.cancel((Q(32,5)-gain).subs(x,(r**2-1)/16)-12*(r-5)**2/(5*(r**2+15)))==0
    t0=sp.sqrt(Q(3,2))
    u=sp.Matrix([sp.sqrt(Q(3,5)),sp.sqrt(Q(2,5))])
    H=H.subs(t,t0)
    assert zero(H*H.T*u-16*u)
    alpha=1+t0**2
    assert sp.simplify((u.T*H*u)[0]/alpha-Q(32,25)*t0)==0
    W=sp.Matrix([[0,2,0],[1,0,0],[0,0,0]])
    S=I(3)[:,:2]
    p=u.col_join(sp.Matrix([z]))
    v=H.T*u/(alpha*(1+z*z))
    w=(t0-u.dot(v))/z
    K=p*v.col_join(sp.Matrix([w])).T
    excess=sp.factor(two_read_loss(W,K,S)-Q(33,5))
    assert sp.simplify(excess-Q(32,5)*z**2/(1+z**2))==0
    assert sp.limit(norm2(K)*excess,z,0)==Q(2352,3125)
    print("Extra state: pooled 5, true infimum 33/5, capped coefficient 2352/3125.")


def single_ray():
    z=sp.symbols("z",positive=True)
    # p is an unnormalized direction. Prescribe v^T x and v^T p so that
    # the second write equals the orthogonal projection of the teacher.
    e1,e2=I(2)[:,0],I(2)[:,1]
    fixtures=[
        ("first read parallel",sp.Matrix([[1,1],[1,-Q(3,2)]]),e1,e1+z*e2,
         (1+z)/(1+z*z),Q(5,4),2,Q(15,4)),
        ("first projection zero, transverse start",sp.Matrix([[0,Q(5,4)],[2,-Q(3,2)]]),
         sp.Matrix([Q(3,5),Q(4,5)]),e2+z*e1,4*z,1,2,Q(25,3)),
        ("first projection zero, parallel start",sp.Matrix([[0,2],[1,0]]),e1,e1+z*e2,
         2*z,1,1,4),
    ]
    for label,W,x,p,h,tau,power,limit in fixtures:
        t=p.dot(W**2*x)/(p.dot(p)*h)
        v=x.row_join(p).T.inv()*sp.Matrix([h,t])
        K=p*v.T
        excess=sp.factor(two_read_loss(W,K,x)-tau)
        assert sp.simplify(sp.trace(K)-t)==0 and K.det().simplify()==0
        # Squaring avoids the symbolic square root of the rank-one norm.
        squared=sp.factor(norm2(K)**power*excess**2)
        assert sp.limit(squared,z,0)==limit**2
        print(label,": norm power",power,"times excess tends to",limit)


def cycle_horizons():
    u=sp.symbols("u",positive=True)
    b=sp.Integer(3)
    for horizon in range(2,8):
        W=sp.zeros(horizon)
        for i in range(horizon-1):
            W[i+1,i]=1
        W[0,-1]=b
        x=I(horizon)[:,0]
        target=[W**j*x for j in range(1,horizon+1)]
        R=sum(u**(2*i) for i in range(1,horizon))
        M=sum((u**(horizon-j-1)*y for j,y in enumerate(target)),sp.zeros(horizon,1))
        assert sp.expand(norm2(M)-b**2-R)==0
        p=x+u*I(horizon)[:,-1]
        terminal=(p.dot(M))/(norm2(p)*(1+R))
        gap=b**2-p.dot(M)**2/(norm2(p)*(1+R))
        v0=u**(horizon-1)*terminal
        # K=pv^T with v*x=v0 and v*p=1/u.
        row_hidden=(1/u-v0)/u
        assert sp.limit(u**4*norm2(p)*(v0**2+row_hidden**2),u,0)==1
        assert sp.limit(gap/u**2,u,0)==2*b*(b-1)
    print("Exact all-horizon cycle checked at horizons 2 through 7, with b=3.")


def quartic_teacher():
    u=sp.symbols("u",real=True)
    r=sp.sqrt(Q(7,3))
    W=r*sp.Matrix([[0,-1],[1,0]])
    S=sp.diag(1,Q(1,2))
    alpha=1+3*u**2+u**4
    H=u**2*W+3*u*W**2+W**3
    M=H*S
    raw=r**6+7*r**4*u**2+r**2*u**4
    assert zero(M.T*M-raw*S.T*S)
    F=r**6
    A=F-r**2
    assert sp.cancel(F-raw/alpha-A*u**4/alpha)==0
    v=(F/(2*A))**Q(1,6)
    coefficient=3*(A*F**2/4)**Q(1,3)
    assert sp.simplify(A*v**4+F/v**2-coefficient)==0
    print("Quartic three-pass teacher: verified exponent balance and sharp coefficient.")


def all_flatness_orders():
    u,z=sp.symbols("u z",real=True)
    b1=Q(29,10)
    b2=b1*(b1-1)/2
    b3=b2*(b2-1)/(2*b1)
    p=1+b1*z+b2*z**2+b3*z**3
    delta=b3*(1-b3)
    difference=p.subs(z,sp.I*u)*p.subs(z,-sp.I*u)-p.subs(z,u**2)
    assert 0<delta and sp.expand(difference+delta*u**6)==0
    for m in range(1,9):
        baseline=(1+z)**m
        columns=[]
        for j in range(1,m+1):
            tangent=z**j*(1+z)**(m-j)
            term=tangent.subs(z,sp.I*u)*baseline.subs(z,-sp.I*u)
            derivative=sp.Poly(sp.expand(term+sp.conjugate(term)-tangent.subs(z,u**2)),u)
            columns.append(sp.Matrix([derivative.nth(2*i) for i in range(1,m+1)]))
        assert sp.Matrix.hstack(*columns).det()==sp.prod(2**j-1 for j in range(1,m+1))
    print("Flatness weights: rational four-pass example and Jacobians through m=8 checked.")


if __name__=="__main__":
    full_support()
    local_coefficient()
    closure_examples()
    sharp_threshold()
    metric_transport()
    extra_coordinate()
    single_ray()
    cycle_horizons()
    quartic_teacher()
    all_flatness_orders()
