# Reads the drawn diagrams back from the TikZ files in figs/ and compares them, up to isotopy of the sphere, with the codes in anc/.
# It also checks that changing the circled crossings gives the next stage. Python standard library only.
import re,json,glob,sys
def pts(s): return [tuple(map(float,p)) for p in re.findall(r'\((-?[\d.]+),(-?[\d.]+)\)',s)]
def fromtikz(t):
    comp={};gaps={}
    for sty,body in re.findall(r'\\draw\[(knot|circ|circb)\] ([^;]*);',t):
        P=pts(body)
        if len(P)>2: assert P[0]==P[-1] and sty not in comp; comp[sty]=P
    for body in re.findall(r'\\draw\[gap\] ([^;]*);',t):
        (a,b),(c,d)=pts(body);gaps[(round((a+c)/2,3),round((b+d)/2,3))]='h' if b==d else 'v'
    seg=[]
    for s,P in comp.items():
        for i in range(len(P)-1):
            assert (P[i][0]==P[i+1][0])!=(P[i][1]==P[i+1][1]); seg.append((s,i,P[i],P[i+1]))
    X={}
    for s,i,a,b in seg:
        for u,j,c,d in seg:
            if a[1]==b[1] and c[0]==d[0] and min(a[0],b[0])<c[0]<max(a[0],b[0]) and min(c[1],d[1])<a[1]<max(c[1],d[1]): X[(c[0],a[1])]=1
    for s,i,a,b in seg:           # no touching or overlapping lines other than at crossings
        for u,j,c,d in seg:
            if (s,i)<(u,j):
                x0,x1=max(min(a[0],b[0]),min(c[0],d[0])),min(max(a[0],b[0]),max(c[0],d[0]));y0,y1=max(min(a[1],b[1]),min(c[1],d[1])),min(max(a[1],b[1]),max(c[1],d[1]))
                if x0<=x1 and y0<=y1:
                    n=len(comp[s])-1
                    assert (x0==x1 and y0==y1) and ((x0,y0) in X or (s==u and (abs(i-j) in(1,n-1)))),('overlap',s,i,u,j)
    assert set(X)==set(gaps),(set(X)^set(gaps))
    K=sorted(X);ix={p:k for k,p in enumerate(K)};D={(1,0):0,(0,1):1,(-1,0):2,(0,-1):3}
    under={k:(1 if gaps[p]=='h' else 0) for p,k in ix.items()}      # over-strand horizontal: under-strand leaves north
    nb={};col={}
    for s,P in comp.items():
        seq=[]
        for i in range(len(P)-1):
            a,b=P[i],P[i+1];d=((b[0]>a[0])-(b[0]<a[0]),(b[1]>a[1])-(b[1]<a[1]))
            on=[p for p in K if min(a[0],b[0])<=p[0]<=max(a[0],b[0]) and min(a[1],b[1])<=p[1]<=max(a[1],b[1]) and p not in(a,b)]
            for p in sorted(on,key=lambda p:(p[0]-a[0])*d[0]+(p[1]-a[1])*d[1]): seq.append((ix[p],D[d]))
        for (k,d),(l,e) in zip(seq,seq[1:]+seq[:1]):
            A=(k,(d-under[k])%4);B=(l,(e+2-under[l])%4);nb[A]=B;nb[B]=A;col[A]=col[B]={'knot':0,'circ':1,'circb':2}[s]
    marks=[ix[p] for p in [tuple(map(float,q)) for q in re.findall(r'\\draw\[chg\] \((-?[\d.]+),(-?[\d.]+)\) circle',t)]]
    return nb,col,len(K),marks
def frompd(pd,circles):
    where={};nb={};col={}
    for k,c in enumerate(pd):
        for s,e in enumerate(c): where.setdefault(e,[]).append((k,s))
    for e,(a,b) in where.items():
        c=next((i+1 for i,q in enumerate(circles) if e in q),0);nb[a]=b;nb[b]=a;col[a]=col[b]=c
    return nb,col,len(pd)
def canon(nb,col,n,flip=()):
    best=None
    f=lambda k,s:(k,(s+(1 if k in flip else 0))%4)               # a changed crossing: over and under exchanged
    g=lambda k,s:(k,(s-(1 if k in flip else 0))%4)
    for k0 in range(n):
        for s0 in(0,2):
            lab={k0:(0,s0)};order=[k0];out=[]
            for k in order:
                b=lab[k][1]
                for t in range(4):
                    sl=(b+t)%4;l,m=g(*nb[f(k,sl)])
                    if l not in lab: lab[l]=(len(order),m-m%2);order.append(l)
                    out.append((lab[l][0],(m-lab[l][1])%4,col[f(k,sl)]))
            assert len(order)==n
            if best is None or out<best: best=out
    return best
tot=0;allok=True
for f in ('A0','A1','B','B1','B2','D0','D1','D2'):
    J=json.load(open('anc/moves_%s.json'%f))['stages'];pic={}
    for p in sorted(glob.glob('figs/all_%s_*.tex'%f)):
        for st,i,t in re.findall(r'\\cell\{(\w+?)_\{(\d+)\}\}\{%\s*\\begin\{tikzpicture\}(.*?)\\end\{tikzpicture\}',open(p).read(),re.S): assert (st,int(i)) not in pic; pic[st,int(i)]=t
    ok=True;need=0
    for st,name in (('I','I'),('II','II'),('III','III'),('knot','IV')):
        for i,d in enumerate(J[st]['diagrams']):
            if name=='IV' and i==0: continue
            need+=1;q=fromtikz(pic[name,i]);good=canon(*q[:3])==canon(*frompd(d['pd'],d.get('circles',[])))
            if st in('I','II') and i==len(J[st]['diagrams'])-1:
                e=J['II' if st=='I' else 'III']['diagrams'][0];good&=len(q[3])==(1 if st=='I' else 2) and canon(q[0],q[1],q[2],set(q[3]))==canon(*frompd(e['pd'],e['circles']))
            else: good&=not q[3]
            ok&=good
            if not good: print('  bad',f,name,i)
    print(f,'pictures',len(pic),'needed',need,'all equal to the stored diagrams, circled crossings correct:',ok and len(pic)==need);tot+=need;allok&=ok and len(pic)==need
    if f in('A0','D0'):
        r=[]
        for k,(st,i) in enumerate((('I',0),('I',-1),('II',0),('II',-1),('III',0),('III',-1))):
            q=fromtikz(open('figs/flow_%s_%d.tex'%(f,k+1)).read());d=J[st]['diagrams'][i];r.append(canon(*q[:3])==canon(*frompd(d['pd'],d['circles'])))
        print('  outline figure',r);allok&=all(r);tot+=6
print(tot,'pictures,','ALL CHECKS PASSED' if allok else 'FAILED')
