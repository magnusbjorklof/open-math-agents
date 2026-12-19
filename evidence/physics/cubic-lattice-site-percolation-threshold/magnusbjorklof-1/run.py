# SPDX-License-Identifier: Apache-2.0
"""Bounds on cubic site percolation by a stopped exploration."""
import itertools as it
import json
from functools import lru_cache

P,Q=543,2000

MAX=64

def bits(s):
    while s:
        b=s&-s
        yield b
        s-=b

def build():
    # A site is stored as the bit of its index, in distance order.
    N=20
    xyz=sorted((abs(i)+abs(j)+abs(k),i,j,k) for i in range(-N,N+1)
               for j in range(-N,N+1) for k in range(-N,N+1)
               if abs(i)+abs(j)+abs(k)<=N)
    v=[x[1:] for x in xyz]
    near=v[1:7]
    pairs=[p for p in v[7:25] if max(map(abs,p))==1]
    pairs+=[x for x in v[7:25] if x not in pairs]
    win=near+pairs
    rep={x:1<<j for j,x in enumerate(v)}
    def shift(a,b):return tuple(x+y for x,y in zip(a,b))
    def window(a):return tuple(rep[shift(a,x)] for x in win)
    # The first six bits record unavailable neighbors. The next twelve
    # bits record face diagonals, and the last six are axial distance two.
    # Drop second-shell sites hidden behind unavailable neighbors.
    keep=[]
    for z in range(64):
        live=[x for j,x in enumerate(near) if not z>>j&1]
        keep.append(63+sum(64<<j for j,x in enumerate(pairs)
                           if any(shift(a,b)==x for a in live for b in near)))
    perms=[]
    for order in it.permutations(range(3)):
        for sign in it.product((-1,1),repeat=3):
            perms.append([1<<win.index(tuple(x[i]*s for i,s in zip(order,sign))) for x in win])
    cache={}
    def canon(w):
        w &= keep[w&63]
        if w not in cache:
            on=[b.bit_length()-1 for b in bits(w)]
            orbit={sum(p[j] for j in on) for p in perms}
            best=min(orbit)
            for x in orbit:cache[x]=best
        return cache[w]
    hood={}
    local={}
    def prep(b):
        a=v[b.bit_length()-1]
        hood[b]=sum(rep[shift(a,t)] for t in near)
        return hood[b]
    def around(b):
        if b not in local:
            ls=window(v[b.bit_length()-1])
            local[b]=sum(ls),{x:1<<j for j,x in enumerate(ls)}
        return local[b][0]
    def state(b,D):
        if b not in local:
            ls=window(v[b.bit_length()-1])
            local[b]=sum(ls),{x:1<<j for j,x in enumerate(ls)}
        m,rev=local[b]
        u=D&m
        code=0
        while u:
            r=u&-u
            code|=rev[r]
            u-=r
        return code
    source=window((0,0,0))
    def origin(code):
        return 1+sum(x for j,x in enumerate(source) if code>>j&1)
    def grouped(code):
        """Identify first-step subsets by symmetries fixing the initial hole set."""
        w=63&~code
        orbits={}
        for mask in range(1,64):
            if mask&~w:continue
            cnt=min(sum(p[j] for j in range(6) if mask>>j&1) for p in perms
                    if sum(p[j] for j in range(24) if code>>j&1)==code)
            orbits[cnt]=orbits.get(cnt,0)+1
        return [(sum(x for j,x in enumerate(source[:6]) if m>>j&1),mult)
                for m,mult in orbits.items()]
    # Neighbor relations in the 24-site window, in local numbering.
    ring={1<<i:sum(1<<j for j,z in enumerate(win)
          if sum(abs(a-b) for a,b in zip(x,z))==1) for i,x in enumerate(win)}
    return state,origin,hood,prep,around,grouped,ring,canon

def transfer():
    state,origin,hood,prep,around,grouped,ring,canon=build()
    scale=Q**(MAX+12)
    weight={(k,j):P**j*(Q-P)**(k-j)*Q**(MAX-k)
            for k in range(MAX+1) for j in range(k+1)}
    states=[961]
    labels={961:0}
    rows=[]
    def choose(active,D):
        y=active&-active
        minimum=7
        while active:
            b=active&-active
            active-=b
            v=hood.get(b) or prep(b)
            r=(v&~D).bit_count()
            if r<minimum:
                minimum=r
                y=b
        return y

    @lru_cache(maxsize=240000)
    def possibilities(y,E,aux):
        return local_peel(state(y,E),tuple(sorted(state(y,t) for t in aux)))

    @lru_cache(maxsize=90000)
    def local_peel(E,aux):
        """Branch on the earlier sites, then follow chains from the open ones."""
        # Distinct earlier sites may have identical effects. Keep repetitions.
        hs=[(E,0)]
        for t in aux:
            hs += [(r|t,i+1) for r,i in hs]
        out={}
        A=63
        def cascade(r,unseen,a,h):
            # r includes E and all marks. Only untested marks are in unseen.
            t=0
            if a<len(aux)+6:
                score=0
                for b in bits(unseen):
                    z=ring[b]&~r
                    rank=10*(z&A).bit_count()+z.bit_count()
                    if rank>score:
                        score=rank
                        t=z
                        c=b
            if t:
                cascade(r,unseen^c,a+1,h)
                cascade(r|t,(unseen^c)|t,a+1,h+1)
            else:
                u=canon(r)
                out[u]=out.get(u,0)+P**h*(Q-P)**(a-h)*Q**(12-a)
        for r,i in hs:
            cascade(r,r&~E,len(aux)+1,i+1)
        return tuple(out.items())

    def peel(F,D,k,j):
        """Expand a whole layer. Bound the contribution of each possible first winner."""
        visits[0]+=1
        moves=0
        while F:
            u=F&-F
            F-=u
            moves|=hood.get(u) or prep(u)
        moves &= ~D
        D|=moves
        # D now plays the role of E. Keep neighbors of earlier candidates.
        prev=[]
        while moves:
            y=choose(moves,D)
            moves^=y
            H=hood[y]
            if not H&~D:continue
            zone=around(y)&~D
            near=[]
            far=[]
            for adj in prev:
                z=adj&zone
                if z:
                    (near if z&H else far).append(z)
            aux=tuple((near+far)[:6])
            for u,q in possibilities(y,D&around(y),aux):
                if u not in labels:
                    labels[u]=len(states)
                    states.append(u)
                h=labels[u]
                row[h]=row.get(h,0)+mult*weight[k,j]*q
            prev.append(H)

    def visit(D,F,k,j,depth):
        """Single-site expansions before the final layer."""
        if not F:return
        if k+3*j>=LIMIT or depth>=12:
            peel(F,D,k,j)
            return
        while F:
            x=choose(F,D)
            F^=x
            S=hood[x]&~D
            n=S.bit_count()
            if n:break
        else:return
        D|=S
        t=S
        while t:
            visit(D,F|t,k+n,j+t.bit_count(),depth+1)
            t=(t-1)&S
        if F:visit(D,F,k+n,j,depth+1)

    visits=[0]
    # states grows as new types occur. All stopping thresholds are heuristics.
    for i,typ in enumerate(states):
        LIMIT=37 if typ in (961,217,465,1861,1365) else 34 if typ in (6374,3971,20355,93,1397,23303) else 19
        row={}
        D=origin(typ)
        H=hood.get(1) or prep(1)
        n=(H&~D).bit_count()
        initial=grouped(typ)
        if sum(m for _,m in initial) != (1<<n)-1:
            raise ArithmeticError("incomplete orbit count")
        for S,mult in initial:
            visit(D|H,S,n,S.bit_count(),1)
        rows.append(row)
    # Search for a positive integer comparison vector and verify it directly.
    print("types", len(states), "terminal layers", visits[0], flush=True)
    unit = 10**15
    w = [unit]*len(rows)
    for step in range(120):
        x = [sum(m*w[j] for j,m in row.items()) for row in rows]
        margin = min(scale*v-u for v,u in zip(w,x))
        if margin > 0 and min(w) > 0:
            print("iteration", step, "minimum integer margin", margin)
            print(json.dumps({"interval":[str(P)+"/"+str(Q),"1/2"]}))
            return
        peak = max(x)
        w = [1+u*unit//peak for u in x]
    raise ArithmeticError("no strict contraction")

if __name__ == "__main__":
    transfer()

