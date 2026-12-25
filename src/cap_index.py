"""Online index for the first changed winner SET. States store raw counts."""
class CapIndex:
    def __init__(self,n,k,bonus):
        # bonus[0..h] is nondecreasing and equal to bonus[h] thereafter.
        self.f=bonus
        self.h=len(bonus)-1
        self.counts=[0]*n
        self.k=k
        self.posts=[[] for _ in range(n)]
        self.first={}
        self.visits=0
        self.t=0
    def append(self,s):
        """s maps candidate IDs to static scores. Ties favor smaller IDs."""
        c,h,f,k=self.counts,self.h,self.f,self.k
        def key(i,omit=()):
            return (s[i]+f[min(h,c[i]-(i in omit))],-i)
        order=sorted(s,key=key,reverse=True)
        win,lose=order[:k],order[k:2*k]
        if lose:
            for w in win:
                if not 0<c[w]<=h or key(w,{w})>=key(lose[0]):
                    continue
                for d,cold in self.posts[w]:
                    self.visits+=1
                    if d in self.first:
                        continue
                    weakest=min(key(i,cold) for i in win)
                    if any(key(i,cold)>weakest for i in lose):
                        self.first[d]=self.t
        cold=frozenset(i for i in win if c[i]<h)
        for i in cold:
            self.posts[i].append((self.t,cold))
        for i in win:
            c[i]+=1
        self.t+=1
        return set(win)
