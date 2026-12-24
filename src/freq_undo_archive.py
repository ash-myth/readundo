"""Exact lazy frequency index with incremental snapshot compaction."""
from math import isqrt
from freq_undo_lazy import LazyFreqUndo

class ArchiveFreqUndo(LazyFreqUndo):
    def __init__(self,n,k,capacity,radix=None):
        super().__init__(n,k,capacity)
        if radix is None:
            radix=max(2,isqrt(k-1)+1)
        assert radix>=2
        self.periods=[]
        b=radix
        while b<k:
            self.periods.append(b)
            b*=radix
        self.periods.append(k)
        self.groups=[None]*n
        self.known=[None]*capacity

    def _fold(self,d,entry,boundary):
        if not entry[1] or entry[1] is boundary:
            return
        # The snapshot can already contain hits after the boundary.
        for x,_ in self.history[d]:
            self.mark[x]=True
        best=self.t
        for _,cell in entry[1]:
            if cell[0] is not None:
                x,t=cell[0]
                if not self.mark[x] and t<best:
                    best=t
        for x,_ in self.history[d]:
            self.mark[x]=False
        if best==self.t:
            entry[1]=boundary
        else:
            entry[1]=()
            if self.known[d] is None or best<self.known[d]:
                self.known[d]=best

    def append(self,row):
        winners=[]
        losers=row[self.k:]
        for w,_,down in row[:self.k]:
            if self.groups[w] is None:
                self.groups[w]=(0,[None]*self.k,[None]*len(self.periods))
            i,ring,boundaries=self.groups[w]
            for j,b in enumerate(self.periods):
                if i>=b:
                    d,entry=ring[(i-b)%self.k]
                    self._fold(d,entry,boundaries[j])
            labels=[]
            for x,key,reduced in losers:
                if key<=down:
                    break
                if reduced>down:
                    labels=[-1]
                    break
                labels.append(x)
            slots=self._advance(w,labels)
            entry=[w,slots]
            winners.append(entry)
            ring[i%self.k]=(self.t,entry)
            for j,b in enumerate(self.periods):
                if (i+1)%b==0:
                    boundaries[j]=slots
            self.groups[w]=(i+1,ring,boundaries)
        self.history[self.t]=winners
        self.t+=1
        return self.t-1

    def first(self,d):
        found=super().first(d)
        known=self.known[d]
        if known is None:
            return found
        return known if found is None else min(known,found)
