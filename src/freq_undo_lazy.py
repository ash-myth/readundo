"""Exact first changed winner set after one hypothetical omitted read.
Supply sorted top-2k rows of (dense ID, original key, decremented key).
Keys include a fixed tie breaker. Larger keys win. Calls are sequential.
"""
class LazyFreqUndo:
    def __init__(self,n,k,capacity):
        self.k=k
        self.slots=[None]*n
        self.mark=[False]*(n+1)  # -1 is the unconditional label
        self.history=[None]*capacity
        self.t=0

    def _advance(self,w,labels):
        slots=self.slots[w]
        if slots is None:
            slots=[(None,[None]) for _ in range(self.k)]
        if labels:
            # Process hits before misses within this timestamp. Oldest slot is last.
            for x in labels:
                self.mark[x]=True
            used=[]
            free=[]
            for x,cell in slots:
                if x is not None and self.mark[x]:
                    self.mark[x]=False
                    cell[0]=(x,self.t)
                    used.append((x,[None]))
                else:
                    free.append((x,cell))
            for x in labels:
                if self.mark[x]:
                    self.mark[x]=False
                    _,cell=free.pop()
                    cell[0]=(x,self.t)
                    used.append((x,[None]))
            slots=used+free
        self.slots[w]=slots
        return slots

    def append(self,row):
        winners=[]
        losers=row[self.k:]
        for w,_,down in row[:self.k]:
            labels=[]
            for x,key,reduced in losers:
                if key<=down:
                    break
                if reduced>down:
                    labels=[-1]
                    break
                labels.append(x)
            winners.append((w,self._advance(w,labels)))
        self.history[self.t]=winners
        self.t+=1
        return self.t-1

    def first(self,d):
        winners=self.history[d]
        for w,_ in winners:
            self.mark[w]=True
        best=self.t
        for _,slots in winners:
            for _,cell in slots:
                if cell[0] is not None:
                    x,t=cell[0]
                    if not self.mark[x] and t<best:
                        best=t
        for w,_ in winners:
            self.mark[w]=False
        return None if best==self.t else best
