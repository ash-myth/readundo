"""Exact append-only first-change index with bounded scans between checkpoints."""
from freq_undo_lazy import LazyFreqUndo

class BudgetFreqUndo(LazyFreqUndo):
    def __init__(self,n,k,capacity,budget=None):
        super().__init__(n,k,capacity)
        self.budget=k*k if budget is None else budget
        assert k<=self.budget<=k*k
        self.tail=[None]*n

    def _span(self,ids,size,prev,width):
        # Once the preceding batch passed, only labels outside it can fail.
        if not width:
            return 0,size
        for i in range(width):
            self.mark[prev[i]]=True
        a=0
        b=size
        while a<b and self.mark[ids[a]]:
            a+=1
        while a<b and self.mark[ids[b-1]]:
            b-=1
        for i in range(width):
            self.mark[prev[i]]=False
        return a,b

    def append(self,row):
        winners=[]
        losers=row[self.k:]
        ids=tuple(x for x,_,_ in losers)
        for w,_,down in row[:self.k]:
            state=self.tail[w]
            if state is None:
                # No older omission contains w.
                state=([None],0,(),0)
            elif losers and losers[0][1]>down:
                link,spent,prev,width=state
                size=0
                for _,key,reduced in losers:
                    if key<=down:
                        break
                    if reduced>down:
                        size=self.k
                        break
                    size+=1
                nxt=[None]
                if size==self.k:
                    # Even k conditional labels force an outside label.
                    if self.slots[w] is not None:
                        self._advance(w,[-1])
                        self.slots[w]=None
                    link[0]=(self.t,(),0,0,0,None,None)
                    spent=0
                else:
                    a,b=self._span(ids,size,prev,width)
                    spent+=max(1,b-a)
                    checkpoint=None
                    if self.slots[w] is not None:
                        self._advance(w,ids[:size])
                    if spent>=self.budget:
                        checkpoint=self.slots[w]
                        if checkpoint is None:
                            checkpoint=self._advance(w,())
                        spent=0
                    link[0]=(self.t,ids,size,a,b,None if checkpoint else nxt,checkpoint)
                state=(nxt,spent,ids,size) if size<self.k else (nxt,0,(),0)
            self.tail[w]=state
            winners.append((w,state[0]))
        self.history[self.t]=winners
        self.t+=1
        return self.t-1

    def first(self,d):
        winners=self.history[d]
        for w,_ in winners:
            self.mark[w]=True
        best=self.t
        for _,link in winners:
            initial=True
            while link[0] is not None:
                t,ids,size,a,b,nxt,checkpoint=link[0]
                if t>=best:
                    break
                if initial:
                    a,b=0,size
                    initial=False
                if not size or any(not self.mark[ids[i]] for i in range(a,b)):
                    best=t
                    break
                if checkpoint is not None:
                    for _,cell in checkpoint:
                        if cell[0] is not None:
                            x,t=cell[0]
                            if t<best and not self.mark[x]:
                                best=t
                    break
                link=nxt
        for w,_ in winners:
            self.mark[w]=False
        return None if best==self.t else best

class QuadraticTimeFreqUndo(BudgetFreqUndo):
    def __init__(self,n,k,capacity):
        super().__init__(n,k,capacity,k)
