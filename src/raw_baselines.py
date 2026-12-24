"""Diagnostic controls for fixed ranked top-2k rows with dense IDs."""
from freq_undo_budget import BudgetFreqUndo

class NoCheckpoint(BudgetFreqUndo):
    """Same extraction, trimming and links as Budget. No threshold can fire."""
    def __init__(self,n,k,capacity):
        super().__init__(n,k,capacity)
        self.budget=capacity*k+1

class RawRows:
    """Defer loser comparisons to lookup. Calls must be sequential."""
    def __init__(self,n,k,capacity):
        self.k=k
        self.t=0
        self.tail=[None]*n
        self.mark=bytearray(n)
        self.history=[None]*capacity

    def append(self,row):
        k=self.k
        shared=None
        links=[]
        for w,_,down in row[:k]:
            link=self.tail[w]
            if link is None:
                link=[w,None]
                self.tail[w]=link
            elif len(row)>k and down<row[k][1]:
                if shared is None:
                    shared=[self.t,row[k:],None,None]
                nxt=[w,None]
                link[1]=(down,shared,nxt)
                link=nxt
                self.tail[w]=link
            links.append(link)
        self.history[self.t]=links
        self.t+=1
        return self.t-1

    def first(self,d):
        links=self.history[d]
        mark=self.mark
        for w,_ in links:
            mark[w]=1
        best=self.t
        stamp=object()
        for link in links:
            while link[1] is not None:
                down,event,link=link[1]
                if event[0]>=best:
                    break
                if event[2] is not stamp:
                    # First unchanged loser dominates all later losers.
                    maximum=None
                    for x,key,reduced in event[1]:
                        value=reduced if mark[x] else key
                        if maximum is None or value>maximum:
                            maximum=value
                        if not mark[x]:
                            break
                    event[2]=stamp
                    event[3]=maximum
                if down<event[3]:
                    best=event[0]
                    break
        for w,_ in links:
            mark[w]=0
        return None if best==self.t else best
