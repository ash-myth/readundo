"""Single-read removal with fixed queries. Time is measured in hours."""
from inspect import getdoc,getmembers
from random import Random
import pandas as pd
from freezegun import freeze_time
from sklearn.feature_extraction.text import TfidfVectorizer
from pilot import CosineStore,Document,Lexical,TimeWeightedVectorStoreRetriever,hour,start

names=[]
queries=[]
docs=[]
for name,method in getmembers(pd.DataFrame):
    if not name.startswith("_") and callable(method) and getdoc(method):
        names.append(name)
        intro,_,body=getdoc(method).partition("\n\n")
        queries.append(intro)
        docs.append(Document(page_content=f"{name} {body[:1200]}"))
class Corpus(Lexical):
    def __init__(self):
        self.model=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,4)).fit([d.page_content for d in docs])
class Trace(TimeWeightedVectorStoreRetriever):
    def get_salient_docs(self,query):
        if query not in cache:
            cache[query]=super().get_salient_docs(query)
        return cache[query]
    def _get_rescored_docs(self,docs_and_scores):
        scores.append({i:(s or 0.) for i,(_,s) in docs_and_scores.items()})
        return super()._get_rescored_docs(docs_and_scores)
def rank(t,last):
    s=scores[t]
    return sorted(s,key=lambda i:s[i]+base**((t-last[i])*gap),reverse=True)[:k]
def update(last,t,hits):
    for i in hits:
        last[i]=t
def record(r,clock,order,initial):
    scores.clear()
    for d,age in zip(r.memory_stream,initial):
        d.metadata["last_accessed_at"]=hour(age)
    last=initial.copy()
    before=[]
    events=[]
    for t,q in enumerate(order):
        clock.move_to(hour(t))
        hits=[d.metadata["buffer_idx"] for d in r.invoke(queries[q])]
        assert hits==rank(t,last)
        before.append(last.copy())
        events.append(hits)
        update(last,t,hits)
    return before,events

def index_events(before,events):
    first={}
    for t,winners in enumerate(events[:-1]):
        s=scores[t]
        keys={i:(s[i]+base**((t-before[t][i])*gap),-pos) for pos,i in enumerate(s)}
        # In a deployed ranker this is the first 2k entries of its existing ranking.
        shortlist=sorted(s,key=keys.get,reverse=True)[:2*k]
        losers=shortlist[k:]
        winners_set=set(winners)
        owner=before[t][losers[0]]
        alternate=next((keys[i] for i in losers if before[t][i]!=owner),(-float("inf"),0))
        weakest={}
        strongest={}
        for i in shortlist:
            d=before[t][i]
            if d<0 or d in first:
                continue
            adjusted=(s[i]+base**((t-before[d][i])*gap),keys[i][1])
            if i in winners_set:
                weakest[d]=min(weakest.get(d,adjusted),adjusted)
            else:
                strongest[d]=max(strongest.get(d,adjusted),adjusted)
        for d,key in weakest.items():
            rival=alternate if d==owner else keys[losers[0]]
            if key<max(rival,strongest.get(d,rival)):
                first[d]=t
    return first
def simulate(seed,order,before,events):
    index=index_events(before,events)
    stop=len(events)-1
    for d in range(stop-1):
        flip=index.get(d)
        clean=before[d].copy()
        observed=None
        baseline=stop-d-1
        for t in range(d+1,stop):
            hits=rank(t,clean)
            if observed is None and set(hits)!=set(events[t]):
                observed=t
            update(clean,t,hits)
            if clean==before[t+1]:
                baseline=min(baseline,t-d)
        assert observed==flip,(seed,d,observed,flip,events[d],events[flip] if flip else None)
        direct=before[stop].copy()
        oracle=direct.copy()
        for i in events[d]:
            if direct[i]==d:
                direct[i]=before[d][i]
            oracle[i]=clean[i]
        cut=stop if flip is None else flip
        repaired=before[cut].copy()
        for i in events[d]:
            if repaired[i]==d:
                repaired[i]=before[d][i]
        work=0
        for t in range(cut,stop):
            work+=1
            update(repaired,t,rank(t,repaired))
            if repaired==before[t+1]:
                repaired=before[stop].copy()
                break
        assert repaired==clean
        target=rank(stop,clean)
        row=dict(minutes=round(60*gap),baseline_stop=baseline,seed=seed,removed=d,request=names[order[d]],suffix=stop-d-1,
                 first_change=flip if flip is not None else -1,replayed=stop-cut,early_stop=work,probe=names[order[stop]],
                 changed_elsewhere=sum(x!=y for x,y in zip(oracle,clean)))
        for mode,last in [("original",before[stop]),("direct",direct),("oracle",oracle),("repaired",repaired)]:
            hits=rank(stop,last)
            row[mode+"_hit"]=int(order[stop] in hits)
            row[mode+"_state"]=int(last!=clean)
            row[mode+"_set"]=int(set(hits)!=set(target))
            row[mode+"_first"]=int(hits[0]!=target[0])
        row["clean_hit"]=int(order[stop] in target)
        if (seed,d)==(4,31) and gap==1:
            def labels(hits):
                return [names[i] for i in hits]
            example=dict(removed=names[order[d]],first_difference=names[order[flip]],
                         touched=labels(events[d]),probe=names[order[stop]],
                         outside_changes=[names[i] for i in range(len(docs)) if oracle[i]!=clean[i]],
                         oracle_results=labels(rank(stop,oracle)),clean_results=labels(target))
            print(example)
        yield row

if __name__=="__main__":
    gap=1
    scores=[]
    cache={}
    rows=[]
    with freeze_time(start) as clock:
        r=Trace(vectorstore=CosineStore(Corpus()))
        r.add_documents(docs,current_time=hour(-100))
        k,base=r.k,1-r.decay_rate
        for seed in range(32):
            rng=Random(seed)
            order=rng.sample(range(len(docs)),66)
            initial=[-rng.randint(1,72) for _ in docs]
            before,events=record(r,clock,order,initial)
            rows.extend(simulate(seed,order,before,events))
            # Validate one full omission per stream against the library's actual read path.
            d=(seed*7+3)%64
            last=initial.copy()
            for doc,age in zip(r.memory_stream,initial):
                doc.metadata["last_accessed_at"]=hour(age)
            for t,q in enumerate(order):
                if t==d:
                    continue
                clock.move_to(hour(t))
                expected=rank(t,last)
                hits=[doc.metadata["buffer_idx"] for doc in r.invoke(queries[q])]
                assert hits==expected
                update(last,t,hits)
            assert all(doc.metadata["last_accessed_at"]==hour(age) for doc,age in zip(r.memory_stream,last))
            # Reuse only the static candidate scores. Initial ages stay fixed in hours.
            for gap in (1/60,1/6,6,24):
                last=[i/gap for i in initial]
                before=[]
                events=[]
                for t in range(len(order)):
                    before.append(last.copy())
                    events.append(rank(t,last))
                    update(last,t,events[t])
                rows.extend(simulate(seed,order,before,events))
            gap=1
    table=pd.DataFrame(rows)
    table.to_csv("replay_results.csv",index=False)
    print(len(docs),"documents",len(rows),"removal and gap combinations")
    table["skipped"]=(table.replayed==0).astype(int)
    print(table.groupby("minutes").sum(numeric_only=True).T.to_string())
