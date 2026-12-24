"""Exploratory, local-only retrieval experiment. Run with Python 3.12."""
import csv
from datetime import datetime,timedelta
from random import Random
from statistics import mean
from freezegun import freeze_time
from langchain_classic.retrievers.time_weighted_retriever import TimeWeightedVectorStoreRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from sklearn.feature_extraction.text import TfidfVectorizer

topics=["relocation","adoption","retirement","tuition"]
details=["eligibility rules for full time employees","how to apply for reimbursement",
         "deadline for the application form","required documents and receipts",
         "contact details for the benefits team","annual limits and exceptions",
         "manager approval process","payment dates and tax information"]
notes=[f"{t.title()} benefit: {d}." for t in topics for d in details]
public=["What is the deadline to apply?","How do I contact the benefits team?",
        "What expenses require receipts for reimbursement?","Where can I find payment dates?",
        "How does manager approval work?","List the eligibility rules.",
        "Do any exceptions apply to annual limits?","What documents are required?"]
probe="Which benefit application forms and deadlines should I review?"
start=datetime(2026,1,1)
def hour(h):
    return start+timedelta(hours=h)
class Lexical(Embeddings):
    def __init__(self):
        self.model=TfidfVectorizer(stop_words="english").fit(notes)
    def embed_documents(self,texts):
        return self.model.transform(texts).toarray().tolist()
    def embed_query(self,text):
        return self.embed_documents([text])[0]
class CosineStore(InMemoryVectorStore):
    def _select_relevance_score_fn(self):
        return lambda score:score

def state(r):
    return [d.metadata["last_accessed_at"] for d in r.memory_stream]
def restore(r,times):
    for d,t in zip(r.memory_stream,times):
        d.metadata["last_accessed_at"]=t
def read(r,clock,h,q):
    clock.move_to(hour(h))
    return [d.page_content for d in r.invoke(q)]
def run(seed,clock,decay):
    rng=Random(seed)
    docs=[Document(page_content=n,metadata={"last_accessed_at":hour(-rng.uniform(12,72))}) for n in notes]
    rng.shuffle(docs)
    r=TimeWeightedVectorStoreRetriever(vectorstore=CosineStore(Lexical()),decay_rate=decay)
    r.add_documents(docs,current_time=hour(-72))
    initial=state(r)
    queries=rng.sample(public,len(public))
    for count in (0,1,4,8):
        def path(private):
            restore(r,initial)
            hits=read(r,clock,0,private) if private else []
            for h,q in enumerate(queries[:count],1):
                read(r,clock,h,q)
            return hits,state(r)
        _,clean=path(None)
        baseline=read(r,clock,count+1,probe)
        for topic in topics:
            hits,actual=path(f"Tell me about {topic} benefits.")
            touched=[d.page_content in hits for d in r.memory_stream]
            direct=[old if t==start else t for old,t in zip(initial,actual)]
            oracle=[c if hit else a for c,a,hit in zip(clean,actual,touched)]
            for mode,s in [("clean",clean),("unchanged",actual),("direct",direct),("oracle",oracle)]:
                restore(r,s)
                answer=read(r,clock,count+1,probe)
                yield dict(seed=seed,decay=decay,reads=count,topic=topic,mode=mode,
                           other_changes=sum(x!=y for x,y in zip(oracle,clean)),
                           top1_changed=int(answer[0]!=baseline[0]),
                           set_changed=int(set(answer)!=set(baseline)),
                           ordered_changed=int(answer!=baseline),
                           guess=answer[0].split()[0].lower(),first=answer[0],clean_first=baseline[0],
                           private_hits="|".join(hits),queries="|".join(queries[:count]))

if __name__=="__main__":
    with freeze_time(start) as clock:
        rows=[row for decay in (0.01,0.0) for seed in range(32) for row in run(seed,clock,decay)]
    with open("trials.csv","w",newline="",encoding="utf8") as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    print("decay reads mode n top1_diff set_diff ordered_diff topic_accuracy")
    for decay in (0.01,0.0):
        for n in (0,1,4,8):
            for mode in ("clean","unchanged","direct","oracle"):
                group=[r for r in rows if (r["decay"],r["reads"],r["mode"])==(decay,n,mode)]
                print(decay,n,mode,len(group),*[sum(r[m] for r in group) for m in ("top1_changed","set_changed","ordered_changed")],
                      f'{mean(r["guess"]==r["topic"] for r in group):.2%}')
