"""Retrieval ablation study. Run after ingesting the PDF into ChromaDB.

Ground-truth relevance labels must be human-reviewed before publication.
"""
import argparse, csv, json, math, sys
from pathlib import Path
import chromadb


def metrics(ranked, relevant, k):
    relevant=set(relevant); seen=set(); ordered=[]
    for item in ranked:
        if item not in seen: ordered.append(item); seen.add(item)
    hits=[1 if x in relevant else 0 for x in ordered[:k]]
    precision=sum(hits)/k
    recall=sum(hits)/len(relevant) if relevant else float("nan")
    f1=2*precision*recall/(precision+recall) if relevant and precision+recall else 0.0
    mrr=next((1.0/i for i,h in enumerate(hits,1) if h),0.0)
    dcg=sum(h/math.log2(i+1) for i,h in enumerate(hits,1))
    ideal=min(k,len(relevant))
    idcg=sum(1/math.log2(i+1) for i in range(1,ideal+1))
    return {"precision_at_k":precision,"recall_at_k":recall,"f1_at_k":f1,
            "mrr":mrr,"ndcg_at_k":dcg/idcg if idcg else float("nan")}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="evaluation_dataset_with_chunks.json")
    p.add_argument("--chroma",default="chroma_db")
    p.add_argument("--collection",default="medical_documents")
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--output",default="retrieval_experiment_results.csv")
    p.add_argument("--allow-provisional-labels",action="store_true")
    a=p.parse_args()
    if a.top_k<1: p.error("--top-k must be positive")
    data=json.loads(Path(a.dataset).read_text(encoding="utf-8"))
    rows=data.get("questions",[])
    if not rows: raise SystemExit("Dataset has no questions.")
    label_status=data.get("relevance_label_status","unverified")
    if label_status!="human_verified" and not a.allow_provisional_labels:
        raise SystemExit("Labels are unverified. Review them manually, or pass --allow-provisional-labels for exploratory results only.")
    collection=chromadb.PersistentClient(path=a.chroma).get_collection(name=a.collection)
    from retrieval_engine import RetrievalEngine
    engine=RetrievalEngine(collection)
    valid_ids=set(collection.get(include=[])["ids"]); output=[]
    for i,row in enumerate(rows,1):
        rel=[str(x) for x in row.get("relevant_chunks",[]) if str(x) in valid_ids]
        invalid=[str(x) for x in row.get("relevant_chunks",[]) if str(x) not in valid_ids]
        if not rel:
            print(f"Skipping {row.get('id')}: no valid relevance labels",file=sys.stderr); continue
        print(f"[{i}/{len(rows)}] {row['id']} {row['question']}")
        for strategy in ("dense","bm25","hybrid","hybrid_rerank"):
            base={"question_id":row["id"],"category":row.get("category",""),
                  "question":row["question"],"strategy":strategy,"label_status":label_status,
                  "invalid_label_ids":" | ".join(invalid)}
            try:
                found=engine.search(row["question"],strategy=strategy,top_k=a.top_k)
                met=metrics([x["id"] for x in found],rel,a.top_k)
                output.append({**base,"retrieved_ids":" | ".join(x["id"] for x in found),**met,"error":""})
            except Exception as exc:
                output.append({**base,"retrieved_ids":"","error":f"{type(exc).__name__}: {exc}"})
                print(f"{strategy}: {exc}",file=sys.stderr)
    if not output: raise SystemExit("No evaluation rows produced.")
    with open(a.output,"w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in output for k in r)))
        writer.writeheader(); writer.writerows(output)
    print(f"Saved {len(output)} rows to {a.output}; label status={label_status}")
    return 0

if __name__=="__main__": raise SystemExit(main())
