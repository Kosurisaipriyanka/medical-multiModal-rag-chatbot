"""Run the paired no-retrieval vs dense-RAG generation evaluation.

Requires GROQ_API_KEY in .env. Retrieval-only metrics are in evaluate_retrieval.py.
"""
import argparse, csv, json
from pathlib import Path
from dotenv import load_dotenv
import os
from groq import Groq
import chromadb
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="evaluation_dataset.json")
    p.add_argument("--chroma",default="chroma_db")
    p.add_argument("--collection",default="medical_documents")
    p.add_argument("--output",default="answer_generation_results.csv")
    p.add_argument("--model",default=os.getenv("GROQ_MODEL","qwen/qwen3.6-27b"))
    p.add_argument("--top-k",type=int,default=5)
    a=p.parse_args()
    key=os.getenv("GROQ_API_KEY")
    if not key: raise SystemExit("GROQ_API_KEY missing from .env.")
    data=json.loads(Path(a.dataset).read_text(encoding="utf-8"))
    questions=data.get("questions",[])
    if not questions: raise SystemExit("Dataset has no questions.")
    client=Groq(api_key=key)
    db=chromadb.PersistentClient(path=a.chroma).get_collection(name=a.collection)
    encoder=SentenceTransformer("all-MiniLM-L6-v2")
    def generate(question,context=None):
        system=("You provide general medical information, not diagnosis. Do not assert that a person has a disease. "
                "When evidence is missing, say so and recommend qualified medical care when appropriate.")
        prompt=question if context is None else ("Use only relevant information in these passages. "
                "State when the passages do not answer the question.\n\n"+context+"\n\nQuestion: "+question)
        response=client.chat.completions.create(model=a.model,messages=[
            {"role":"system","content":system},{"role":"user","content":prompt}],
            temperature=0.2,max_completion_tokens=1024)
        return (response.choices[0].message.content or "").strip()
    out=[]
    for i,row in enumerate(questions,1):
        q=row["question"]; rec={"question_id":row.get("id",f"Q{i:02d}"),"question":q}
        try:
            before=generate(q); rec["no_rag_answer"]=before; rec["no_rag_error"]=""
        except Exception as exc:
            before=""; rec["no_rag_answer"]=""; rec["no_rag_error"]=f"{type(exc).__name__}: {exc}"
        try:
            qvec=encoder.encode(q).tolist()
            found=db.query(query_embeddings=[qvec],n_results=a.top_k,include=["documents","metadatas"])
            docs=found["documents"][0] or []; metas=found["metadatas"][0] or []
            context="\n\n---\n\n".join(
                f"Source: {(m or {}).get('source','unknown')}\n{d}" for d,m in zip(docs,metas))
            after=generate(q,context); rec["rag_answer"]=after; rec["rag_error"]=""
            rec["retrieved_count"]=len(docs)
            rec["retrieved_sources"]=" | ".join((m or {}).get("source","unknown") for m in metas)
        except Exception as exc:
            after=""; rec["rag_answer"]=""; rec["rag_error"]=f"{type(exc).__name__}: {exc}"
            rec["retrieved_count"]=0; rec["retrieved_sources"]=""
        try:
            ref=row.get("reference_answer","")
            if before and ref:
                rec["no_rag_embedding_similarity"]=float(cosine_similarity(encoder.encode([before]),encoder.encode([ref]))[0][0])
            else: rec["no_rag_embedding_similarity"]=None
            if after and ref:
                rec["rag_embedding_similarity"]=float(cosine_similarity(encoder.encode([after]),encoder.encode([ref]))[0][0])
            else: rec["rag_embedding_similarity"]=None
        except Exception as exc:
            rec["similarity_error"]=f"{type(exc).__name__}: {exc}"
        out.append(rec)
        print(f"{i}/{len(questions)} {rec['question_id']} no_rag={bool(rec['no_rag_answer'])} rag={bool(rec['rag_answer'])}")
    with open(a.output,"w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)))
        writer.writeheader(); writer.writerows(out)
    print(f"Saved {len(out)} rows to {a.output}. Similarity is a proxy, not human factuality evaluation.")
if __name__=="__main__": main()
