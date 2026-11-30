"""Paired typed-versus-spoken query evaluation for speech error propagation."""
import argparse, csv, json
from pathlib import Path
import whisper
import chromadb
from jiwer import wer
from retrieval_engine import RetrievalEngine

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="speech_pairs.json")
    p.add_argument("--chroma",default="chroma_db")
    p.add_argument("--collection",default="medical_documents")
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--whisper-model",default="base")
    p.add_argument("--output",default="speech_error_propagation_results.csv")
    a=p.parse_args()
    data=json.loads(Path(a.dataset).read_text(encoding="utf-8"))
    pairs=data.get("pairs",[])
    if not pairs: raise SystemExit("No speech pairs in dataset.")
    asr=whisper.load_model(a.whisper_model)
    col=chromadb.PersistentClient(path=a.chroma).get_collection(name=a.collection)
    engine=RetrievalEngine(col); output=[]
    for i,pair in enumerate(pairs,1):
        pid=pair["id"]; typed=pair["typed_question"]; audio=Path(pair["audio_file"])
        base={"pair_id":pid,"typed_question":typed,"audio_file":str(audio)}
        if not audio.is_file(): output.append({**base,"error":"Audio file not found"}); continue
        try:
            transcript=asr.transcribe(str(audio),fp16=False).get("text","").strip()
            score=float(wer(typed.lower(),transcript.lower())) if typed.strip() else None
            a_ids=[x["id"] for x in engine.search(typed,"hybrid",a.top_k)]
            b_ids=[x["id"] for x in engine.search(transcript,"hybrid",a.top_k)] if transcript else []
            aset,bset=set(a_ids),set(b_ids)
            output.append({**base,"transcription":transcript,"wer":score,
                "typed_retrieved_ids":" | ".join(a_ids),"spoken_retrieved_ids":" | ".join(b_ids),
                "retrieval_overlap_at_k":len(aset&bset)/len(aset) if aset else None,
                "ranked_list_jaccard":len(aset&bset)/len(aset|bset) if aset|bset else None,"error":""})
            print(f"{i}/{len(pairs)} {pid}: WER={score}")
        except Exception as exc:
            output.append({**base,"error":f"{type(exc).__name__}: {exc}"})
    with open(a.output,"w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in output for k in r)))
        writer.writeheader(); writer.writerows(output)
    print(f"Saved {len(output)} records to {a.output}")
if __name__=="__main__": main()