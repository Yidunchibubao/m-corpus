"""Re-use the exact same background and analysis under a separate results root."""
import train_position as study
import audit_position as audit
import measure
import sys
root=study.LOC
def main():
    dest=root/'repeat'
    dest.mkdir(exist_ok=True)
    for mod in [study,audit,measure]:
        mod.LOC=dest
        mod.SEEDS=[1049,1091,1153]
    study.dump(dest/'design.json',dict(seeds=study.SEEDS,repeat=study.sha(root/'REPEAT.md'),plan=study.sha(root/'PLAN.md'),bg=study.sha(study.SHARED/'background.jsonl')))
    if '--score' not in sys.argv:study.train()
    measure.run()
if __name__=='__main__':main()
