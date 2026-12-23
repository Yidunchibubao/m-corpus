"""Evaluate the development set before scoring the original held-out panel."""
import experiment as e
import review
import binding
import check_pairs
def main():
    check_pairs.check()
    for cond in e.CONDITIONS:
        for seed in e.SEEDS:
            assert (e.HERE/cond/'base'/str(seed)/'done.json').exists()
    review.review(False)
    print('Finished dev panel. Evaluating original items.',flush=True)
    e.unlock()
    review.review(True)
    binding.main()
if __name__=='__main__':main()
