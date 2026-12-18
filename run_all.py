"""Run every step from step1 to step8, in order.

Usage: python run_all.py
Each step can also be run alone, for example: python step3_regression.py
"""

import time

import step1_prepare_data
import step2_eda
import step3_regression
import step4_classification
import step5_clustering
import step6_pca_lda
import step7_time_check
import step8_final_test

# The steps in the order they must run (each one reads the files the earlier ones wrote)
STEPS = [
    ("Step 1: prepare data", step1_prepare_data),
    ("Step 2: EDA", step2_eda),
    ("Step 3: regression", step3_regression),
    ("Step 4: classification", step4_classification),
    ("Step 5: clustering", step5_clustering),
    ("Step 6: PCA and LDA", step6_pca_lda),
    ("Step 7: time check", step7_time_check),
    ("Step 8: final test", step8_final_test),
]


def main():
    total_start = time.perf_counter()
    for name, step in STEPS:
        print("=" * 60)
        print(name)
        print("=" * 60)
        start = time.perf_counter()
        step.main()
        print(name, "took", round(time.perf_counter() - start, 1), "seconds")
    print("All steps done in", round(time.perf_counter() - total_start, 1), "seconds")


if __name__ == "__main__":
    main()
