"""End-to-end CLI entrypoint to reproduce all capstone metrics."""

from src.clustering import run_unsupervised_analysis
from src.preprocessing import (
    audit_sentinels,
    check_physical_consistency,
    clean_noaa_sentinels,
    load_raw_data,
)
from src.supervised import run_classification_benchmark, run_regression_benchmark


def main():
    print("1) Loading & auditing NOAA GSOD dataset...")
    df_raw = load_raw_data()
    print(f"   Rows: {len(df_raw)} | Columns: {df_raw.shape[1]} | Stations: {df_raw['stn'].nunique()}")
    print("\nSentinel Audit (before cleaning):")
    print(audit_sentinels(df_raw).to_string())

    df_clean = clean_noaa_sentinels(df_raw)
    print("\nPhysical consistency checks (after cleaning):", check_physical_consistency(df_clean))

    print("\n2) Running unsupervised discovery...")
    unsup = run_unsupervised_analysis(df_clean)
    best_k = unsup["best_k"]
    evr = unsup["pca"].explained_variance_ratio_
    print(f"   Best k (Silhouette): {best_k}")
    print(f"   PCA 2D explained variance: PC1={evr[0]*100:.2f}%, PC2={evr[1]*100:.2f}% (Total={evr.sum()*100:.2f}%)")
    print("\nCluster Profile Summary:")
    print(unsup["profile"].to_string())

    print("\n3) Running chronological temperature regression benchmark...")
    reg_df = run_regression_benchmark(df_clean, n_clusters=best_k)
    print(reg_df.to_string(index=False))

    print("\n4) Running imbalanced rain_drizzle classification benchmark...")
    rain_df = run_classification_benchmark(df_clean, target_col="rain_drizzle", n_clusters=best_k)
    print(rain_df.to_string(index=False))

    print("\n5) Running secondary snow_ice_pellets classification benchmark...")
    snow_df = run_classification_benchmark(df_clean, target_col="snow_ice_pellets", n_clusters=best_k)
    print(snow_df.to_string(index=False))


if __name__ == "__main__":
    main()
