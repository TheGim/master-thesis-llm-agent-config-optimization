try:
    from runs.run_pipeline import run_pipeline
except ModuleNotFoundError:
    from run_pipeline import run_pipeline


if __name__ == "__main__":
    run_pipeline(
        target="mysql-mariadb",
        goal_profile="high-performance",
        performance_model_path="performance_models/out/mysql-mariadb/PerformanceModel.json",
        use_performance_model=True,
        model=None,
        temperature=0.0,
        reflect_discovery=False,
        reflect_planning=False,
        out_dir="runs/results/mysql-mariadb_performance_model",
        run_retrieval=True,
        # Benchmark & Optimization parameters
        run_benchmarks=False,
        enable_optimization=False,
        max_optimization_iterations=10,
        convergence_threshold=0.01,
        convergence_patience=3,
    )
