import argparse

try:
    from runs.run_pipeline import run_pipeline
except ModuleNotFoundError:
    from run_pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MySQL/MariaDB configuration pipeline")
    parser.add_argument(
        "--start-from",
        choices=["discovery", "planning", "retrieval", "configuration", "execution"],
        default="discovery",
        help="Skip phases before this one (saves tokens during debugging)"
    )
    parser.add_argument("--no-benchmarks", action="store_true", help="Skip benchmarks")
    args = parser.parse_args()

    run_pipeline(
        target="mysql-mariadb",
        goal_profile="high-performance",
        performance_model_path="performance_models/out/mysql-mariadb/PerformanceModel.json",
        use_performance_model=False,
        model=None,
        temperature=1.0,
        reflect_discovery=False,
        reflect_planning=False,
        out_dir="runs/results/mysql-mariadb",
        run_retrieval=True,
        # Benchmark & Optimization parameters
        run_benchmarks=not args.no_benchmarks,
        enable_optimization=False,  # True = run optimization loop after initial benchmark
        max_optimization_iterations=5,  # max iterations before stopping
        convergence_threshold=0.01,  # min improvement (1%) to count as progress
        convergence_patience=2,  # stop after N iterations without improvement
        # Phase skipping
        start_from=args.start_from,
        max_parameters=20,
    )
