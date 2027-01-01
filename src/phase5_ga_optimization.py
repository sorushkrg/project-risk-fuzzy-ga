import os
import sys
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import pygad

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, matthews_corrcoef
import matplotlib.pyplot as plt

from simpful import FuzzySystem

try:
    from membership_function import (
        calculate_mf_parameters,
        build_simpful_variables,
        build_mfs_from_anchors,
        get_mf_anchors,
    )
except ImportError:
    from membership_builder import (
        calculate_mf_parameters,
        build_simpful_variables,
        build_mfs_from_anchors,
        get_mf_anchors,
    )

# =========================================================
# REUSE FROM PHASE 4 (بدون بازنویسی)
# =========================================================

from fuzzy_system import (
    get_project_paths,
    sanitize_feature_names,
    build_mamdani_output_variable,
    extract_cart_leaf_rules,
    merge_fuzzy_rules,
    build_mamdani_rule_strings,
    evaluate_predictions,
    OUTPUT_VARIABLE,
    CLASSIFICATION_THRESHOLD,
    Tee,
)


# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_STATE = 42

# نسبت جدا شدن Validation از Train
# (Test دست‌نخورده می‌ماند)
VALIDATION_FRACTION = 0.20

# ---------------------------------------------------------
# GA hyperparameters
#
# این اعداد شروع محافظه‌کارانه هستند.
# بعد از تست سرعت روی سیستم خودت قابل افزایش‌اند.
# ---------------------------------------------------------

GA_POPULATION_SIZE = 20
GA_NUM_GENERATIONS = 15
GA_NUM_PARENTS_MATING = 8
GA_MUTATION_PERCENT_GENES = 15
GA_KEEP_ELITISM = 2

# subdivisions پایین‌تر فقط برای سرعت حین جستجو
GA_SEARCH_SUBDIVISIONS = 100

# subdivisions کامل برای ارزیابی نهایی
FINAL_SUBDIVISIONS = 1000

# حداقل فاصله‌ی نسبی مجاز بین anchorهای داخلی
MIN_INTERIOR_GAP_RATIO = 0.02

GA_ANCHOR_SEARCH_RADIUS_RATIO = 0.30


# =========================================================
# NUMPY JSON ENCODER
# =========================================================

class NumpyEncoder(json.JSONEncoder):
    """
    json.dump را قادر می‌سازد numpy types را serialize کند.
    """

    def default(self, obj):

        if isinstance(obj, np.integer):
            return int(obj)

        if isinstance(obj, np.floating):
            return float(obj)

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        return super().default(obj)


# =========================================================
# GA CONVERGENCE PLOT
# =========================================================

def save_ga_convergence_plot(
    fitness_history,
    report_dir,
    timestamp,
    expected_generations,
):

    fitness_values = np.asarray(fitness_history, dtype=float)

    if len(fitness_values) == 0:
        raise ValueError("Fitness history is empty.")

    if not np.all(np.isfinite(fitness_values)):
        raise ValueError("Fitness history contains invalid values.")

    # PyGAD may store the initial population fitness
    # in addition to the results of all generations.
    if len(fitness_values) == expected_generations + 1:

        stage_names = (
            ["Initial Population"]
            + [
                f"Generation {i}"
                for i in range(1, expected_generations + 1)
            ]
        )

        tick_labels = ["Initial"] + [
            str(i) for i in range(1, expected_generations + 1)
        ]

        x_axis_label = "Generation (Initial Population = 0)"

    elif len(fitness_values) == expected_generations:

        stage_names = [
            f"Generation {i}"
            for i in range(1, expected_generations + 1)
        ]

        tick_labels = [
            str(i) for i in range(1, expected_generations + 1)
        ]

        x_axis_label = "Generation"

    else:

        stage_names = [
            f"Step {i}"
            for i in range(1, len(fitness_values) + 1)
        ]

        tick_labels = [
            str(i) for i in range(1, len(fitness_values) + 1)
        ]

        x_axis_label = "Iteration"

    x_values = np.arange(len(fitness_values))

    os.makedirs(report_dir, exist_ok=True)

    plot_path = os.path.join(
        report_dir,
        f"phase5_ga_convergence_{timestamp}.png",
    )

    csv_path = os.path.join(
        report_dir,
        f"phase5_ga_fitness_history_{timestamp}.csv",
    )

    # Save numerical history
    history_df = pd.DataFrame({
        "stage": stage_names,
        "best_mcc": fitness_values,
    })

    history_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Create convergence plot
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        x_values,
        fitness_values,
        marker="o",
        markersize=6,
        linewidth=2,
        label="Best Validation MCC",
    )

    best_index = int(np.argmax(fitness_values))
    best_value = float(fitness_values[best_index])

    ax.scatter(
        x_values[best_index],
        best_value,
        s=100,
        marker="*",
        zorder=5,
        label=f"Best MCC = {best_value:.4f}",
    )

    ax.annotate(
        f"{best_value:.4f}",
        xy=(x_values[best_index], best_value),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=10,
    )

    ax.set_title(
        "Genetic Algorithm Convergence",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel(
        x_axis_label,
        fontsize=11,
    )

    ax.set_ylabel(
        "Best MCC",
        fontsize=11,
    )

    ax.set_xticks(x_values)
    ax.set_xticklabels(
        tick_labels,
        rotation=45,
        ha="right",
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.5,
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return plot_path, csv_path, stage_names


# =========================================================
# GA-SPECIFIC MAMDANI INFERENCE
#
# نسخه‌ی مشابه run_mamdani_inference در fuzzy_system.py
# ولی با subdivisions قابل‌تنظیم (برای سرعت در GA).
# =========================================================

def ga_mamdani_inference(
    fuzzy_system,
    X,
    feature_names,
    subdivisions,
):

    import io
    from contextlib import redirect_stdout

    scores = []

    for _, row in X.iterrows():

        for feature in feature_names:

            fuzzy_system.set_variable(
                feature,
                float(row[feature]),
            )

        with redirect_stdout(io.StringIO()):

            result = fuzzy_system.Mamdani_inference(
                [OUTPUT_VARIABLE],
                subdivisions=subdivisions,
                ignore_errors=True,
                ignore_warnings=True,
                verbose=False,
            )

        score = result.get(OUTPUT_VARIABLE, None)

        if score is None:
            scores.append(np.nan)
            continue

        try:
            score = float(score)
        except (TypeError, ValueError):
            scores.append(np.nan)
            continue

        scores.append(
            float(np.clip(score / 100.0, 0.0, 1.0))
        )

    return np.asarray(scores, dtype=float)


# =========================================================
# CHROMOSOME DECODING
#
# هر feature فقط 3 ژن دارد (x1, x2, x3 داخلی).
# x0 و x4 (vmin/vmax) ثابت هستند و توسط GA تغییر نمی‌کنند.
# =========================================================

def decode_chromosome(
    solution,
    feature_names,
    fixed_bounds,
):

    anchors = {}

    index = 0

    for feature in feature_names:

        vmin, vmax = fixed_bounds[feature]

        interior = np.sort(
            solution[index:index + 3]
        )

        index += 3

        data_range = float(vmax - vmin)

        min_gap = max(
            data_range * MIN_INTERIOR_GAP_RATIO,
            1e-8,
        )

        x1, x2, x3 = interior

        x1 = float(
            np.clip(x1, vmin + min_gap, vmax - 3 * min_gap)
        )

        x2 = float(
            np.clip(
                max(x2, x1 + min_gap),
                x1 + min_gap,
                vmax - 2 * min_gap,
            )
        )

        x3 = float(
            np.clip(
                max(x3, x2 + min_gap),
                x2 + min_gap,
                vmax - min_gap,
            )
        )

        anchors[feature] = np.array(
            [vmin, x1, x2, x3, vmax],
            dtype=float,
        )

    return anchors


# =========================================================
# MAIN
# =========================================================

def run_ga_optimization():

    paths = get_project_paths()

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    report_path = os.path.join(
        paths["report_dir"],
        f"phase5_ga_report_{timestamp}.txt",
    )

    original_stdout = sys.stdout

    tee = Tee(report_path)

    sys.stdout = tee

    try:

        # =================================================
        # HEADER
        # =================================================

        print("=" * 80)
        print("PHASE 5 - GA MEMBERSHIP FUNCTION OPTIMIZATION")
        print("=" * 80)

        print("\nArchitecture:")
        print("Phase 4 Mamdani Fuzzy System (Frozen Rules)")
        print("        ↓")
        print("GA Optimization of Interior Anchor Points")
        print("        ↓")
        print("Validation MCC Fitness")
        print("        ↓")
        print("Final Test Evaluation")

        # =================================================
        # STEP 1 - Load data (همان مسیر فاز ۴)
        # =================================================

        print("\n[STEP 1] Loading data...")

        train_path = os.path.join(
            paths["data_dir"], "X_train_selected.csv"
        )

        y_train_path = os.path.join(
            paths["data_dir"], "y_train.csv"
        )

        test_path = os.path.join(
            paths["data_dir"], "X_test_selected.csv"
        )

        y_test_path = os.path.join(
            paths["data_dir"], "y_test.csv"
        )

        for path in [train_path, y_train_path, test_path, y_test_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing file: {path}")

        X_train = pd.read_csv(train_path)

        y_train = pd.read_csv(y_train_path).values.ravel()

        X_test = pd.read_csv(test_path)

        y_test = pd.read_csv(y_test_path).values.ravel()

        feature_names = sanitize_feature_names(
            X_train.columns.tolist()
        )

        X_train.columns = feature_names
        X_test.columns = feature_names

        print(f"✓ X_train: {X_train.shape}")
        print(f"✓ X_test:  {X_test.shape}")
        print(f"✓ Features: {feature_names}")
        print(
            f"✓ Train class distribution: "
            f"{pd.Series(y_train).value_counts().to_dict()}"
        )
        print(
            f"✓ Test class distribution: "
            f"{pd.Series(y_test).value_counts().to_dict()}"
        )

        # =================================================
        # STEP 2 - Validation split (فقط از Train)
        # =================================================

        print("\n[STEP 2] Splitting Train into GA-train / Validation...")

        X_train_ga, X_val, y_train_ga, y_val = train_test_split(
            X_train,
            y_train,
            test_size=VALIDATION_FRACTION,
            stratify=y_train,
            random_state=RANDOM_STATE,
        )

        X_train_ga = X_train_ga.reset_index(drop=True)
        X_val = X_val.reset_index(drop=True)

        print(f"✓ GA-train: {X_train_ga.shape}")
        print(f"✓ Validation: {X_val.shape}")
        print(
            f"✓ Validation class distribution: "
            f"{pd.Series(y_val).value_counts().to_dict()}"
        )

        # =================================================
        # STEP 3 - Load CART
        # =================================================

        print("\n[STEP 3] Loading CART model...")

        cart_model_path = os.path.join(
            paths["models_dir"],
            "decision_tree_model_optimized.pkl",
        )

        if not os.path.exists(cart_model_path):
            raise FileNotFoundError(
                f"CART model not found: {cart_model_path}"
            )

        tree_model = joblib.load(cart_model_path)

        print(f"✓ CART model loaded")
        print(f"✓ Tree depth: {tree_model.get_depth()}")
        print(f"✓ Tree leaves: {tree_model.get_n_leaves()}")

        # =================================================
        # STEP 4 - Baseline membership functions + FROZEN rules
        #
        # این‌ها فقط یک‌بار ساخته می‌شوند و در طول GA ثابت
        # می‌مانند. GA فقط anchorهای داخلی را عوض می‌کند.
        # =================================================

        print("\n[STEP 4] Building baseline MFs and frozen rule base...")

        # ✅ Bug 1 Fix: calculate_mf_parameters returns tuple
        baseline_mfs_params, feature_bounds_data = calculate_mf_parameters(
            tree_model,
            X_train_ga,
            feature_names,
        )

        anchors = get_mf_anchors(
            baseline_mfs_params,
            feature_names,
        )

        fixed_bounds = {
            feature: (
                float(anchors[feature][0]),
                float(anchors[feature][4]),
            )
            for feature in feature_names
        }

        raw_rules = extract_cart_leaf_rules(
            tree_model,
            X_train_ga,
            feature_names,
            baseline_mfs_params,
        )

        structured_rules, duplicate_count = merge_fuzzy_rules(
            raw_rules
        )

        structured_rules = [
            rule for rule in structured_rules if rule["conditions"]
        ]

        frozen_fuzzy_rules = build_mamdani_rule_strings(
            structured_rules
        )

        print(f"✓ Raw CART leaf rules: {len(raw_rules)}")
        print(f"✓ Merged duplicate rules: {duplicate_count}")
        print(f"✓ Frozen rules: {len(frozen_fuzzy_rules)}")

        if not frozen_fuzzy_rules:
            raise RuntimeError("No rules generated — cannot run GA.")

        print("\nBaseline Membership Functions:")

        for feature in feature_names:
            terms = baseline_mfs_params[feature]
            print(f"\n  {feature}:")
            print(f"    Low    = {terms['Low']}")
            print(f"    Medium = {terms['Medium']}")
            print(f"    High   = {terms['High']}")

        # =================================================
        # STEP 5 - GA setup
        # =================================================

        print("\n[STEP 5] Setting up GA...")

        num_genes = len(feature_names) * 3

        gene_space = []

        for feature in feature_names:

            vmin, vmax = fixed_bounds[feature]

            data_range = vmax - vmin

            search_radius = (
                data_range * GA_ANCHOR_SEARCH_RADIUS_RATIO
            )

            # x1, x2, x3 baseline (anchors[feature] = [x0,x1,x2,x3,x4])
            baseline_interior_points = anchors[feature][1:4]

            for baseline_value in baseline_interior_points:

                gene_low = max(
                    vmin,
                    float(baseline_value) - search_radius,
                )

                gene_high = min(
                    vmax,
                    float(baseline_value) + search_radius,
                )

                gene_space.append(
                    {
                        "low": gene_low,
                        "high": gene_high,
                    }
                )

        print(f"✓ Genes per feature: 3 (x1, x2, x3 interior anchors)")
        print(f"✓ Total genes: {num_genes}")
        print(f"✓ Population size: {GA_POPULATION_SIZE}")
        print(f"✓ Generations: {GA_NUM_GENERATIONS}")
        print(f"✓ Fitness: Validation MCC")
        print(f"✓ Search subdivisions: {GA_SEARCH_SUBDIVISIONS}")

        def fitness_func(ga_instance, solution, solution_idx):

            candidate_anchors = decode_chromosome(
                solution,
                feature_names,
                fixed_bounds,
            )

            # ✅ Bug 2 Fix: pass fixed_bounds as 3rd arg
            candidate_mfs_params = build_mfs_from_anchors(
                candidate_anchors,
                feature_names,
                fixed_bounds,
            )

            linguistic_variables = build_simpful_variables(
                candidate_mfs_params
            )

            FS = FuzzySystem(show_banner=False)

            for feature, ling_var in linguistic_variables.items():
                FS.add_linguistic_variable(feature, ling_var)

            FS.add_linguistic_variable(
                OUTPUT_VARIABLE,
                build_mamdani_output_variable(),
            )

            FS.add_rules(frozen_fuzzy_rules)

            scores = ga_mamdani_inference(
                FS,
                X_val,
                feature_names,
                subdivisions=GA_SEARCH_SUBDIVISIONS,
            )

            valid_mask = np.isfinite(scores)

            if not np.any(valid_mask):
                return -1.0

            y_pred = (
                scores[valid_mask] >= CLASSIFICATION_THRESHOLD
            ).astype(int)

            return float(
                matthews_corrcoef(
                    y_val[valid_mask],
                    y_pred,
                )
            )

        ga_instance = pygad.GA(
            num_generations=GA_NUM_GENERATIONS,
            num_parents_mating=GA_NUM_PARENTS_MATING,
            fitness_func=fitness_func,
            sol_per_pop=GA_POPULATION_SIZE,
            num_genes=num_genes,
            gene_space=gene_space,
            gene_type=float,
            parent_selection_type="tournament",
            K_tournament=3,
            crossover_type="uniform",
            mutation_type="random",
            mutation_percent_genes=GA_MUTATION_PERCENT_GENES,
            keep_elitism=GA_KEEP_ELITISM,
            random_seed=RANDOM_STATE,
            save_best_solutions=True,
        )

        # =================================================
        # STEP 6 - Run GA
        # =================================================

        print(
            f"\n[STEP 6] Running GA "
            f"(population={GA_POPULATION_SIZE}, "
            f"generations={GA_NUM_GENERATIONS})..."
        )

        ga_instance.run()

        best_solution, best_fitness, _ = ga_instance.best_solution()

        fitness_history = [
            float(f) for f in ga_instance.best_solutions_fitness
        ]

        # =================================================
        # STEP 6.1 - Generate GA Convergence Plot
        # =================================================

        print("\n[STEP 6.1] Generating GA convergence plot...")

        fitness_plot_path, fitness_csv_path, fitness_stages = (
            save_ga_convergence_plot(
                fitness_history=fitness_history,
                report_dir=paths["report_dir"],
                timestamp=timestamp,
                expected_generations=GA_NUM_GENERATIONS,
            )
        )

        print(f"✓ Convergence plot saved: {fitness_plot_path}")
        print(f"✓ Fitness history CSV saved: {fitness_csv_path}")

        print(f"\n✓ Best validation MCC: {best_fitness:.4f}")

        print("\nGA Fitness History (best MCC per generation):")

        for gen_idx, fit in enumerate(fitness_history, start=1):
            print(f"  Gen {gen_idx:3d}: {fit:.4f}")

        # =================================================
        # STEP 6.5 - Threshold Optimization on Validation
        #
        # با بهترین MF پیدا شده توسط GA، threshold بهینه رو
        # روی validation پیدا می‌کنیم (نه test!).
        # این threshold برای ارزیابی نهایی روی test استفاده میشه.
        # =================================================

        print("\n[STEP 6.5] Finding optimal threshold on Validation set...")

        best_anchors_for_thresh = decode_chromosome(
            best_solution,
            feature_names,
            fixed_bounds,
        )

        best_mfs_for_thresh = build_mfs_from_anchors(
            best_anchors_for_thresh,
            feature_names,
            fixed_bounds,
        )

        FS_thresh = FuzzySystem(show_banner=False)

        for feature, ling_var in build_simpful_variables(
            best_mfs_for_thresh
        ).items():
            FS_thresh.add_linguistic_variable(feature, ling_var)

        FS_thresh.add_linguistic_variable(
            OUTPUT_VARIABLE,
            build_mamdani_output_variable(),
        )

        FS_thresh.add_rules(frozen_fuzzy_rules)

        val_scores = ga_mamdani_inference(
            FS_thresh,
            X_val,
            feature_names,
            subdivisions=FINAL_SUBDIVISIONS,
        )

        val_valid_mask = np.isfinite(val_scores)

        optimal_threshold = CLASSIFICATION_THRESHOLD
        best_val_mcc_thresh = -2.0

        threshold_sweep_results = []

        for t in np.arange(0.30, 0.71, 0.01):
            t = round(float(t), 2)
            if not np.any(val_valid_mask):
                break
            y_pred_t = (val_scores[val_valid_mask] >= t).astype(int)
            mcc_t = float(matthews_corrcoef(y_val[val_valid_mask], y_pred_t))
            threshold_sweep_results.append((t, mcc_t))
            if mcc_t > best_val_mcc_thresh:
                best_val_mcc_thresh = mcc_t
                optimal_threshold = t

        print(f"\nThreshold Sweep on Validation (MCC):")
        for t, mcc_t in threshold_sweep_results:
            marker = " ← BEST" if abs(t - optimal_threshold) < 1e-9 else ""
            print(f"  threshold={t:.2f}  MCC={mcc_t:.4f}{marker}")

        print(f"\n✓ Optimal threshold: {optimal_threshold:.2f}")
        print(f"✓ Validation MCC at optimal threshold: {best_val_mcc_thresh:.4f}")
        print(f"  (GA fitness was at threshold=0.50, MCC={best_fitness:.4f})")

        # =================================================
        # STEP 7 - Final evaluation on Test (فقط یک‌بار)
        # =================================================

        print("\n[STEP 7] Final evaluation on Test set...")

        final_anchors = decode_chromosome(
            best_solution,
            feature_names,
            fixed_bounds,
        )

        # ✅ Bug 2 Fix: pass fixed_bounds as 3rd arg
        final_mfs_params = build_mfs_from_anchors(
            final_anchors,
            feature_names,
            fixed_bounds,
        )

        print("\nOptimized Membership Functions:")

        for feature in feature_names:
            terms = final_mfs_params[feature]
            print(f"\n  {feature}:")
            print(f"    Low    = {terms['Low']}")
            print(f"    Medium = {terms['Medium']}")
            print(f"    High   = {terms['High']}")

        final_linguistic_variables = build_simpful_variables(
            final_mfs_params
        )

        FS_final = FuzzySystem(show_banner=False)

        for feature, ling_var in final_linguistic_variables.items():
            FS_final.add_linguistic_variable(feature, ling_var)

        FS_final.add_linguistic_variable(
            OUTPUT_VARIABLE,
            build_mamdani_output_variable(),
        )

        FS_final.add_rules(frozen_fuzzy_rules)

        test_scores = ga_mamdani_inference(
            FS_final,
            X_test,
            feature_names,
            subdivisions=FINAL_SUBDIVISIONS,
        )

        metrics, cm, y_pred, y_eval = evaluate_predictions(
            y_test,
            test_scores,
            optimal_threshold,
        )

        tn, fp, fn, tp = cm.ravel()

        # =================================================
        # FINAL RESULTS
        # =================================================

        print("\n" + "=" * 80)
        print("PHASE 5 GA — FINAL TEST RESULTS")
        print("=" * 80)

        print(f"Threshold:           {metrics['threshold']:.2f}")
        print(f"Accuracy:            {metrics['accuracy']:.4f}")
        print(f"Balanced Accuracy:   {metrics['balanced_accuracy']:.4f}")
        print(f"Precision:           {metrics['precision']:.4f}")
        print(f"Recall/Sensitivity:  {metrics['recall']:.4f}")
        print(f"Specificity:         {metrics['specificity']:.4f}")
        print(f"F1-Score:            {metrics['f1_score']:.4f}")
        print(f"MCC:                 {metrics['mcc']:.4f}")
        print(f"ROC-AUC:             {metrics['roc_auc']:.4f}")
        print(f"PR-AUC:              {metrics['pr_auc']:.4f}")
        print(f"Valid predictions:   {metrics['valid_samples']}")
        print(f"Invalid predictions: {metrics['invalid_samples']}")

        print("\nConfusion Matrix:")
        print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

        # =================================================
        # STEP 8 - Save results
        # =================================================

        print("\n[STEP 8] Saving results...")

        results = {
            "phase": 5,
            "version": "GA-MF-Optimization-V1",
            "feature_selection": "BPSO",
            "decision_tree": "CART",
            "fuzzy_inference": "Mamdani",
            "ga_config": {
                "population_size": GA_POPULATION_SIZE,
                "num_generations": GA_NUM_GENERATIONS,
                "num_parents_mating": GA_NUM_PARENTS_MATING,
                "mutation_percent_genes": GA_MUTATION_PERCENT_GENES,
                "keep_elitism": GA_KEEP_ELITISM,
                "search_subdivisions": GA_SEARCH_SUBDIVISIONS,
                "final_subdivisions": FINAL_SUBDIVISIONS,
                "validation_fraction": VALIDATION_FRACTION,
                "random_state": RANDOM_STATE,
            },
            "input_features": feature_names,
            "num_features": len(feature_names),
            "num_genes": num_genes,
            "frozen_rule_count": len(frozen_fuzzy_rules),
            "classification_threshold_ga_fitness": float(CLASSIFICATION_THRESHOLD),
            "optimal_threshold": float(optimal_threshold),
            "validation_mcc_at_optimal_threshold": float(best_val_mcc_thresh),
            "validation_mcc_ga_fitness": float(best_fitness),
            "threshold_sweep": [
                {"threshold": t, "val_mcc": mcc_t}
                for t, mcc_t in threshold_sweep_results
            ],
            "fitness_history": fitness_history,
            "fitness_history_stages": fitness_stages,
            "fitness_plot_file": os.path.basename(fitness_plot_path),
            "fitness_csv_file": os.path.basename(fitness_csv_path),
            "baseline_anchors": {
                feature: [float(v) for v in anchors[feature]]
                for feature in feature_names
            },
            "final_anchors": {
                feature: final_anchors[feature].tolist()
                for feature in feature_names
            },
            "baseline_mfs_params": {
                feature: {
                    term: [float(v) for v in params]
                    for term, params in terms.items()
                }
                for feature, terms in baseline_mfs_params.items()
            },
            "final_mfs_params": {
                feature: {
                    term: [float(v) for v in params]
                    for term, params in terms.items()
                }
                for feature, terms in final_mfs_params.items()
            },
            "fuzzy_rules": frozen_fuzzy_rules,
            "final_test_metrics": metrics,
            "confusion_matrix": {
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            },
        }

        # -------------------------------------------------
        # JSON
        # -------------------------------------------------

        json_path = os.path.join(
            paths["report_dir"],
            f"phase5_ga_results_{timestamp}.json",
        )

        with open(json_path, "w", encoding="utf-8") as f:
            # ✅ Bug 5 Fix: NumpyEncoder برای numpy types
            json.dump(results, f, indent=4, ensure_ascii=False,
                      cls=NumpyEncoder)

        print(f"✓ JSON report: {json_path}")

        # -------------------------------------------------
        # Rules TXT (مثل فاز ۴)
        # -------------------------------------------------

        rules_txt_path = os.path.join(
            paths["models_dir"],
            f"phase5_mamdani_rules_{timestamp}.txt",
        )

        with open(rules_txt_path, "w", encoding="utf-8") as f:
            f.write(
                f"# Phase 5 GA — Frozen Mamdani Rules\n"
                f"# Generated: {timestamp}\n"
                f"# Total rules: {len(frozen_fuzzy_rules)}\n"
                f"# Optimal Threshold: {optimal_threshold:.2f}\n"
                f"# Validation MCC (optimal threshold): {best_val_mcc_thresh:.4f}\n"
                f"# Test F1: {metrics['f1_score']:.4f}\n\n"
            )
            for rule in frozen_fuzzy_rules:
                f.write(rule + "\n")

        print(f"✓ Rules TXT: {rules_txt_path}")

        # -------------------------------------------------
        # Rules CSV (مثل فاز ۴ — با field names درست)
        # -------------------------------------------------

        rules_csv_path = os.path.join(
            paths["report_dir"],
            f"phase5_fuzzy_rules_{timestamp}.csv",
        )

        rules_rows = []

        for idx, rule in enumerate(structured_rules, start=1):

            conditions = rule.get("conditions", {})

            # ✅ Bug 3 Fix: field names درست از structured_rules
            row = {
                "rule_id": idx,
                "output_term": rule.get("output_term", ""),
                "defect_probability": float(
                    rule.get("defect_probability", 0.0)
                ),
                "samples": int(rule.get("samples", 0)),
                "weighted_samples": float(
                    rule.get("weighted_samples", 0.0)
                ),
                "average_membership": float(
                    rule.get("average_membership", 0.0)
                ),
                "minimum_membership": float(
                    rule.get("minimum_membership", 0.0)
                ),
                "rule_weight": float(
                    rule.get("rule_weight", 0.0)
                ),
                "rule_support": float(
                    rule.get("rule_support", 0.0)
                ),
                "rule_certainty": float(
                    rule.get("rule_certainty", 0.0)
                ),
                "depth": int(rule.get("depth", 0)),
                "conditions_text": " AND ".join(
                    f"{feature} IS {term}"
                    for feature, term in sorted(conditions.items())
                ),
                "rule_text": rule.get("rule_text", ""),
            }

            rules_rows.append(row)

        rules_df = pd.DataFrame(rules_rows)

        rules_df.to_csv(
            rules_csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        print(f"✓ Rules CSV: {rules_csv_path}")

        # -------------------------------------------------
        # FINAL SUMMARY
        # -------------------------------------------------

        print("\n" + "=" * 80)
        print("PHASE 5 GA COMPLETED")
        print(f"Convergence Plot:     {fitness_plot_path}")
        print(f"Fitness History CSV:  {fitness_csv_path}")
        print("=" * 80)

        print(f"Features:              {len(feature_names)}")
        print(f"Genes:                 {num_genes}")
        print(f"Population:            {GA_POPULATION_SIZE}")
        print(f"Generations:           {GA_NUM_GENERATIONS}")
        print(f"Frozen rules:          {len(frozen_fuzzy_rules)}")
        print(f"Best validation MCC:   {best_fitness:.4f}  (GA fitness @ thresh=0.50)")
        print(f"Optimal threshold:     {optimal_threshold:.2f}  (from validation sweep)")
        print(f"Val MCC @ opt thresh:  {best_val_mcc_thresh:.4f}")
        print(f"Test F1-Score:         {metrics['f1_score']:.4f}")
        print(f"Test MCC:              {metrics['mcc']:.4f}")
        print(f"Test ROC-AUC:          {metrics['roc_auc']:.4f}")
        print(f"\nReport TXT:  {report_path}")
        print(f"JSON:        {json_path}")
        print(f"Rules TXT:   {rules_txt_path}")
        print(f"Rules CSV:   {rules_csv_path}")
        print("=" * 80)

    finally:

        sys.stdout = original_stdout
        tee.close()


if __name__ == "__main__":
    run_ga_optimization()