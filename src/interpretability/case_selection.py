"""Curated case selection for Level B spatial interpretability from calibration/uncertainty outputs."""

from __future__ import annotations

import pandas as pd


def select_task1_curated_cases(
    metadata_df: pd.DataFrame,
    tta_preds_df: pd.DataFrame,
) -> pd.DataFrame:
    """Select a focused, compact cohort of 12 Task 1 test cases (6 High-Conf Correct, 6 High-Conf Errors).

    Prioritizes clinically relevant disease-activity-change classes (Reduced=0, Worsened=2) alongside
    key confusion pairs, enforcing distinct volume pairs so every example comes from a unique exam pair.
    """
    df = pd.merge(metadata_df, tta_preds_df, on="case", how="inner", validate="one_to_one")
    df["label"] = df["label"].astype(int)
    df["pred_clean"] = df["pred_clean"].astype(int)
    df["pred_tta"] = df["pred_tta"].astype(int)
    # Use clean pass predictions for Level B exact single-pass logit consistency (and prefer clean==tta agreement)
    df["clean_tta_match"] = df["pred_clean"] == df["pred_tta"]
    df["vol_pair_key"] = df["LOCALIZER_at_ti"].astype(str) + "__" + df["LOCALIZER_at_ti+1"].astype(str)

    selected_rows: list[dict] = []
    used_vol_pairs: set[str] = set()

    def _pick(subset: pd.DataFrame, k: int, archetype: str, group_tag: str) -> None:
        ranked = subset.sort_values(
            by=["clean_tta_match", "conf_clean", "predictive_entropy"],
            ascending=[False, False, True],
        )
        picked = 0
        for _, row in ranked.iterrows():
            vkey = str(row["vol_pair_key"])
            if vkey in used_vol_pairs:
                continue
            rec = row.to_dict()
            rec["archetype"] = archetype
            rec["selection_group"] = group_tag
            selected_rows.append(rec)
            used_vol_pairs.add(vkey)
            picked += 1
            if picked >= k:
                break

    # 6 High-Confidence Correct exemplars (prioritizing Reduced & Worsened)
    correct = df[df["label"] == df["pred_clean"]]
    _pick(correct[correct["label"] == 0], 2, "high_conf_correct", "Correct: Reduced")
    _pick(correct[correct["label"] == 2], 2, "high_conf_correct", "Correct: Worsened")
    _pick(correct[correct["label"] == 1], 1, "high_conf_correct", "Correct: Stable")
    _pick(correct[correct["label"] == 3], 1, "high_conf_correct", "Correct: Other")

    # 6 High-Confidence Errors (prioritizing missed Worsened & Reduced, plus Stable<->Other)
    errors = df[df["label"] != df["pred_clean"]]
    _pick(errors[(errors["label"] == 2) & (errors["pred_clean"] == 1)], 2, "high_conf_error", "Error: Worsened->Stable")
    _pick(errors[(errors["label"] == 0) & (errors["pred_clean"] == 1)], 1, "high_conf_error", "Error: Reduced->Stable")
    _pick(errors[(errors["label"] == 1) & (errors["pred_clean"] == 0)], 1, "high_conf_error", "Error: Stable->Reduced")
    _pick(errors[(errors["label"] == 1) & (errors["pred_clean"] == 3)], 1, "high_conf_error", "Error: Stable->Other")
    _pick(errors[(errors["label"] == 3) & (errors["pred_clean"] == 1)], 1, "high_conf_error", "Error: Other->Stable")

    return pd.DataFrame(selected_rows).reset_index(drop=True)


def select_task2_curated_volumes(
    metadata_df: pd.DataFrame,
    tta_preds_df: pd.DataFrame,
) -> pd.DataFrame:
    """Select a focused, compact cohort of 10 distinct Task 2 test volumes (4 Correct, 6 Errors).

    Highlights Reduced (0) true positives and missed Increased (2 -> 1) and Reduced (0 -> 1) volumes.
    """
    merged = pd.merge(metadata_df, tta_preds_df, on="case", how="inner", validate="one_to_one")
    merged["label"] = merged["label"].astype(int)
    merged["pred_clean"] = merged["pred_clean"].astype(int)
    merged["pred_tta"] = merged["pred_tta"].astype(int)

    vol_df = (
        merged.groupby("LOCALIZER", as_index=False)
        .agg(
            side_eye=("side_eye", "first"),
            sex=("sex", "first"),
            age=("age", "first"),
            num_current_visit=("num_current_visit", "first"),
            n_orig_slices=("case", "count"),
            label=("label", "first"),
            pred_clean=("pred_clean", "first"),
            pred_tta=("pred_tta", "first"),
            conf_clean=("conf_clean", "first"),
            conf_tta=("conf_tta", "first"),
            predictive_entropy=("predictive_entropy", "first"),
            epistemic_mi=("epistemic_mi", "first"),
            tta_agreement=("tta_agreement", "first"),
        )
    )
    vol_df["clean_tta_match"] = vol_df["pred_clean"] == vol_df["pred_tta"]

    selected_rows: list[dict] = []
    used_locs: set[str] = set()

    def _pick(subset: pd.DataFrame, k: int, archetype: str, group_tag: str) -> None:
        ranked = subset.sort_values(
            by=["clean_tta_match", "conf_clean", "predictive_entropy"],
            ascending=[False, False, True],
        )
        picked = 0
        for _, row in ranked.iterrows():
            loc = str(row["LOCALIZER"])
            if loc in used_locs:
                continue
            rec = row.to_dict()
            rec["archetype"] = archetype
            rec["selection_group"] = group_tag
            selected_rows.append(rec)
            used_locs.add(loc)
            picked += 1
            if picked >= k:
                break

    # 4 High-Confidence Correct volumes (Class 2 Increased has 0 true positives)
    correct = vol_df[vol_df["label"] == vol_df["pred_clean"]]
    _pick(correct[correct["label"] == 0], 2, "high_conf_correct", "Correct: Reduced")
    _pick(correct[correct["label"] == 1], 2, "high_conf_correct", "Correct: Stable")

    # 6 High-Confidence Error volumes (spotlighting missed Increased and Reduced)
    errors = vol_df[vol_df["label"] != vol_df["pred_clean"]]
    _pick(errors[(errors["label"] == 2) & (errors["pred_clean"] == 1)], 3, "high_conf_error", "Error: Increased->Stable")
    _pick(errors[(errors["label"] == 0) & (errors["pred_clean"] == 1)], 2, "high_conf_error", "Error: Reduced->Stable")
    _pick(errors[(errors["label"] == 1) & (errors["pred_clean"] == 0)], 1, "high_conf_error", "Error: Stable->Reduced")

    return pd.DataFrame(selected_rows).reset_index(drop=True)
