"""Feature engineering & inference helpers for Social Meter."""
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "Time_spent_Alone",
    "Stage_fear",
    "Social_event_attendance",
    "Going_outside",
    "Drained_after_socializing",
    "Friends_circle_size",
    "Post_frequency",
    "Social_Activity_Score",
    "Alone_to_Social_Ratio",
    "Social_Energy_Strain",
    "Network_Engagement_Index",
]


def augment_and_engineer(df: pd.DataFrame, target_rows: int = 20000, seed: int = 42) -> pd.DataFrame:
    """Memperluas dataset menjadi >= 20.000 baris via bootstrap + Gaussian jitter dan menambah 4 fitur rekayasa."""
    rng = np.random.default_rng(seed)
    n_orig = len(df)
    n_needed = max(0, target_rows - n_orig)

    df_orig = df.copy()
    df_orig["Is_Augmented"] = 0

    sampled_idx = rng.integers(0, n_orig, size=n_needed)
    df_syn = df.iloc[sampled_idx].reset_index(drop=True).copy()

    num_cols = [
        "Time_spent_Alone",
        "Social_event_attendance",
        "Going_outside",
        "Friends_circle_size",
        "Post_frequency",
    ]
    for col in num_cols:
        std = df[col].std()
        col_min, col_max = df[col].min(), df[col].max()
        noise = rng.normal(0, 0.08 * std, size=n_needed)
        df_syn[col] = np.clip(np.round(df_syn[col] + noise, 1), col_min, col_max)

    df_syn["Is_Augmented"] = 1
    full_df = pd.concat([df_orig, df_syn], ignore_index=True)

    stage_bin = (full_df["Stage_fear"] == "Yes").astype(int)
    drain_bin = (full_df["Drained_after_socializing"] == "Yes").astype(int)

    full_df["Social_Activity_Score"] = np.round(
        (full_df["Social_event_attendance"] + full_df["Going_outside"] + full_df["Post_frequency"]) / 3.0, 2
    )
    full_df["Alone_to_Social_Ratio"] = np.round(
        full_df["Time_spent_Alone"] / (full_df["Social_event_attendance"] + 1.0), 2
    )
    full_df["Social_Energy_Strain"] = stage_bin + drain_bin
    full_df["Network_Engagement_Index"] = np.round(
        (full_df["Friends_circle_size"] * 0.6) + (full_df["Post_frequency"] * 0.4), 2
    )
    return full_df


def build_feature_frame(
    time_alone: float,
    stage_fear_yes: bool,
    social_events: float,
    going_outside: float,
    drained_yes: bool,
    friends_size: float,
    post_freq: float,
):
    stage_bin = 1 if stage_fear_yes else 0
    drain_bin = 1 if drained_yes else 0

    social_activity = round((social_events + going_outside + post_freq) / 3.0, 2)
    alone_ratio = round(time_alone / (social_events + 1.0), 2)
    energy_strain = stage_bin + drain_bin
    network_engagement = round((friends_size * 0.6) + (post_freq * 0.4), 2)

    df = pd.DataFrame(
        {
            "Time_spent_Alone": [time_alone],
            "Stage_fear": [stage_bin],
            "Social_event_attendance": [social_events],
            "Going_outside": [going_outside],
            "Drained_after_socializing": [drain_bin],
            "Friends_circle_size": [friends_size],
            "Post_frequency": [post_freq],
            "Social_Activity_Score": [social_activity],
            "Alone_to_Social_Ratio": [alone_ratio],
            "Social_Energy_Strain": [energy_strain],
            "Network_Engagement_Index": [network_engagement],
        }
    )[FEATURE_COLS]

    engineered = {
        "Social_Activity_Score": social_activity,
        "Alone_to_Social_Ratio": alone_ratio,
        "Social_Energy_Strain": energy_strain,
        "Network_Engagement_Index": network_engagement,
    }
    return df, engineered
