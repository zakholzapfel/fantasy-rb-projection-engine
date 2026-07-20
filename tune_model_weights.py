import nflreadpy as nfl
import polars as pl


DATA_SEASONS = [2021, 2022, 2023, 2024, 2025]
TARGET_SEASONS = [2024, 2025]
MIN_PREVIOUS_SEASON_TOUCHES = 50


def stat(column_name: str) -> pl.Expr:
    """Return a statistic with missing values replaced by zero."""
    return pl.col(column_name).fill_null(0)


def add_custom_points(stats: pl.DataFrame) -> pl.DataFrame:
    """Calculate weekly fantasy points using your league's scoring rules."""

    custom_points = (
        # Rushing
        stat("carries") * 0.25
        + stat("rushing_yards") * 0.10
        + stat("rushing_tds") * 6
        + stat("rushing_first_downs")
        + stat("rushing_40")

        # Receiving
        + stat("receptions")
        + stat("receiving_yards") * 0.10
        + stat("receiving_tds") * 6
        + stat("receiving_first_downs")
        + stat("receiving_40")

        # Kick and punt returning
        + stat("punt_return_yards") * 0.10
        + stat("kickoff_return_yards") * 0.10
        + stat("special_teams_tds") * 6

        # Two-point conversions
        + stat("rushing_2pt_conversions") * 2
        + stat("receiving_2pt_conversions") * 2

        # Fumbles
        - stat("fumbles_lost_total") * 2
        + stat("fumble_recovery_tds") * 6

        # Cumulative rushing-yard bonuses
        + pl.when(stat("rushing_yards") >= 100)
        .then(1)
        .otherwise(0)

        + pl.when(stat("rushing_yards") >= 150)
        .then(2)
        .otherwise(0)

        + pl.when(stat("rushing_yards") >= 200)
        .then(3)
        .otherwise(0)

        # Cumulative receiving-yard bonuses
        + pl.when(stat("receiving_yards") >= 100)
        .then(1)
        .otherwise(0)

        + pl.when(stat("receiving_yards") >= 150)
        .then(2)
        .otherwise(0)

        + pl.when(stat("receiving_yards") >= 200)
        .then(3)
        .otherwise(0)
    )

    return stats.with_columns(
        custom_points.round(2).alias("custom_points")
    )


def build_season_results(stats: pl.DataFrame) -> pl.DataFrame:
    """Create one summarized row per player and season."""

    rb_stats = (
        stats
        .filter(
            (pl.col("position") == "RB")
            & (pl.col("season_type") == "REG")
        )
    )

    rb_stats = add_custom_points(rb_stats)

    return (
        rb_stats
        .group_by(
            [
                "player_id",
                "player_display_name",
                "season",
            ]
        )
        .agg(
            pl.col("week")
            .n_unique()
            .alias("games"),

            stat("carries")
            .sum()
            .alias("carries"),

            stat("receptions")
            .sum()
            .alias("receptions"),

            pl.col("custom_points")
            .sum()
            .round(2)
            .alias("season_points"),
        )
        .with_columns(
            (
                pl.col("carries")
                + pl.col("receptions")
            ).alias("touches"),

            (
                pl.col("season_points")
                / pl.col("games")
            )
            .round(4)
            .alias("points_per_game"),
        )
    )


def generate_weight_combinations() -> list[tuple[float, float, float]]:
    """
    Generate weights in 5% increments.

    Rules:
    - All three weights total 100%.
    - The newest season receives at least as much weight as the middle season.
    - The middle season receives at least as much as the oldest season.
    - The newest season receives at least 40%.
    """

    combinations: list[tuple[float, float, float]] = []

    # Use whole numbers totaling 20 so each unit equals 5%.
    for oldest_units in range(21):
        for middle_units in range(21):
            newest_units = 20 - oldest_units - middle_units

            if newest_units < 0:
                continue

            if newest_units < middle_units:
                continue

            if middle_units < oldest_units:
                continue

            if newest_units < 8:
                continue

            combinations.append(
                (
                    oldest_units / 20,
                    middle_units / 20,
                    newest_units / 20,
                )
            )

    return combinations


def evaluate_weights(
    season_results: pl.DataFrame,
    target_season: int,
    weights: tuple[float, float, float],
) -> dict[str, float | int]:
    """Evaluate one weight combination against one completed season."""

    oldest_weight, middle_weight, newest_weight = weights

    historical_seasons = [
        target_season - 3,
        target_season - 2,
        target_season - 1,
    ]

    weight_table = pl.DataFrame(
        {
            "season": historical_seasons,
            "weight": [
                oldest_weight,
                middle_weight,
                newest_weight,
            ],
        }
    )

    # Only evaluate players who had meaningful usage
    # during the season immediately before the target year.
    eligible_players = (
        season_results
        .filter(
            (pl.col("season") == target_season - 1)
            & (
                pl.col("touches")
                >= MIN_PREVIOUS_SEASON_TOUCHES
            )
        )
        .select("player_id")
        .unique()
    )

    projections = (
        season_results
        .filter(pl.col("season").is_in(historical_seasons))
        .join(
            weight_table,
            on="season",
            how="inner",
        )
        .with_columns(
            (
                pl.col("points_per_game")
                * pl.col("weight")
            ).alias("weighted_ppg")
        )
        .group_by(
            [
                "player_id",
                "player_display_name",
            ]
        )
        .agg(
            pl.col("weighted_ppg")
            .sum()
            .alias("weighted_total"),

            pl.col("weight")
            .sum()
            .alias("available_weight"),
        )
        .filter(pl.col("available_weight") > 0)
        .with_columns(
            (
                pl.col("weighted_total")
                / pl.col("available_weight")
            )
            .round(4)
            .alias("projected_ppg")
        )
        .join(
            eligible_players,
            on="player_id",
            how="inner",
        )
    )

    actual_results = (
        season_results
        .filter(pl.col("season") == target_season)
        .select(
            [
                "player_id",
                pl.col("points_per_game").alias("actual_ppg"),
            ]
        )
    )

    comparison = projections.join(
        actual_results,
        on="player_id",
        how="inner",
    )

    if comparison.height == 0:
        return {
            "target_season": target_season,
            "player_count": 0,
            "ppg_mae": float("nan"),
            "rank_mae": float("nan"),
        }

    projected_ranks = (
        comparison
        .sort("projected_ppg", descending=True)
        .with_row_index("projected_rank", offset=1)
        .with_columns(
            pl.col("projected_rank").cast(pl.Int64)
        )
        .select(
            [
                "player_id",
                "projected_rank",
            ]
        )
    )

    actual_ranks = (
        comparison
        .sort("actual_ppg", descending=True)
        .with_row_index("actual_rank", offset=1)
        .with_columns(
            pl.col("actual_rank").cast(pl.Int64)
        )
        .select(
            [
                "player_id",
                "actual_rank",
            ]
        )
    )

    ranked_comparison = (
        comparison
        .join(
            projected_ranks,
            on="player_id",
            how="inner",
        )
        .join(
            actual_ranks,
            on="player_id",
            how="inner",
        )
        .with_columns(
            (
                pl.col("projected_ppg")
                - pl.col("actual_ppg")
            )
            .abs()
            .alias("absolute_ppg_error"),

            (
                pl.col("projected_rank")
                - pl.col("actual_rank")
            )
            .abs()
            .alias("absolute_rank_error"),
        )
    )

    ppg_mae = (
        ranked_comparison
        .select(pl.col("absolute_ppg_error").mean())
        .item()
    )

    rank_mae = (
        ranked_comparison
        .select(pl.col("absolute_rank_error").mean())
        .item()
    )

    return {
        "target_season": target_season,
        "player_count": ranked_comparison.height,
        "ppg_mae": float(ppg_mae),
        "rank_mae": float(rank_mae),
    }


def main() -> None:
    print("Downloading 2021-2025 NFL player statistics...")

    stats = nfl.load_player_stats(DATA_SEASONS)
    season_results = build_season_results(stats)

    weight_combinations = generate_weight_combinations()

    print(
        f"Testing {len(weight_combinations)} weight combinations "
        f"against {len(TARGET_SEASONS)} seasons..."
    )

    tuning_rows: list[dict[str, float | int]] = []

    for oldest_weight, middle_weight, newest_weight in weight_combinations:
        total_players = 0
        weighted_ppg_error = 0.0
        weighted_rank_error = 0.0

        for target_season in TARGET_SEASONS:
            result = evaluate_weights(
                season_results=season_results,
                target_season=target_season,
                weights=(
                    oldest_weight,
                    middle_weight,
                    newest_weight,
                ),
            )

            player_count = int(result["player_count"])

            if player_count == 0:
                continue

            total_players += player_count

            weighted_ppg_error += (
                float(result["ppg_mae"])
                * player_count
            )

            weighted_rank_error += (
                float(result["rank_mae"])
                * player_count
            )

        if total_players == 0:
            continue

        tuning_rows.append(
            {
                "oldest_season_weight": oldest_weight,
                "middle_season_weight": middle_weight,
                "newest_season_weight": newest_weight,
                "players_evaluated": total_players,
                "average_ppg_error": (
                    weighted_ppg_error / total_players
                ),
                "average_rank_error": (
                    weighted_rank_error / total_players
                ),
            }
        )

    results = (
        pl.DataFrame(tuning_rows)
        .with_columns(
            pl.col("oldest_season_weight").round(2),
            pl.col("middle_season_weight").round(2),
            pl.col("newest_season_weight").round(2),
            pl.col("average_ppg_error").round(4),
            pl.col("average_rank_error").round(4),
        )
        .sort(
            [
                "average_ppg_error",
                "average_rank_error",
            ]
        )
        .with_row_index("result_rank", offset=1)
    )

    best_result = results.head(1)

    print("\nBest weight combination:\n")
    print(best_result)

    print("\nTop 15 combinations:\n")
    print(results.head(15))

    results.write_csv(
        "weight_tuning_results.csv"
    )

    best_result.write_csv(
        "best_model_weights.csv"
    )

    print(
        "\nCreated:\n"
        "weight_tuning_results.csv\n"
        "best_model_weights.csv"
    )


if __name__ == "__main__":
    main()