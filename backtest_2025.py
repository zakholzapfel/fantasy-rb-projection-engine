import nflreadpy as nfl
import polars as pl


TARGET_SEASON = 2025

SEASON_WEIGHTS = pl.DataFrame(
    {
        "season": [2022, 2023, 2024],
        "weight": [0.15, 0.25, 0.60],
    }
)


def stat(column_name: str) -> pl.Expr:
    """Return a statistic with missing values replaced by zero."""
    return pl.col(column_name).fill_null(0)


def add_custom_points(stats: pl.DataFrame) -> pl.DataFrame:
    """Calculate weekly fantasy points using your league's rules."""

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

        # Kick and punt returns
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


def main() -> None:
    print("Downloading 2022-2025 running back statistics...")

    stats = nfl.load_player_stats(
        [2022, 2023, 2024, 2025]
    )

    rb_stats = (
        stats
        .filter(
            (pl.col("position") == "RB")
            & (pl.col("season_type") == "REG")
        )
    )

    rb_stats = add_custom_points(rb_stats)

    # One row for each player in each season.
    season_results = (
        rb_stats
        .group_by(
            [
                "player_id",
                "player_display_name",
                "season",
            ]
        )
        .agg(
            pl.col("team")
            .drop_nulls()
            .last()
            .alias("team"),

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
            .round(3)
            .alias("points_per_game"),
        )
    )

    # Only test players who had meaningful usage in 2024.
    eligible_players = (
        season_results
        .filter(
            (pl.col("season") == 2024)
            & (pl.col("touches") >= 50)
        )
        .select("player_id")
        .unique()
    )

    # Pretend it is before the 2025 season.
    # Use only 2022-2024 data to project 2025.
    historical_projections = (
        season_results
        .filter(pl.col("season") < TARGET_SEASON)
        .join(
            SEASON_WEIGHTS,
            on="season",
            how="inner",
        )
        .with_columns(
            (
                pl.col("points_per_game")
                * pl.col("weight")
            ).alias("weighted_points_per_game")
        )
        .group_by(
            [
                "player_id",
                "player_display_name",
            ]
        )
        .agg(
            pl.col("weighted_points_per_game")
            .sum()
            .alias("weighted_total"),

            pl.col("weight")
            .sum()
            .alias("available_weight"),
        )
        .with_columns(
            (
                pl.col("weighted_total")
                / pl.col("available_weight")
            )
            .round(2)
            .alias("projected_points_per_game")
        )
        .with_columns(
            (
                pl.col("projected_points_per_game") * 17
            )
            .round(2)
            .alias("projected_2025_points")
        )
        .join(
            eligible_players,
            on="player_id",
            how="inner",
        )
    )

    # Actual 2025 results.
    actual_2025 = (
        season_results
        .filter(pl.col("season") == TARGET_SEASON)
        .select(
            [
                "player_id",
                pl.col("team").alias("team_2025"),
                pl.col("games").alias("actual_games"),
                pl.col("season_points").alias(
                    "actual_2025_points"
                ),
                pl.col("points_per_game").alias(
                    "actual_points_per_game"
                ),
            ]
        )
    )

    comparison = (
        historical_projections
        .join(
            actual_2025,
            on="player_id",
            how="inner",
        )
        .with_columns(
            # Projection using the number of games actually played.
            (
                pl.col("projected_points_per_game")
                * pl.col("actual_games")
            )
            .round(2)
            .alias("projected_points_actual_games")
        )
        .with_columns(
            # Error from assuming a full 17-game season.
            (
                pl.col("projected_2025_points")
                - pl.col("actual_2025_points")
            )
            .round(2)
            .alias("full_season_point_error"),

            (
                pl.col("projected_2025_points")
                - pl.col("actual_2025_points")
            )
            .abs()
            .round(2)
            .alias("absolute_full_season_error"),

            # Error when controlling for games played.
            (
                pl.col("projected_points_actual_games")
                - pl.col("actual_2025_points")
            )
            .round(2)
            .alias("same_games_point_error"),

            (
                pl.col("projected_points_actual_games")
                - pl.col("actual_2025_points")
            )
            .abs()
            .round(2)
            .alias("absolute_same_games_error"),

            # Per-game scoring error.
            (
                pl.col("projected_points_per_game")
                - pl.col("actual_points_per_game")
            )
            .round(2)
            .alias("ppg_error"),

            (
                pl.col("projected_points_per_game")
                - pl.col("actual_points_per_game")
            )
            .abs()
            .round(2)
            .alias("absolute_ppg_error"),
        )
    )

    # Projected ranking.
    projected_ranks = (
        comparison
        .sort(
            "projected_2025_points",
            descending=True,
        )
        .with_row_index(
            "projected_rank",
            offset=1,
        )
        .with_columns(
            pl.col("projected_rank").cast(pl.Int64)
        )
    )

    # Actual ranking.
    actual_ranks = (
        comparison
        .select(
            [
                "player_id",
                "actual_2025_points",
            ]
        )
        .sort(
            "actual_2025_points",
            descending=True,
        )
        .with_row_index(
            "actual_rank",
            offset=1,
        )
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

    final_comparison = (
        projected_ranks
        .join(
            actual_ranks,
            on="player_id",
            how="left",
        )
        .with_columns(
            (
                pl.col("projected_rank")
                - pl.col("actual_rank")
            )
            .abs()
            .alias("absolute_rank_error")
        )
        .select(
            [
                "projected_rank",
                "actual_rank",
                "player_display_name",
                "team_2025",
                "actual_games",
                "projected_points_per_game",
                "actual_points_per_game",
                "ppg_error",
                "absolute_ppg_error",
                "projected_2025_points",
                "projected_points_actual_games",
                "actual_2025_points",
                "full_season_point_error",
                "absolute_full_season_error",
                "same_games_point_error",
                "absolute_same_games_error",
                "absolute_rank_error",
            ]
        )
    )

    average_full_season_error = (
        final_comparison
        .select(
            pl.col("absolute_full_season_error").mean()
        )
        .item()
    )

    average_same_games_error = (
        final_comparison
        .select(
            pl.col("absolute_same_games_error").mean()
        )
        .item()
    )

    average_ppg_error = (
        final_comparison
        .select(
            pl.col("absolute_ppg_error").mean()
        )
        .item()
    )

    average_rank_error = (
        final_comparison
        .select(
            pl.col("absolute_rank_error").mean()
        )
        .item()
    )

    print("\n2025 Backtest Results:\n")
    print(final_comparison.head(30))

    print(
        "\nAverage error assuming 17 games: "
        f"{average_full_season_error:.2f} points"
    )

    print(
        "Average error using actual games played: "
        f"{average_same_games_error:.2f} points"
    )

    print(
        "Average points-per-game error: "
        f"{average_ppg_error:.2f} points"
    )

    print(
        "Average ranking error: "
        f"{average_rank_error:.2f} positions"
    )

    biggest_misses = (
        final_comparison
        .sort(
            "absolute_ppg_error",
            descending=True,
        )
        .head(15)
    )

    print("\nBiggest per-game projection misses:\n")
    print(biggest_misses)

    final_comparison.write_csv(
        "backtest_2025_results.csv"
    )

    biggest_misses.write_csv(
        "backtest_2025_biggest_misses.csv"
    )

    print(
        "\nCreated:\n"
        "backtest_2025_results.csv\n"
        "backtest_2025_biggest_misses.csv"
    )


if __name__ == "__main__":
    main()