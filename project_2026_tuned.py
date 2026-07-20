import nflreadpy as nfl
import polars as pl


HISTORICAL_SEASONS = [2023, 2024, 2025]
PROJECTED_GAMES = 17
MIN_2025_TOUCHES = 50

STATS_TO_PROJECT = [
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_first_downs",
    "rushing_40",
    "receptions",
    "receiving_yards",
    "receiving_tds",
    "receiving_first_downs",
    "receiving_40",
    "punt_return_yards",
    "kickoff_return_yards",
    "special_teams_tds",
    "rushing_2pt_conversions",
    "receiving_2pt_conversions",
    "fumbles_lost_total",
    "fumble_recovery_tds",
]


def stat(column_name: str) -> pl.Expr:
    """Return a statistic with missing values replaced by zero."""
    return pl.col(column_name).fill_null(0)


def find_column(
    available_columns: list[str],
    possible_names: list[str],
) -> str:
    """Return the first available column from a list of possibilities."""

    for column_name in possible_names:
        if column_name in available_columns:
            return column_name

    raise ValueError(
        f"Could not find any of these columns: {possible_names}"
    )


def load_tuned_weights() -> pl.DataFrame:
    """Read the winning historical weights from the tuning results."""

    results = pl.read_csv("best_model_weights.csv")

    if results.height == 0:
        raise ValueError("best_model_weights.csv contains no results.")

    best = results.row(0, named=True)

    oldest_weight = float(best["oldest_season_weight"])
    middle_weight = float(best["middle_season_weight"])
    newest_weight = float(best["newest_season_weight"])

    print("\nUsing tuned weights:")
    print(f"2023: {oldest_weight:.0%}")
    print(f"2024: {middle_weight:.0%}")
    print(f"2025: {newest_weight:.0%}")

    return pl.DataFrame(
        {
            "season": HISTORICAL_SEASONS,
            "weight": [
                oldest_weight,
                middle_weight,
                newest_weight,
            ],
        }
    )


def add_weekly_bonuses(stats: pl.DataFrame) -> pl.DataFrame:
    """Calculate cumulative single-game yardage bonuses."""

    yardage_bonus_points = (
        # Rushing bonuses
        pl.when(stat("rushing_yards") >= 100)
        .then(1)
        .otherwise(0)

        + pl.when(stat("rushing_yards") >= 150)
        .then(2)
        .otherwise(0)

        + pl.when(stat("rushing_yards") >= 200)
        .then(3)
        .otherwise(0)

        # Receiving bonuses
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
        yardage_bonus_points.alias("yardage_bonus_points")
    )


def main() -> None:
    print("Loading tuned weights...")

    season_weights = load_tuned_weights()

    print("\nDownloading historical statistics...")
    stats = nfl.load_player_stats(HISTORICAL_SEASONS)

    print("Downloading 2026 rosters...")
    rosters = nfl.load_rosters([2026])

    print("Downloading 2026 depth charts...")
    depth_charts = nfl.load_depth_charts([2026])

    weekly_stats = (
        stats
        .filter(
            (pl.col("position") == "RB")
            & (pl.col("season_type") == "REG")
        )
    )

    weekly_stats = add_weekly_bonuses(weekly_stats)

    projection_columns = STATS_TO_PROJECT + [
        "yardage_bonus_points"
    ]

    # Create one summarized record for every player-season.
    season_results = (
        weekly_stats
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

            *[
                stat(column_name)
                .sum()
                .alias(column_name)
                for column_name in projection_columns
            ],
        )
        .filter(pl.col("games") > 0)
        .with_columns(
            *[
                (
                    pl.col(column_name)
                    / pl.col("games")
                ).alias(f"{column_name}_per_game")
                for column_name in projection_columns
            ]
        )
    )

    # Record each player's 2025 workload.
    workload_2025 = (
        season_results
        .filter(pl.col("season") == 2025)
        .with_columns(
            (
                pl.col("carries")
                + pl.col("receptions")
            ).alias("touches_2025")
        )
        .select(
            [
                "player_id",
                pl.col("games").alias("games_2025"),
                "touches_2025",
            ]
        )
    )

    # Apply the tuned weights to every projected statistic.
    weighted_stats = (
        season_results
        .join(
            season_weights,
            on="season",
            how="inner",
        )
        .with_columns(
            *[
                (
                    pl.col(f"{column_name}_per_game")
                    * pl.col("weight")
                ).alias(f"{column_name}_weighted")
                for column_name in projection_columns
            ]
        )
        .group_by(
            [
                "player_id",
                "player_display_name",
            ]
        )
        .agg(
            pl.col("weight")
            .sum()
            .alias("available_weight"),

            *[
                pl.col(f"{column_name}_weighted")
                .sum()
                .alias(f"{column_name}_weighted_total")
                for column_name in projection_columns
            ],
        )
        .filter(pl.col("available_weight") > 0)
        .with_columns(
            *[
                (
                    pl.col(f"{column_name}_weighted_total")
                    / pl.col("available_weight")
                ).alias(f"{column_name}_projected_per_game")
                for column_name in projection_columns
            ]
        )
    )

    # Find relevant 2026 roster columns.
    roster_id_column = find_column(
        rosters.columns,
        ["gsis_id", "player_id"],
    )

    roster_name_column = find_column(
        rosters.columns,
        ["full_name", "player_name", "football_name"],
    )

    if "status" in rosters.columns:
        roster_status_expression = pl.col("status")
    else:
        roster_status_expression = pl.lit(None)

    # Keep active 2026 running backs.
    roster_running_backs = (
        rosters
        .filter(pl.col("position") == "RB")
        .select(
            pl.col(roster_id_column).alias("player_id"),
            pl.col(roster_name_column).alias("roster_name"),
            pl.col("team").alias("team_2026"),
            roster_status_expression.alias("roster_status"),
        )
        .filter(pl.col("player_id").is_not_null())
        .unique(
            subset=["player_id"],
            keep="last",
        )
    )

    # Find the newest depth-chart update for each team.
    latest_team_updates = (
        depth_charts
        .group_by("team")
        .agg(
            pl.col("dt")
            .max()
            .alias("latest_dt")
        )
    )

    current_depth_charts = (
        depth_charts
        .join(
            latest_team_updates,
            on="team",
            how="inner",
        )
        .filter(
            (pl.col("dt") == pl.col("latest_dt"))
            & (pl.col("pos_abb") == "RB")
            & pl.col("gsis_id").is_not_null()
        )
        .with_columns(
            pl.col("pos_rank").cast(
                pl.Int64,
                strict=False,
            )
        )
    )

    # Store one depth-chart rank for each player.
    depth_lookup = (
        current_depth_charts
        .group_by("gsis_id")
        .agg(
            pl.col("pos_rank")
            .min()
            .alias("depth_chart_rank")
        )
        .rename({"gsis_id": "player_id"})
    )

    projections = (
        weighted_stats
        .join(
            workload_2025,
            on="player_id",
            how="inner",
        )
        .filter(
            pl.col("touches_2025") >= MIN_2025_TOUCHES
        )
        .join(
            roster_running_backs,
            on="player_id",
            how="inner",
        )
        .join(
            depth_lookup,
            on="player_id",
            how="left",
        )
        .with_columns(
            # Modest adjustments based on current depth-chart position.
            pl.when(pl.col("depth_chart_rank").is_null())
            .then(1.00)

            .when(pl.col("depth_chart_rank") == 1)
            .then(1.03)

            .when(pl.col("depth_chart_rank") == 2)
            .then(0.95)

            .when(pl.col("depth_chart_rank") == 3)
            .then(0.85)

            .otherwise(0.75)
            .alias("role_multiplier")
        )
        .with_columns(
            *[
                (
                    pl.col(f"{column_name}_projected_per_game")
                    * PROJECTED_GAMES
                    * pl.col("role_multiplier")
                )
                .round(2)
                .alias(f"projected_{column_name}")
                for column_name in projection_columns
            ]
        )
    )

    # Calculate projected fantasy points under your league rules.
    projections = projections.with_columns(
        (
            # Rushing
            pl.col("projected_carries") * 0.25
            + pl.col("projected_rushing_yards") * 0.10
            + pl.col("projected_rushing_tds") * 6
            + pl.col("projected_rushing_first_downs")
            + pl.col("projected_rushing_40")

            # Receiving
            + pl.col("projected_receptions")
            + pl.col("projected_receiving_yards") * 0.10
            + pl.col("projected_receiving_tds") * 6
            + pl.col("projected_receiving_first_downs")
            + pl.col("projected_receiving_40")

            # Returns
            + pl.col("projected_punt_return_yards") * 0.10
            + pl.col("projected_kickoff_return_yards") * 0.10
            + pl.col("projected_special_teams_tds") * 6

            # Two-point conversions
            + pl.col("projected_rushing_2pt_conversions") * 2
            + pl.col("projected_receiving_2pt_conversions") * 2

            # Fumbles
            - pl.col("projected_fumbles_lost_total") * 2
            + pl.col("projected_fumble_recovery_tds") * 6

            # Projected single-game yardage bonuses
            + pl.col("projected_yardage_bonus_points")
        )
        .round(2)
        .alias("projected_custom_points")
    )

    top_30 = (
        projections
        .sort(
            "projected_custom_points",
            descending=True,
        )
        .head(30)
        .with_row_index(
            "rank",
            offset=1,
        )
        .select(
            [
                "rank",
                "player_display_name",
                "team_2026",
                "roster_status",
                "depth_chart_rank",
                "role_multiplier",
                "games_2025",
                "touches_2025",
                "projected_carries",
                "projected_rushing_yards",
                "projected_rushing_tds",
                "projected_rushing_first_downs",
                "projected_receptions",
                "projected_receiving_yards",
                "projected_receiving_tds",
                "projected_receiving_first_downs",
                "projected_custom_points",
            ]
        )
    )

    print("\nTuned 2026 Running Back Projections:\n")
    print(top_30)

    top_30.write_csv(
        "top_30_rb_projections_2026_tuned.csv"
    )

    print(
        "\nSaved as: "
        "top_30_rb_projections_2026_tuned.csv"
    )


if __name__ == "__main__":
    main()