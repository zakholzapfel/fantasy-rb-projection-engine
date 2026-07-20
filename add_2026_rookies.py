from pathlib import Path

import nflreadpy as nfl
import polars as pl


HISTORICAL_ROOKIE_SEASONS = list(range(2012, 2026))
CURRENT_SEASON = 2026

VETERAN_FILE = Path(
    "top_30_rb_projections_2026_tuned.csv"
)

ROOKIE_OUTPUT_FILE = Path(
    "rookie_rb_projections_2026.csv"
)

BASELINE_OUTPUT_FILE = Path(
    "rookie_baselines_by_draft_tier.csv"
)

FINAL_OUTPUT_FILE = Path(
    "top_30_rb_projections_2026_final.csv"
)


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
    """Return the first matching column name."""

    for column_name in possible_names:
        if column_name in available_columns:
            return column_name

    raise ValueError(
        f"Could not find any of these columns: {possible_names}"
    )


def draft_tier_expression() -> pl.Expr:
    """Group rookies into broad draft-capital tiers."""

    return (
        pl.when(pl.col("draft_number").is_null())
        .then(pl.lit("UDFA"))

        .when(pl.col("draft_number") <= 32)
        .then(pl.lit("Round 1"))

        .when(pl.col("draft_number") <= 64)
        .then(pl.lit("Round 2"))

        .when(pl.col("draft_number") <= 100)
        .then(pl.lit("Round 3"))

        .when(pl.col("draft_number") <= 160)
        .then(pl.lit("Rounds 4-5"))

        .otherwise(pl.lit("Rounds 6-7"))
        .alias("draft_tier")
    )


def add_weekly_bonuses(stats: pl.DataFrame) -> pl.DataFrame:
    """Add your cumulative single-game yardage bonuses."""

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
        yardage_bonus_points.alias(
            "yardage_bonus_points"
        )
    )


def main() -> None:
    if not VETERAN_FILE.exists():
        raise FileNotFoundError(
            f"Missing veteran projection file: {VETERAN_FILE}"
        )

    print(
        "Downloading historical rookie rosters "
        "and player statistics..."
    )

    historical_rosters = nfl.load_rosters(
        HISTORICAL_ROOKIE_SEASONS
    )

    historical_stats = nfl.load_player_stats(
        HISTORICAL_ROOKIE_SEASONS
    )

    print("Downloading 2026 rosters and depth charts...")

    current_rosters = nfl.load_rosters(
        [CURRENT_SEASON]
    )

    current_depth_charts = nfl.load_depth_charts(
        [CURRENT_SEASON]
    )

    historical_id_column = find_column(
        historical_rosters.columns,
        ["gsis_id", "player_id"],
    )

    historical_name_column = find_column(
        historical_rosters.columns,
        [
            "full_name",
            "player_name",
            "football_name",
        ],
    )

    current_id_column = find_column(
        current_rosters.columns,
        ["gsis_id", "player_id"],
    )

    current_name_column = find_column(
        current_rosters.columns,
        [
            "full_name",
            "player_name",
            "football_name",
        ],
    )

    if "draft_number" not in historical_rosters.columns:
        raise ValueError(
            "The historical roster data does not contain "
            "a draft_number column."
        )

    if "draft_number" not in current_rosters.columns:
        raise ValueError(
            "The 2026 roster data does not contain "
            "a draft_number column."
        )

    historical_rookies = (
        historical_rosters
        .filter(
            (pl.col("position") == "RB")
            & (
                pl.col("rookie_year")
                == pl.col("season")
            )
        )
        .select(
            pl.col(historical_id_column).alias(
                "player_id"
            ),
            pl.col(historical_name_column).alias(
                "player_name"
            ),
            "season",
            "team",
            pl.col("draft_number")
            .cast(pl.Int64, strict=False)
            .alias("draft_number"),
        )
        .filter(pl.col("player_id").is_not_null())
        .unique(
            subset=[
                "player_id",
                "season",
            ],
            keep="last",
        )
        .with_columns(
            draft_tier_expression()
        )
    )

    historical_weekly_stats = (
        historical_stats
        .filter(
            (pl.col("position") == "RB")
            & (pl.col("season_type") == "REG")
        )
    )

    historical_weekly_stats = add_weekly_bonuses(
        historical_weekly_stats
    )

    projection_columns = STATS_TO_PROJECT + [
        "yardage_bonus_points"
    ]

    rookie_season_totals = (
        historical_weekly_stats
        .group_by(
            [
                "player_id",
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
    )

    # Left join keeps historical rookies who recorded
    # no NFL statistics, preventing survivor bias.
    rookie_history = (
        historical_rookies
        .join(
            rookie_season_totals,
            on=[
                "player_id",
                "season",
            ],
            how="left",
        )
        .with_columns(
            pl.col("games")
            .fill_null(0)
            .cast(pl.Int64),

            *[
                pl.col(column_name)
                .fill_null(0)
                for column_name in projection_columns
            ],
        )
    )

    # Median rookie production by draft tier.
    rookie_baselines = (
        rookie_history
        .group_by("draft_tier")
        .agg(
            pl.len().alias(
                "historical_rookie_count"
            ),

            pl.col("games")
            .median()
            .round(2)
            .alias("baseline_games"),

            *[
                pl.col(column_name)
                .median()
                .round(3)
                .alias(
                    f"baseline_{column_name}"
                )
                for column_name in projection_columns
            ],
        )
        .sort("draft_tier")
    )

    rookie_baselines.write_csv(
        BASELINE_OUTPUT_FILE
    )

    print("\nHistorical rookie baselines:\n")
    print(rookie_baselines)

    if "status" in current_rosters.columns:
        roster_status_expression = pl.col("status")
    else:
        roster_status_expression = pl.lit(None)

    current_rookies = (
        current_rosters
        .filter(
            (pl.col("position") == "RB")
            & (
                pl.col("rookie_year")
                == CURRENT_SEASON
            )
        )
        .select(
            pl.col(current_id_column).alias(
                "player_id"
            ),
            pl.col(current_name_column).alias(
                "player_display_name"
            ),
            pl.col("team").alias("team_2026"),
            roster_status_expression.alias(
                "roster_status"
            ),
            pl.col("draft_number")
            .cast(pl.Int64, strict=False)
            .alias("draft_number"),
        )
        .filter(pl.col("player_id").is_not_null())
        .unique(
            subset=["player_id"],
            keep="last",
        )
        .with_columns(
            draft_tier_expression()
        )
    )

    # Keep only the newest depth-chart snapshot
    # for each NFL team.
    latest_team_updates = (
        current_depth_charts
        .group_by("team")
        .agg(
            pl.col("dt")
            .max()
            .alias("latest_dt")
        )
    )

    latest_depth_charts = (
        current_depth_charts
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

    depth_lookup = (
        latest_depth_charts
        .group_by("gsis_id")
        .agg(
            pl.col("pos_rank")
            .min()
            .alias("depth_chart_rank")
        )
        .rename(
            {
                "gsis_id": "player_id",
            }
        )
    )

    rookie_projections = (
        current_rookies
        .join(
            depth_lookup,
            on="player_id",
            how="left",
        )
        .join(
            rookie_baselines,
            on="draft_tier",
            how="left",
        )
        .with_columns(
            # Rookie role adjustment.
            pl.when(
                pl.col("depth_chart_rank") == 1
            )
            .then(1.20)

            .when(
                pl.col("depth_chart_rank") == 2
            )
            .then(0.90)

            .when(
                pl.col("depth_chart_rank") == 3
            )
            .then(0.70)

            .when(
                pl.col("depth_chart_rank") >= 4
            )
            .then(0.50)

            .otherwise(0.50)
            .alias("role_multiplier")
        )
        .with_columns(
            *[
                (
                    pl.col(
                        f"baseline_{column_name}"
                    )
                    * pl.col("role_multiplier")
                )
                .round(2)
                .alias(
                    f"projected_{column_name}"
                )
                for column_name in projection_columns
            ]
        )
        .with_columns(
            (
                # Rushing
                pl.col("projected_carries")
                * 0.25

                + pl.col(
                    "projected_rushing_yards"
                )
                * 0.10

                + pl.col(
                    "projected_rushing_tds"
                )
                * 6

                + pl.col(
                    "projected_rushing_first_downs"
                )

                + pl.col(
                    "projected_rushing_40"
                )

                # Receiving
                + pl.col(
                    "projected_receptions"
                )

                + pl.col(
                    "projected_receiving_yards"
                )
                * 0.10

                + pl.col(
                    "projected_receiving_tds"
                )
                * 6

                + pl.col(
                    "projected_receiving_first_downs"
                )

                + pl.col(
                    "projected_receiving_40"
                )

                # Returns
                + pl.col(
                    "projected_punt_return_yards"
                )
                * 0.10

                + pl.col(
                    "projected_kickoff_return_yards"
                )
                * 0.10

                + pl.col(
                    "projected_special_teams_tds"
                )
                * 6

                # Two-point conversions
                + pl.col(
                    "projected_rushing_2pt_conversions"
                )
                * 2

                + pl.col(
                    "projected_receiving_2pt_conversions"
                )
                * 2

                # Fumbles
                - pl.col(
                    "projected_fumbles_lost_total"
                )
                * 2

                + pl.col(
                    "projected_fumble_recovery_tds"
                )
                * 6

                # Single-game bonuses
                + pl.col(
                    "projected_yardage_bonus_points"
                )
            )
            .round(2)
            .alias("projected_custom_points")
        )
        .sort(
            "projected_custom_points",
            descending=True,
        )
    )

    rookie_output = (
        rookie_projections
        .select(
            [
                "player_display_name",
                "team_2026",
                "roster_status",
                "draft_number",
                "draft_tier",
                "depth_chart_rank",
                "role_multiplier",
                "historical_rookie_count",
                "baseline_games",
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

    rookie_output.write_csv(
        ROOKIE_OUTPUT_FILE
    )

    print("\n2026 rookie RB projections:\n")
    print(rookie_output)

    # Load the tuned veteran rankings.
    veterans = (
        pl.read_csv(VETERAN_FILE)
        .drop("rank")
        .with_columns(
            pl.lit("Veteran").alias(
                "player_type"
            )
        )
    )

    # Format rookie rows to match the veteran table.
    rookies_for_final = (
        rookie_projections
        .with_columns(
            pl.lit("Rookie").alias(
                "player_type"
            ),

            pl.lit(None)
            .cast(pl.Int64)
            .alias("games_2025"),

            pl.lit(None)
            .cast(pl.Float64)
            .alias("touches_2025"),
        )
        .select(
            [
                "player_type",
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

    veterans_for_final = (
        veterans
        .select(
            [
                "player_type",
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

    final_rankings = (
        pl.concat(
            [
                veterans_for_final,
                rookies_for_final,
            ],
            how="diagonal_relaxed",
        )
        .sort(
            "projected_custom_points",
            descending=True,
        )
        .head(30)
        .with_row_index(
            "rank",
            offset=1,
        )
    )

    final_rankings.write_csv(
        FINAL_OUTPUT_FILE
    )

    print(
        "\nFinal 2026 top-30 RB rankings, "
        "including rookies:\n"
    )

    print(final_rankings)

    print(
        "\nCreated:\n"
        f"{BASELINE_OUTPUT_FILE}\n"
        f"{ROOKIE_OUTPUT_FILE}\n"
        f"{FINAL_OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()