from pathlib import Path

import nflreadpy as nfl
import polars as pl


INPUT_FILE = Path(
    "top_30_rb_projections_2026_final.csv"
)

DEFENSE_OUTPUT_FILE = Path(
    "defense_rb_points_allowed_2025.csv"
)

SCHEDULE_OUTPUT_FILE = Path(
    "team_rb_schedule_strength_2026.csv"
)

FINAL_OUTPUT_FILE = Path(
    "top_30_rb_projections_2026_sos_adjusted.csv"
)


def stat(column_name: str) -> pl.Expr:
    """Return a statistic with missing values replaced by zero."""
    return pl.col(column_name).fill_null(0)


def add_custom_points(stats: pl.DataFrame) -> pl.DataFrame:
    """Calculate weekly points using the league's scoring rules."""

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
        custom_points
        .round(2)
        .alias("custom_points")
    )


def build_defense_ratings() -> pl.DataFrame:
    """
    Calculate how many custom fantasy points each defense
    allowed to opposing running backs during 2025.
    """

    print(
        "Downloading 2025 player statistics "
        "for defensive matchup ratings..."
    )

    stats = nfl.load_player_stats([2025])

    running_back_stats = (
        stats
        .filter(
            (pl.col("position") == "RB")
            & (pl.col("season_type") == "REG")
            & pl.col("opponent_team").is_not_null()
        )
    )

    running_back_stats = add_custom_points(
        running_back_stats
    )

    # Prefer game_id when available because it uniquely
    # identifies a game. Otherwise, use defense and week.
    if "game_id" in running_back_stats.columns:
        game_group_columns = [
            "opponent_team",
            "game_id",
        ]
    else:
        game_group_columns = [
            "opponent_team",
            "week",
        ]

    # Add together all running backs who played against
    # the same defense in the same game.
    defense_game_results = (
        running_back_stats
        .group_by(game_group_columns)
        .agg(
            pl.col("custom_points")
            .sum()
            .round(2)
            .alias("rb_points_allowed")
        )
    )

    league_average = (
        defense_game_results
        .select(
            pl.col("rb_points_allowed").mean()
        )
        .item()
    )

    if league_average is None or league_average <= 0:
        raise ValueError(
            "Unable to calculate the league-average "
            "RB points allowed."
        )

    defense_ratings = (
        defense_game_results
        .group_by("opponent_team")
        .agg(
            pl.len().alias("games"),

            pl.col("rb_points_allowed")
            .mean()
            .round(2)
            .alias("rb_points_allowed_per_game"),

            pl.col("rb_points_allowed")
            .median()
            .round(2)
            .alias("median_rb_points_allowed"),

            pl.col("rb_points_allowed")
            .std()
            .fill_null(0)
            .round(2)
            .alias("weekly_standard_deviation"),
        )
        .with_columns(
            (
                pl.col("rb_points_allowed_per_game")
                / league_average
            )
            .round(4)
            .alias("defense_index")
        )
        .with_columns(
            # A higher index means the matchup was easier
            # for running backs during 2025.
            pl.when(pl.col("defense_index") >= 1.10)
            .then(pl.lit("Very easy"))

            .when(pl.col("defense_index") >= 1.04)
            .then(pl.lit("Easy"))

            .when(pl.col("defense_index") <= 0.90)
            .then(pl.lit("Very difficult"))

            .when(pl.col("defense_index") <= 0.96)
            .then(pl.lit("Difficult"))

            .otherwise(pl.lit("Average"))
            .alias("matchup_rating")
        )
        .rename(
            {
                "opponent_team": "defense_team",
            }
        )
        .sort(
            "rb_points_allowed_per_game",
            descending=True,
        )
    )

    print(
        "\nLeague-average points allowed to RBs per game: "
        f"{league_average:.2f}"
    )

    print("\n2025 defensive RB matchup ratings:\n")
    print(defense_ratings)

    defense_ratings.write_csv(
        DEFENSE_OUTPUT_FILE
    )

    return defense_ratings


def build_schedule_strength(
    defense_ratings: pl.DataFrame,
) -> pl.DataFrame:
    """
    Calculate each team's 2026 RB strength of schedule
    using its scheduled opponents.
    """

    print("\nDownloading the 2026 NFL schedule...")

    schedules = nfl.load_schedules([2026])

    regular_season = (
        schedules
        .filter(pl.col("game_type") == "REG")
        .select(
            [
                "week",
                "away_team",
                "home_team",
            ]
        )
    )

    if regular_season.height == 0:
        raise ValueError(
            "No 2026 regular-season schedule games "
            "were found."
        )

    # Convert each scheduled game into two rows:
    # one from the away team's perspective and one
    # from the home team's perspective.
    away_team_games = (
        regular_season
        .select(
            [
                "week",
                pl.col("away_team").alias("team"),
                pl.col("home_team").alias("opponent"),
            ]
        )
    )

    home_team_games = (
        regular_season
        .select(
            [
                "week",
                pl.col("home_team").alias("team"),
                pl.col("away_team").alias("opponent"),
            ]
        )
    )

    team_games = pl.concat(
        [
            away_team_games,
            home_team_games,
        ],
        how="vertical",
    )

    opponent_ratings = (
        defense_ratings
        .select(
            [
                pl.col("defense_team").alias("opponent"),
                "rb_points_allowed_per_game",
                "defense_index",
            ]
        )
    )

    schedule_matchups = (
        team_games
        .join(
            opponent_ratings,
            on="opponent",
            how="left",
        )
    )

    missing_defenses = (
        schedule_matchups
        .filter(pl.col("defense_index").is_null())
        .select("opponent")
        .unique()
    )

    if missing_defenses.height > 0:
        print(
            "\nThese opponent abbreviations did not match "
            "the 2025 defense data and will be treated "
            "as league average:\n"
        )
        print(missing_defenses)

    schedule_matchups = (
        schedule_matchups
        .with_columns(
            pl.col("defense_index")
            .fill_null(1.00),

            pl.col("rb_points_allowed_per_game")
            .fill_null(
                defense_ratings
                .select(
                    pl.col(
                        "rb_points_allowed_per_game"
                    ).mean()
                )
                .item()
            ),
        )
    )

    team_schedule_strength = (
        schedule_matchups
        .group_by("team")
        .agg(
            pl.len().alias("scheduled_games"),

            pl.col("defense_index")
            .mean()
            .round(4)
            .alias("average_opponent_defense_index"),

            pl.col("rb_points_allowed_per_game")
            .mean()
            .round(2)
            .alias(
                "average_opponent_rb_points_allowed"
            ),

            pl.col("defense_index")
            .min()
            .round(4)
            .alias("most_difficult_matchup_index"),

            pl.col("defense_index")
            .max()
            .round(4)
            .alias("easiest_matchup_index"),
        )
        .with_columns(
            # Shrink the raw schedule difference to 25%
            # of its original size, then cap it at ±5%.
            (
                1.00
                + (
                    pl.col(
                        "average_opponent_defense_index"
                    )
                    - 1.00
                )
                * 0.25
            )
            .clip(0.95, 1.05)
            .round(4)
            .alias("schedule_multiplier")
        )
        .with_columns(
            pl.when(
                pl.col("schedule_multiplier") >= 1.025
            )
            .then(pl.lit("Easy"))

            .when(
                pl.col("schedule_multiplier") <= 0.975
            )
            .then(pl.lit("Difficult"))

            .otherwise(pl.lit("Average"))
            .alias("schedule_rating")
        )
        .sort(
            "schedule_multiplier",
            descending=True,
        )
    )

    team_schedule_strength.write_csv(
        SCHEDULE_OUTPUT_FILE
    )

    print("\n2026 RB schedule-strength ratings:\n")
    print(team_schedule_strength)

    return team_schedule_strength


def apply_schedule_adjustment(
    team_schedule_strength: pl.DataFrame,
) -> pl.DataFrame:
    """Apply the schedule multiplier to the player rankings."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing rankings file: {INPUT_FILE}"
        )

    rankings = (
        pl.read_csv(INPUT_FILE)
        .rename(
            {
                "rank": "pre_schedule_rank",
            }
        )
        .with_columns(
            pl.col("pre_schedule_rank").cast(pl.Int64)
        )
    )

    schedule_lookup = (
        team_schedule_strength
        .rename(
            {
                "team": "team_2026",
            }
        )
    )

    adjusted_rankings = (
        rankings
        .join(
            schedule_lookup,
            on="team_2026",
            how="left",
        )
        .with_columns(
            pl.col("schedule_multiplier")
            .fill_null(1.00),

            pl.col("schedule_rating")
            .fill_null("Average"),
        )
        .with_columns(
            (
                pl.col("projected_custom_points")
                * pl.col("schedule_multiplier")
            )
            .round(2)
            .alias("schedule_adjusted_points")
        )
        .sort(
            "schedule_adjusted_points",
            descending=True,
        )
        .with_row_index(
            "rank",
            offset=1,
        )
        .with_columns(
            pl.col("rank").cast(pl.Int64)
        )
        .with_columns(
            # Positive number means the player moved up.
            (
                pl.col("pre_schedule_rank")
                - pl.col("rank")
            )
            .alias("rank_change")
        )
        .select(
            [
                "rank",
                "pre_schedule_rank",
                "rank_change",
                "player_type",
                "player_display_name",
                "team_2026",
                "roster_status",
                "depth_chart_rank",
                "role_multiplier",
                "schedule_rating",
                "schedule_multiplier",
                "average_opponent_defense_index",
                "projected_carries",
                "projected_rushing_yards",
                "projected_rushing_tds",
                "projected_receptions",
                "projected_receiving_yards",
                "projected_receiving_tds",
                "projected_custom_points",
                "schedule_adjusted_points",
            ]
        )
    )

    adjusted_rankings.write_csv(
        FINAL_OUTPUT_FILE
    )

    print(
        "\nFinal schedule-adjusted 2026 RB rankings:\n"
    )

    print(adjusted_rankings)

    return adjusted_rankings


def main() -> None:
    defense_ratings = build_defense_ratings()

    schedule_strength = build_schedule_strength(
        defense_ratings
    )

    apply_schedule_adjustment(
        schedule_strength
    )

    print(
        "\nCreated:\n"
        f"{DEFENSE_OUTPUT_FILE}\n"
        f"{SCHEDULE_OUTPUT_FILE}\n"
        f"{FINAL_OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()