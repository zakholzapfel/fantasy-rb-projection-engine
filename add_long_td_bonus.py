from pathlib import Path

import nflreadpy as nfl
import polars as pl


HISTORICAL_SEASONS = [2023, 2024, 2025]
PROJECTED_GAMES = 17

INPUT_FILE = Path(
    "top_30_rb_projections_2026_sos_adjusted.csv"
)

ROOKIE_DETAILS_FILE = Path(
    "rookie_rb_projections_2026.csv"
)

ROOKIE_BASELINES_FILE = Path(
    "rookie_baselines_by_draft_tier.csv"
)

DETAILS_OUTPUT_FILE = Path(
    "long_td_bonus_projections_2026.csv"
)

FINAL_OUTPUT_FILE = Path(
    "top_30_rb_projections_2026_complete.csv"
)


SEASON_WEIGHTS = pl.DataFrame(
    {
        "season": [2023, 2024, 2025],
        "weight": [0.10, 0.10, 0.80],
    }
)


def normalize_name(column_name: str) -> pl.Expr:
    """Create a simplified name for matching across files."""

    return (
        pl.col(column_name)
        .cast(pl.Utf8)
        .str.to_lowercase()
        .str.replace_all(r"[^a-z0-9]", "")
    )


def require_columns(
    dataframe: pl.DataFrame,
    required_columns: list[str],
    dataframe_name: str,
) -> None:
    """Raise a helpful error if required columns are missing."""

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataframe_name} is missing these columns: "
            f"{missing_columns}"
        )


def numeric(column_name: str) -> pl.Expr:
    """Convert a column to numbers and replace invalid values with zero."""

    return (
        pl.col(column_name)
        .cast(pl.Float64, strict=False)
        .fill_null(0)
    )


def load_play_by_play() -> pl.DataFrame:
    """Load and validate historical NFL play-by-play data."""

    print(
        "Downloading 2023-2025 play-by-play data.\n"
        "This file is much larger than the weekly statistics, "
        "so it may take a few minutes..."
    )

    pbp = nfl.load_pbp(HISTORICAL_SEASONS)

    require_columns(
        pbp,
        [
            "season",
            "season_type",
            "rusher_player_id",
            "receiver_player_id",
            "rushing_yards",
            "receiving_yards",
            "rush_touchdown",
            "pass_touchdown",
        ],
        "Play-by-play data",
    )

    return pbp.filter(
        pl.col("season_type") == "REG"
    )


def calculate_league_long_td_rates(
    pbp: pl.DataFrame,
) -> tuple[float, float]:
    """
    Calculate how often a 40+ yard rushing or receiving play
    resulted in a touchdown.
    """

    long_rushing_plays = pbp.filter(
        pl.col("rusher_player_id").is_not_null()
        & (numeric("rushing_yards") >= 40)
    )

    long_receiving_plays = pbp.filter(
        pl.col("receiver_player_id").is_not_null()
        & (numeric("receiving_yards") >= 40)
    )

    long_rushing_touchdowns = long_rushing_plays.filter(
        numeric("rush_touchdown") == 1
    )

    long_receiving_touchdowns = long_receiving_plays.filter(
        numeric("pass_touchdown") == 1
    )

    rushing_rate = (
        long_rushing_touchdowns.height
        / long_rushing_plays.height
        if long_rushing_plays.height > 0
        else 0.0
    )

    receiving_rate = (
        long_receiving_touchdowns.height
        / long_receiving_plays.height
        if long_receiving_plays.height > 0
        else 0.0
    )

    print(
        "\nLeague rate of 40+ yard rushing plays "
        f"that became touchdowns: {rushing_rate:.1%}"
    )

    print(
        "League rate of 40+ yard receptions "
        f"that became touchdowns: {receiving_rate:.1%}"
    )

    return rushing_rate, receiving_rate


def build_veteran_long_td_projections(
    pbp: pl.DataFrame,
) -> pl.DataFrame:
    """
    Use each veteran's 2023-2025 long-touchdown history
    to project 2026 long touchdowns.
    """

    print("\nBuilding veteran long-touchdown projections...")

    player_stats = nfl.load_player_stats(
        HISTORICAL_SEASONS
    )

    require_columns(
        player_stats,
        [
            "player_id",
            "player_display_name",
            "position",
            "season",
            "season_type",
            "week",
        ],
        "Player statistics",
    )

    player_games = (
        player_stats
        .filter(
            (pl.col("position") == "RB")
            & (pl.col("season_type") == "REG")
        )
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
            .alias("games")
        )
    )

    rushing_long_tds = (
        pbp
        .filter(
            pl.col("rusher_player_id").is_not_null()
            & (numeric("rushing_yards") >= 40)
            & (numeric("rush_touchdown") == 1)
        )
        .group_by(
            [
                pl.col("rusher_player_id").alias(
                    "player_id"
                ),
                "season",
            ]
        )
        .agg(
            pl.len().alias(
                "long_rushing_touchdowns"
            )
        )
    )

    receiving_long_tds = (
        pbp
        .filter(
            pl.col("receiver_player_id").is_not_null()
            & (numeric("receiving_yards") >= 40)
            & (numeric("pass_touchdown") == 1)
        )
        .group_by(
            [
                pl.col("receiver_player_id").alias(
                    "player_id"
                ),
                "season",
            ]
        )
        .agg(
            pl.len().alias(
                "long_receiving_touchdowns"
            )
        )
    )

    player_seasons = (
        player_games
        .join(
            rushing_long_tds,
            on=["player_id", "season"],
            how="left",
        )
        .join(
            receiving_long_tds,
            on=["player_id", "season"],
            how="left",
        )
        .with_columns(
            pl.col("long_rushing_touchdowns")
            .fill_null(0),

            pl.col("long_receiving_touchdowns")
            .fill_null(0),
        )
        .with_columns(
            (
                pl.col("long_rushing_touchdowns")
                / pl.col("games")
            ).alias("long_rushing_td_per_game"),

            (
                pl.col("long_receiving_touchdowns")
                / pl.col("games")
            ).alias("long_receiving_td_per_game"),
        )
        .join(
            SEASON_WEIGHTS,
            on="season",
            how="inner",
        )
        .with_columns(
            (
                pl.col("long_rushing_td_per_game")
                * pl.col("weight")
            ).alias("weighted_rushing_rate"),

            (
                pl.col("long_receiving_td_per_game")
                * pl.col("weight")
            ).alias("weighted_receiving_rate"),
        )
    )

    veteran_projections = (
        player_seasons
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

            pl.col("weighted_rushing_rate")
            .sum()
            .alias("weighted_rushing_total"),

            pl.col("weighted_receiving_rate")
            .sum()
            .alias("weighted_receiving_total"),
        )
        .filter(
            pl.col("available_weight") > 0
        )
        .with_columns(
            (
                pl.col("weighted_rushing_total")
                / pl.col("available_weight")
            ).alias(
                "projected_long_rushing_td_per_game"
            ),

            (
                pl.col("weighted_receiving_total")
                / pl.col("available_weight")
            ).alias(
                "projected_long_receiving_td_per_game"
            ),

            normalize_name(
                "player_display_name"
            ).alias("name_key"),
        )
        .with_columns(
            (
                pl.col(
                    "projected_long_rushing_td_per_game"
                )
                * PROJECTED_GAMES
            )
            .round(3)
            .alias(
                "base_projected_long_rushing_tds"
            ),

            (
                pl.col(
                    "projected_long_receiving_td_per_game"
                )
                * PROJECTED_GAMES
            )
            .round(3)
            .alias(
                "base_projected_long_receiving_tds"
            ),
        )
        .select(
            [
                "name_key",
                "base_projected_long_rushing_tds",
                "base_projected_long_receiving_tds",
            ]
        )
    )

    return veteran_projections


def build_rookie_long_td_projections(
    rushing_long_td_rate: float,
    receiving_long_td_rate: float,
) -> pl.DataFrame:
    """
    Estimate rookie long touchdowns from historical rookie
    40+ yard play baselines and league touchdown rates.
    """

    if not ROOKIE_DETAILS_FILE.exists():
        print(
            "\nRookie detail file was not found. "
            "Rookies will receive a zero long-TD bonus."
        )

        return pl.DataFrame(
            schema={
                "name_key": pl.Utf8,
                "base_projected_long_rushing_tds": (
                    pl.Float64
                ),
                "base_projected_long_receiving_tds": (
                    pl.Float64
                ),
            }
        )

    if not ROOKIE_BASELINES_FILE.exists():
        print(
            "\nRookie baseline file was not found. "
            "Rookies will receive a zero long-TD bonus."
        )

        return pl.DataFrame(
            schema={
                "name_key": pl.Utf8,
                "base_projected_long_rushing_tds": (
                    pl.Float64
                ),
                "base_projected_long_receiving_tds": (
                    pl.Float64
                ),
            }
        )

    rookie_details = pl.read_csv(
        ROOKIE_DETAILS_FILE
    )

    rookie_baselines = pl.read_csv(
        ROOKIE_BASELINES_FILE
    )

    require_columns(
        rookie_details,
        [
            "player_display_name",
            "draft_tier",
            "role_multiplier",
        ],
        "Rookie projection file",
    )

    require_columns(
        rookie_baselines,
        [
            "draft_tier",
            "baseline_rushing_40",
            "baseline_receiving_40",
        ],
        "Rookie baseline file",
    )

    return (
        rookie_details
        .join(
            rookie_baselines.select(
                [
                    "draft_tier",
                    "baseline_rushing_40",
                    "baseline_receiving_40",
                ]
            ),
            on="draft_tier",
            how="left",
        )
        .with_columns(
            normalize_name(
                "player_display_name"
            ).alias("name_key"),

            pl.col("baseline_rushing_40")
            .fill_null(0),

            pl.col("baseline_receiving_40")
            .fill_null(0),

            pl.col("role_multiplier")
            .fill_null(0.50),
        )
        .with_columns(
            (
                pl.col("baseline_rushing_40")
                * pl.col("role_multiplier")
                * rushing_long_td_rate
            )
            .round(3)
            .alias(
                "base_projected_long_rushing_tds"
            ),

            (
                pl.col("baseline_receiving_40")
                * pl.col("role_multiplier")
                * receiving_long_td_rate
            )
            .round(3)
            .alias(
                "base_projected_long_receiving_tds"
            ),
        )
        .select(
            [
                "name_key",
                "base_projected_long_rushing_tds",
                "base_projected_long_receiving_tds",
            ]
        )
        .unique(
            subset=["name_key"],
            keep="first",
        )
    )


def apply_long_td_bonus(
    veteran_projections: pl.DataFrame,
    rookie_projections: pl.DataFrame,
) -> pl.DataFrame:
    """Add the missing +2 long-touchdown bonus."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing rankings file: {INPUT_FILE}"
        )

    rankings = pl.read_csv(INPUT_FILE)

    require_columns(
        rankings,
        [
            "rank",
            "player_type",
            "player_display_name",
            "team_2026",
            "role_multiplier",
            "schedule_multiplier",
            "schedule_adjusted_points",
        ],
        "Final rankings file",
    )

    veterans = (
        rankings
        .filter(
            pl.col("player_type") == "Veteran"
        )
        .with_columns(
            normalize_name(
                "player_display_name"
            ).alias("name_key")
        )
        .join(
            veteran_projections,
            on="name_key",
            how="left",
        )
    )

    rookies = (
        rankings
        .filter(
            pl.col("player_type") == "Rookie"
        )
        .with_columns(
            normalize_name(
                "player_display_name"
            ).alias("name_key")
        )
        .join(
            rookie_projections,
            on="name_key",
            how="left",
        )
    )

    combined = pl.concat(
        [
            veterans,
            rookies,
        ],
        how="diagonal_relaxed",
    )

    combined = (
        combined
        .with_columns(
            pl.col(
                "base_projected_long_rushing_tds"
            )
            .fill_null(0),

            pl.col(
                "base_projected_long_receiving_tds"
            )
            .fill_null(0),

            pl.col("role_multiplier")
            .fill_null(1.00),

            pl.col("schedule_multiplier")
            .fill_null(1.00),
        )
        .with_columns(
            (
                pl.col(
                    "base_projected_long_rushing_tds"
                )
                * pl.col("role_multiplier")
            )
            .round(3)
            .alias(
                "projected_long_rushing_tds"
            ),

            (
                pl.col(
                    "base_projected_long_receiving_tds"
                )
                * pl.col("role_multiplier")
            )
            .round(3)
            .alias(
                "projected_long_receiving_tds"
            ),
        )
        .with_columns(
            (
                (
                    pl.col(
                        "projected_long_rushing_tds"
                    )
                    + pl.col(
                        "projected_long_receiving_tds"
                    )
                )
                * 2
                * pl.col("schedule_multiplier")
            )
            .round(2)
            .alias("projected_long_td_bonus")
        )
        .with_columns(
            (
                pl.col("schedule_adjusted_points")
                + pl.col("projected_long_td_bonus")
            )
            .round(2)
            .alias("final_projected_points")
        )
        .rename(
            {
                "rank": "pre_long_td_rank",
            }
        )
        .sort(
            "final_projected_points",
            descending=True,
        )
        .with_row_index(
            "rank",
            offset=1,
        )
        .with_columns(
            pl.col("rank").cast(pl.Int64),

            pl.col("pre_long_td_rank").cast(
                pl.Int64
            ),
        )
        .with_columns(
            (
                pl.col("pre_long_td_rank")
                - pl.col("rank")
            ).alias("long_td_rank_change")
        )
    )

    details = combined.select(
        [
            "player_type",
            "player_display_name",
            "team_2026",
            "base_projected_long_rushing_tds",
            "base_projected_long_receiving_tds",
            "projected_long_rushing_tds",
            "projected_long_receiving_tds",
            "projected_long_td_bonus",
        ]
    )

    final_rankings = combined.select(
        [
            "rank",
            "pre_long_td_rank",
            "long_td_rank_change",
            "player_type",
            "player_display_name",
            "team_2026",
            "roster_status",
            "depth_chart_rank",
            "role_multiplier",
            "schedule_rating",
            "schedule_multiplier",
            "projected_carries",
            "projected_rushing_yards",
            "projected_rushing_tds",
            "projected_receptions",
            "projected_receiving_yards",
            "projected_receiving_tds",
            "projected_custom_points",
            "schedule_adjusted_points",
            "projected_long_rushing_tds",
            "projected_long_receiving_tds",
            "projected_long_td_bonus",
            "final_projected_points",
        ]
    )

    details.write_csv(
        DETAILS_OUTPUT_FILE
    )

    final_rankings.write_csv(
        FINAL_OUTPUT_FILE
    )

    print(
        "\nFinal rankings with 40+ yard "
        "touchdown bonuses:\n"
    )

    print(final_rankings)

    return final_rankings


def main() -> None:
    pbp = load_play_by_play()

    (
        rushing_long_td_rate,
        receiving_long_td_rate,
    ) = calculate_league_long_td_rates(pbp)

    veteran_projections = (
        build_veteran_long_td_projections(pbp)
    )

    rookie_projections = (
        build_rookie_long_td_projections(
            rushing_long_td_rate,
            receiving_long_td_rate,
        )
    )

    apply_long_td_bonus(
        veteran_projections,
        rookie_projections,
    )

    print(
        "\nCreated:\n"
        f"{DETAILS_OUTPUT_FILE}\n"
        f"{FINAL_OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()