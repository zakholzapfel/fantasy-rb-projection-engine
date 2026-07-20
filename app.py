from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


DATA_FILE = Path(
    "top_30_rb_projections_2026_complete.csv"
)

SCHEDULE_FILE = Path(
    "team_rb_schedule_strength_2026.csv"
)


st.set_page_config(
    page_title="2026 Fantasy RB Rankings",
    page_icon="🏈",
    layout="wide",
)


def classify_schedule(percentile: float) -> str:
    """
    Assign schedule labels relative to all NFL teams.

    A higher percentile means the team's running backs face
    defenses that were easier for RB scoring.
    """

    if percentile >= 0.80:
        return "Very Easy"

    if percentile >= 0.60:
        return "Easy"

    if percentile > 0.40:
        return "Average"

    if percentile > 0.20:
        return "Difficult"

    return "Very Difficult"


def format_number(
    value: object,
    decimals: int = 2,
    default: str = "Unknown",
) -> str:
    """Safely format a number as text for Streamlit tables."""

    if value is None or pd.isna(value):
        return default

    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return default


def format_text(
    value: object,
    default: str = "Unknown",
) -> str:
    """Safely format an object as text."""

    if value is None or pd.isna(value):
        return default

    return str(value)


@st.cache_data
def load_rankings() -> pd.DataFrame:
    """
    Load the final rankings and rebuild schedule-difficulty
    labels relative to every NFL team.
    """

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE}. "
            "Run add_long_td_bonus.py first."
        )

    rankings = pd.read_csv(DATA_FILE)

    required_columns = [
        "rank",
        "player_display_name",
        "team_2026",
        "depth_chart_rank",
        "projected_carries",
        "projected_rushing_yards",
        "projected_rushing_tds",
        "projected_receptions",
        "projected_receiving_yards",
        "projected_receiving_tds",
        "projected_long_td_bonus",
        "final_projected_points",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in rankings.columns
    ]

    if missing_columns:
        raise ValueError(
            "The final rankings file is missing these columns: "
            f"{missing_columns}"
        )

    numeric_columns = [
        "rank",
        "depth_chart_rank",
        "role_multiplier",
        "schedule_multiplier",
        "projected_carries",
        "projected_rushing_yards",
        "projected_rushing_tds",
        "projected_receptions",
        "projected_receiving_yards",
        "projected_receiving_tds",
        "projected_long_rushing_tds",
        "projected_long_receiving_tds",
        "projected_long_td_bonus",
        "projected_custom_points",
        "schedule_adjusted_points",
        "final_projected_points",
    ]

    for column in numeric_columns:
        if column in rankings.columns:
            rankings[column] = pd.to_numeric(
                rankings[column],
                errors="coerce",
            )

    if SCHEDULE_FILE.exists():
        schedule_data = pd.read_csv(SCHEDULE_FILE)

        if "team" not in schedule_data.columns:
            raise ValueError(
                f"{SCHEDULE_FILE} does not contain a team column."
            )

        if "schedule_multiplier" not in schedule_data.columns:
            raise ValueError(
                f"{SCHEDULE_FILE} does not contain a "
                "schedule_multiplier column."
            )

        schedule_data["schedule_multiplier"] = pd.to_numeric(
            schedule_data["schedule_multiplier"],
            errors="coerce",
        )

        if (
            "average_opponent_defense_index"
            in schedule_data.columns
        ):
            schedule_data[
                "average_opponent_defense_index"
            ] = pd.to_numeric(
                schedule_data[
                    "average_opponent_defense_index"
                ],
                errors="coerce",
            )

            schedule_data["schedule_strength_index"] = (
                schedule_data[
                    "average_opponent_defense_index"
                ]
            )

        else:
            schedule_data["schedule_strength_index"] = (
                schedule_data["schedule_multiplier"]
            )

        team_schedule = (
            schedule_data[
                [
                    "team",
                    "schedule_multiplier",
                    "schedule_strength_index",
                ]
            ]
            .dropna(subset=["team"])
            .drop_duplicates(
                subset=["team"],
                keep="last",
            )
            .rename(
                columns={
                    "team": "team_2026",
                }
            )
        )

    else:
        if "schedule_multiplier" not in rankings.columns:
            rankings["schedule_multiplier"] = 1.00

        team_schedule = (
            rankings[
                [
                    "team_2026",
                    "schedule_multiplier",
                ]
            ]
            .dropna(subset=["team_2026"])
            .drop_duplicates(
                subset=["team_2026"],
                keep="last",
            )
            .copy()
        )

        team_schedule["schedule_strength_index"] = (
            team_schedule["schedule_multiplier"]
        )

    team_schedule["schedule_multiplier"] = pd.to_numeric(
        team_schedule["schedule_multiplier"],
        errors="coerce",
    ).fillna(1.00)

    team_schedule["schedule_strength_index"] = pd.to_numeric(
        team_schedule["schedule_strength_index"],
        errors="coerce",
    ).fillna(1.00)

    # Rank schedules relative to every NFL team.
    team_schedule["schedule_percentile"] = (
        team_schedule["schedule_strength_index"]
        .rank(
            method="average",
            pct=True,
        )
    )

    team_schedule["schedule_rating"] = (
        team_schedule["schedule_percentile"]
        .apply(classify_schedule)
    )

    rankings = rankings.drop(
        columns=[
            "schedule_rating",
            "schedule_multiplier",
            "schedule_strength_index",
            "schedule_percentile",
        ],
        errors="ignore",
    )

    rankings = rankings.merge(
        team_schedule,
        on="team_2026",
        how="left",
    )

    rankings["schedule_multiplier"] = (
        rankings["schedule_multiplier"]
        .fillna(1.00)
    )

    rankings["schedule_strength_index"] = (
        rankings["schedule_strength_index"]
        .fillna(1.00)
    )

    rankings["schedule_rating"] = (
        rankings["schedule_rating"]
        .fillna("Average")
    )

    rankings = rankings.sort_values(
        "final_projected_points",
        ascending=False,
    ).reset_index(drop=True)

    rankings["rank"] = rankings.index + 1

    return rankings


try:
    rankings = load_rankings()

except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()


st.title("🏈 2026 Custom Fantasy RB Rankings")

st.write(
    "Running-back projections based on your custom league scoring, "
    "historical production, tuned season weights, 2026 rosters, "
    "depth charts, rookie modeling, schedule strength, and "
    "long-touchdown bonuses."
)


# -------------------------------------------------------------------
# Sidebar filters
# -------------------------------------------------------------------

st.sidebar.header("Ranking Filters")

top_n = st.sidebar.slider(
    "Number of running backs",
    min_value=5,
    max_value=len(rankings),
    value=min(30, len(rankings)),
    step=1,
)

available_teams = sorted(
    rankings["team_2026"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)

selected_teams = st.sidebar.multiselect(
    "Teams",
    options=available_teams,
    default=available_teams,
)

schedule_order = [
    "Very Easy",
    "Easy",
    "Average",
    "Difficult",
    "Very Difficult",
]

schedule_values = (
    rankings["schedule_rating"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)

available_schedule_ratings = [
    rating
    for rating in schedule_order
    if rating in schedule_values
]

selected_schedule_ratings = st.sidebar.multiselect(
    "Schedule difficulty",
    options=available_schedule_ratings,
    default=available_schedule_ratings,
)

search_name = st.sidebar.text_input(
    "Search player name"
).strip()


filtered = rankings.copy()

if selected_teams:
    filtered = filtered[
        filtered["team_2026"].isin(
            selected_teams
        )
    ]
else:
    filtered = filtered.iloc[0:0]

if selected_schedule_ratings:
    filtered = filtered[
        filtered["schedule_rating"].isin(
            selected_schedule_ratings
        )
    ]
else:
    filtered = filtered.iloc[0:0]

if search_name:
    filtered = filtered[
        filtered["player_display_name"]
        .astype(str)
        .str.contains(
            search_name,
            case=False,
            na=False,
        )
    ]

filtered = (
    filtered
    .sort_values(
        "final_projected_points",
        ascending=False,
    )
    .head(top_n)
    .copy()
)


if filtered.empty:
    st.warning(
        "No players match the selected filters."
    )
    st.stop()


# -------------------------------------------------------------------
# Summary metrics
# -------------------------------------------------------------------

average_points = (
    filtered["final_projected_points"].mean()
)

highest_scoring_player = filtered.iloc[0]

teams_represented = (
    filtered["team_2026"]
    .dropna()
    .nunique()
)

metric_one, metric_two, metric_three, metric_four = (
    st.columns(4)
)

with metric_one:
    st.metric(
        "Displayed players",
        len(filtered),
    )

with metric_two:
    st.metric(
        "Highest projection",
        (
            f"{highest_scoring_player['final_projected_points']:.2f}"
        ),
    )

with metric_three:
    st.metric(
        "Average projection",
        f"{average_points:.2f}",
    )

with metric_four:
    st.metric(
        "Teams represented",
        teams_represented,
    )


# -------------------------------------------------------------------
# Main rankings table
# -------------------------------------------------------------------

st.subheader("Draft Rankings")

display_table = filtered[
    [
        "rank",
        "player_display_name",
        "team_2026",
        "depth_chart_rank",
        "schedule_rating",
        "schedule_strength_index",
        "projected_carries",
        "projected_rushing_yards",
        "projected_rushing_tds",
        "projected_receptions",
        "projected_receiving_yards",
        "projected_receiving_tds",
        "projected_long_td_bonus",
        "final_projected_points",
    ]
].copy()

display_table = display_table.rename(
    columns={
        "rank": "Rank",
        "player_display_name": "Player",
        "team_2026": "Team",
        "depth_chart_rank": "Depth Rank",
        "schedule_rating": "Schedule",
        "schedule_strength_index": "SOS Index",
        "projected_carries": "Carries",
        "projected_rushing_yards": "Rush Yards",
        "projected_rushing_tds": "Rush TDs",
        "projected_receptions": "Receptions",
        "projected_receiving_yards": "Rec Yards",
        "projected_receiving_tds": "Rec TDs",
        "projected_long_td_bonus": "Long-TD Bonus",
        "final_projected_points": "Projected Points",
    }
)

st.dataframe(
    display_table,
    hide_index=True,
    width="stretch",
    column_config={
        "Rank": st.column_config.NumberColumn(
            format="%d",
        ),
        "Depth Rank": st.column_config.NumberColumn(
            format="%d",
        ),
        "SOS Index": st.column_config.NumberColumn(
            format="%.3f",
            help=(
                "Above 1.000 indicates an easier projected "
                "schedule for running backs. Below 1.000 "
                "indicates a more difficult schedule."
            ),
        ),
        "Carries": st.column_config.NumberColumn(
            format="%.1f",
        ),
        "Rush Yards": st.column_config.NumberColumn(
            format="%.1f",
        ),
        "Rush TDs": st.column_config.NumberColumn(
            format="%.2f",
        ),
        "Receptions": st.column_config.NumberColumn(
            format="%.1f",
        ),
        "Rec Yards": st.column_config.NumberColumn(
            format="%.1f",
        ),
        "Rec TDs": st.column_config.NumberColumn(
            format="%.2f",
        ),
        "Long-TD Bonus": st.column_config.NumberColumn(
            format="%.2f",
        ),
        "Projected Points": st.column_config.NumberColumn(
            format="%.2f",
        ),
    },
)


# -------------------------------------------------------------------
# Projection chart — ranked best to worst
# -------------------------------------------------------------------

st.subheader("Projected Fantasy Points")

chart_data = (
    filtered[
        [
            "rank",
            "player_display_name",
            "team_2026",
            "final_projected_points",
        ]
    ]
    .sort_values(
        "final_projected_points",
        ascending=False,
    )
    .copy()
)

chart_data["player_label"] = (
    chart_data["rank"]
    .astype(int)
    .astype(str)
    + ". "
    + chart_data["player_display_name"]
)

projection_chart = (
    alt.Chart(chart_data)
    .mark_bar()
    .encode(
        x=alt.X(
            "final_projected_points:Q",
            title="Projected fantasy points",
        ),
        y=alt.Y(
            "player_label:N",
            title=None,
            sort=alt.SortField(
                field="final_projected_points",
                order="descending",
            ),
        ),
        tooltip=[
            alt.Tooltip(
                "rank:Q",
                title="Rank",
                format=".0f",
            ),
            alt.Tooltip(
                "player_display_name:N",
                title="Player",
            ),
            alt.Tooltip(
                "team_2026:N",
                title="Team",
            ),
            alt.Tooltip(
                "final_projected_points:Q",
                title="Projected points",
                format=".2f",
            ),
        ],
    )
    .properties(
        height=max(
            450,
            len(chart_data) * 28,
        )
    )
)

st.altair_chart(
    projection_chart,
    width="stretch",
)


# -------------------------------------------------------------------
# Individual player details
# -------------------------------------------------------------------

st.subheader("Player Detail")

player_options = (
    filtered
    .sort_values(
        "final_projected_points",
        ascending=False,
    )["player_display_name"]
    .tolist()
)

selected_player = st.selectbox(
    "Choose a running back",
    options=player_options,
)

player = filtered[
    filtered["player_display_name"]
    == selected_player
].iloc[0]


detail_one, detail_two, detail_three, detail_four = (
    st.columns(4)
)

with detail_one:
    st.metric(
        "Final rank",
        int(player["rank"]),
    )

with detail_two:
    st.metric(
        "Projected points",
        f"{player['final_projected_points']:.2f}",
    )

with detail_three:
    depth_rank = player["depth_chart_rank"]

    if pd.isna(depth_rank):
        depth_rank_display = "Unknown"
    else:
        depth_rank_display = (
            f"RB{int(depth_rank)}"
        )

    st.metric(
        "Depth-chart role",
        depth_rank_display,
    )

with detail_four:
    st.metric(
        "Schedule",
        format_text(
            player["schedule_rating"]
        ),
    )


left_column, right_column = st.columns(2)

with left_column:
    st.markdown("#### Projected rushing")

    rushing_details = pd.DataFrame(
        {
            "Statistic": [
                "Carries",
                "Rushing yards",
                "Rushing touchdowns",
                "Projected long rushing TDs",
            ],
            "Projection": [
                player["projected_carries"],
                player["projected_rushing_yards"],
                player["projected_rushing_tds"],
                player.get(
                    "projected_long_rushing_tds",
                    0,
                ),
            ],
        }
    )

    st.dataframe(
        rushing_details,
        hide_index=True,
        width="stretch",
    )

with right_column:
    st.markdown("#### Projected receiving")

    receiving_details = pd.DataFrame(
        {
            "Statistic": [
                "Receptions",
                "Receiving yards",
                "Receiving touchdowns",
                "Projected long receiving TDs",
            ],
            "Projection": [
                player["projected_receptions"],
                player["projected_receiving_yards"],
                player["projected_receiving_tds"],
                player.get(
                    "projected_long_receiving_tds",
                    0,
                ),
            ],
        }
    )

    st.dataframe(
        receiving_details,
        hide_index=True,
        width="stretch",
    )


# -------------------------------------------------------------------
# Projection adjustments
# -------------------------------------------------------------------

st.markdown("#### Projection adjustments")

roster_status = format_text(
    player.get(
        "roster_status",
        "Unknown",
    )
)

schedule_rating = format_text(
    player.get(
        "schedule_rating",
        "Average",
    )
)

adjustment_details = pd.DataFrame(
    {
        "Adjustment": [
            "Roster status",
            "Depth-chart multiplier",
            "Schedule difficulty",
            "Schedule index",
            "Schedule multiplier",
            "Schedule-adjusted points",
            "Long-touchdown bonus",
            "Final projected points",
        ],
        "Value": [
            roster_status,
            format_number(
                player.get(
                    "role_multiplier",
                    1.00,
                ),
                decimals=3,
            ),
            schedule_rating,
            format_number(
                player.get(
                    "schedule_strength_index",
                    1.00,
                ),
                decimals=3,
            ),
            format_number(
                player.get(
                    "schedule_multiplier",
                    1.00,
                ),
                decimals=3,
            ),
            format_number(
                player.get(
                    "schedule_adjusted_points",
                    player[
                        "final_projected_points"
                    ],
                ),
                decimals=2,
            ),
            format_number(
                player[
                    "projected_long_td_bonus"
                ],
                decimals=2,
            ),
            format_number(
                player[
                    "final_projected_points"
                ],
                decimals=2,
            ),
        ],
    }
)

adjustment_details["Value"] = (
    adjustment_details["Value"].astype(str)
)

st.dataframe(
    adjustment_details,
    hide_index=True,
    width="stretch",
)


# -------------------------------------------------------------------
# Download button
# -------------------------------------------------------------------

st.subheader("Download Rankings")

download_csv = display_table.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download filtered rankings as CSV",
    data=download_csv,
    file_name=(
        "custom_2026_fantasy_rb_rankings.csv"
    ),
    mime="text/csv",
)


# -------------------------------------------------------------------
# Methodology
# -------------------------------------------------------------------

with st.expander(
    "How these rankings were created"
):
    st.write(
        """
        These projections use:

        - Your league's custom scoring settings
        - 2023–2025 NFL player statistics
        - Tuned historical weights of 10%, 10%, and 80%
        - 2026 roster information
        - Current running-back depth-chart position
        - Historical rookie results grouped by draft capital
        - 2026 strength of schedule
        - 40+ yard rushing and receiving touchdown bonuses

        Schedule difficulty is assigned relative to all NFL teams.
        The easiest 20% are labeled Very Easy, followed by Easy,
        Average, Difficult, and Very Difficult.

        A schedule index above 1.000 indicates that the running back
        is projected to face easier-than-average defenses. An index
        below 1.000 indicates a more difficult schedule.

        These are model estimates, not guarantees. Injuries, trades,
        coaching changes, and training-camp developments can affect
        the results.
        """
    )