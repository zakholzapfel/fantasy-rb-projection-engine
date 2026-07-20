# 2026 Fantasy Football RB Projection Engine

An interactive Python and Streamlit application that projects and ranks the top 30 NFL running backs under a custom fantasy-football scoring system.

## Live Dashboard

[Open the interactive dashboard](https://fantasy-rb-projection-engine.streamlit.app/)

## Project Overview

Most fantasy-football platforms rank players using standard scoring systems. My league uses additional scoring categories, including points for carries, rushing and receiving first downs, return yards, long plays, yardage milestones, and 40+ yard touchdowns.

I built this project to produce rankings specifically tailored to those scoring rules.

## Key Features

- Custom fantasy-football scoring engine
- Top-30 running-back rankings
- Individual rushing and receiving stat projections
- Historical model backtesting
- Programmatically tuned season weights
- Current roster and depth-chart adjustments
- Rookie projections based on historical draft capital
- Strength-of-schedule adjustments
- 40+ yard touchdown analysis using play-by-play data
- Interactive player, team, and schedule filters
- Downloadable projection results

## Modeling Process

The final model incorporates:

- 2023–2025 NFL player statistics
- Historical weights of 10%, 10%, and 80%, selected through backtesting
- 2026 roster information
- Current running-back depth-chart position
- Rookie production baselines grouped by draft tier
- 2026 opponents and historical RB points allowed
- Play-by-play data for 40+ yard touchdowns
- Custom league scoring rules

## Custom Scoring Categories

The model includes points for:

- Carries
- Rushing yards
- Rushing touchdowns
- Rushing first downs
- Receptions
- Receiving yards
- Receiving touchdowns
- Receiving first downs
- Return yards and touchdowns
- Two-point conversions
- Yardage bonuses
- 40+ yard plays
- 40+ yard touchdowns
- Fumbles lost

## Model Validation

The model was backtested by using earlier seasons to project a completed season and then comparing those projections with actual results.

Multiple historical weighting combinations were tested. The selected weighting gave:

- 10% weight to the oldest season
- 10% weight to the middle season
- 80% weight to the most recent season

The backtest also evaluated:

- Points-per-game error
- Full-season point error
- Rank error
- Largest individual projection misses

## Technologies Used

- Python
- Pandas
- Polars
- Streamlit
- Altair
- nflreadpy
- NFLverse data

## Project Files

```text
fantasy-rb-rankings-engine/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── top_30_rb_projections_2026_complete.csv
├── team_rb_schedule_strength_2026.csv
├── backtest_2025.py
├── tune_model_weights.py
├── project_2026_tuned.py
├── add_2026_rookies.py
├── apply_2026_schedule_strength.py
└── add_long_td_bonus.py
```

## Run the Dashboard Locally

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
python3 -m pip install -r requirements.txt
```

Run the dashboard:

```bash
python3 -m streamlit run app.py
```

## Limitations

These projections are estimates, not guarantees. Injuries, trades, coaching changes, training-camp performance, depth-chart movement, and other unexpected events can materially affect player workloads and production.

Schedule strength is based primarily on how defenses performed against running backs during the previous season. Defensive performance may change from year to year.

## Future Improvements

- Weekly in-season projection updates
- Injury-status integration
- Offensive-line performance metrics
- Vegas game-total and team-total adjustments
- Coaching and personnel-change variables
- User-editable scoring settings
- Expansion to quarterbacks, wide receivers, and tight ends

## Author

Zakery Holzapfel