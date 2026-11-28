import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
import numpy as np
from data_loader import load_events, load_game_info, build_shots_dataframe
from xg_model import add_geometry_features, train_xgboost_xg
from match_simulation import simulate_match, most_likely_scoreline

print('Training xG model on historical data...')
events = load_events(); games = load_game_info(); shots = build_shots_dataframe(events)
xgb_pipe, _, metrics = train_xgboost_xg(shots)
geo = add_geometry_features(shots)
shots['xg'] = xgb_pipe.predict_proba(geo[['bodypart','situation','assist_method','distance','angle']])[:,1]
# align filtered geometry rows with original shot rows
shots = geo.copy()
shots['xg'] = xgb_pipe.predict_proba(shots[['bodypart','situation','assist_method','distance','angle']])[:,1]
team_match = shots.groupby(['id_odsp','event_team'])['xg'].sum().reset_index()
meta = games[['id_odsp','ht','at']]
home = meta.merge(team_match, left_on=['id_odsp','ht'], right_on=['id_odsp','event_team'], how='inner').rename(columns={'ht':'home_team','xg':'home_xg'}).drop(columns=['event_team'])
away = meta.merge(team_match, left_on=['id_odsp','at'], right_on=['id_odsp','event_team'], how='inner').rename(columns={'at':'away_team','xg':'away_xg'}).drop(columns=['event_team'])
historical = home[['id_odsp','home_team','home_xg']].merge(away[['id_odsp','away_team','away_xg']], on='id_odsp')
home_rates = historical.groupby('home_team')['home_xg'].mean()
away_rates = historical.groupby('away_team')['away_xg'].mean()
teams = sorted(set(home_rates.index).union(set(away_rates.index)))
print('\nTeams available in historical dataset (examples):', ', '.join(teams[:30]))
print('Total teams:',len(teams))
h = input('\nEnter home team exactly as listed: ').strip()
a = input('Enter away team exactly as listed: ').strip()
if h not in home_rates.index:
    print(f'No historical home-team data found for: {h}'); sys.exit(1)
if a not in away_rates.index:
    print(f'No historical away-team data found for: {a}'); sys.exit(1)
hxg = float(home_rates[h]); axg = float(away_rates[a])
result = simulate_match(hxg, axg)
score_matrix = result['score_matrix']; score = most_likely_scoreline(score_matrix)
print(f'\n=== {h} vs {a} ===')
print(f'Expected goals (historical venue averages): {h}: {hxg:.2f} | {a}: {axg:.2f}')
print(f'Home win: {result["p_home_win"]*100:.1f}%')
print(f'Draw:     {result["p_draw"]*100:.1f}%')
print(f'Away win: {result["p_away_win"]*100:.1f}%')
print(f'Most likely scoreline in truncated score grid: {score[0]} - {score[1]}')
print('\nNote: exploratory baseline. Averages are venue-specific but do not adjust for opponent strength, current form, squad news or injuries.')
