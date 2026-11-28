import warnings
warnings.filterwarnings('ignore')
import streamlit as st
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from data_loader import load_events, load_game_info, build_shots_dataframe
from xg_model import add_geometry_features, train_xgboost_xg
from match_simulation import simulate_match, most_likely_scoreline

st.set_page_config(page_title='Football Match Predictor', page_icon='⚽', layout='centered')
st.title('⚽ Football Match Predictor')
st.caption('Historical xG baseline — not live team news or a betting forecast.')

@st.cache_data(show_spinner='Loading match data…')
def get_data():
    raw_dir = ROOT / 'data' / 'raw'
    events_path = raw_dir / 'events.csv' if (raw_dir / 'events.csv').exists() else raw_dir / 'events.csv.gz'
    games_path = raw_dir / 'ginf.csv' if (raw_dir / 'ginf.csv').exists() else raw_dir / 'ginf.csv.gz'
    events = pd.read_csv(events_path, low_memory=False); games = pd.read_csv(games_path); shots = build_shots_dataframe(events)
    geo = add_geometry_features(shots)
    pipe, _, metrics = train_xgboost_xg(geo)
    geo = geo.copy()
    geo['xg'] = pipe.predict_proba(geo[['bodypart','situation','assist_method','distance','angle']])[:, 1]
    team_match = geo.groupby(['id_odsp','event_team'])['xg'].sum().reset_index()
    meta = games[['id_odsp','ht','at']]
    home = meta.merge(team_match, left_on=['id_odsp','ht'], right_on=['id_odsp','event_team'], how='inner').rename(columns={'ht':'home_team','xg':'home_xg'}).drop(columns=['event_team'])
    away = meta.merge(team_match, left_on=['id_odsp','at'], right_on=['id_odsp','event_team'], how='inner').rename(columns={'at':'away_team','xg':'away_xg'}).drop(columns=['event_team'])
    hist = home[['id_odsp','home_team','home_xg']].merge(away[['id_odsp','away_team','away_xg']], on='id_odsp')
    return hist.groupby('home_team')['home_xg'].mean(), hist.groupby('away_team')['away_xg'].mean()

try:
    home_rates, away_rates = get_data()
except Exception as e:
    st.error(f'Could not load/train the model: {e}')
    st.info('Check that data/raw/events.csv and data/raw/ginf.csv are present and your requirements are installed.')
    st.stop()

home_options = sorted(home_rates.index.tolist())
away_options = sorted(away_rates.index.tolist())
col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox('Home team', home_options, index=0)
with col2:
    away_team = st.selectbox('Away team', away_options, index=min(1, len(away_options)-1))

if st.button('Predict match', type='primary', use_container_width=True):
    hxg, axg = float(home_rates[home_team]), float(away_rates[away_team])
    result = simulate_match(hxg, axg)
    score = most_likely_scoreline(result['score_matrix'])
    st.divider()
    st.subheader(f'{home_team} vs {away_team}')
    c1, c2 = st.columns(2)
    c1.metric(f'{home_team} expected goals', f'{hxg:.2f}')
    c2.metric(f'{away_team} expected goals', f'{axg:.2f}')
    st.markdown('### Match outcome probabilities')
    probs = pd.DataFrame({'Outcome':['Home win','Draw','Away win'], 'Probability':[result['p_home_win'], result['p_draw'], result['p_away_win']]})
    st.bar_chart(probs.set_index('Outcome'))
    c1,c2,c3 = st.columns(3)
    c1.metric('Home win', f'{result["p_home_win"]*100:.1f}%')
    c2.metric('Draw', f'{result["p_draw"]*100:.1f}%')
    c3.metric('Away win', f'{result["p_away_win"]*100:.1f}%')
    st.success(f'Most likely scoreline: {score[0]} – {score[1]}')
    st.caption('Estimate is based on historical venue-specific averages. It does not adjust for opponent strength, current form, lineups, injuries or live data.')

st.divider()
st.caption('Prototype powered by the project’s xG model and Poisson match simulator.')
