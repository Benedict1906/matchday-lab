"""Model Comparison tab for Matchday Lab.

Compares the full model with a simpler model on the SAME 2024/25 fixtures.
The simpler model's per-match probabilities are read from simple_replay.csv
(columns: home, away, Away win, Draw, Home win), in the same folder as app.py.
"""
import numpy as np
import pandas as pd
import streamlit as st


def _metrics(actual, probs, labels):
    """Accuracy, log loss and draw stats for one model. probs columns follow `labels`."""
    probs = np.asarray(probs, float)
    pick = np.array(labels)[probs.argmax(axis=1)]
    idx = pd.Series(actual).map({l: i for i, l in enumerate(labels)}).to_numpy()
    p_true = probs[np.arange(len(probs)), idx]
    actual = np.asarray(actual)
    return {
        'pick': pick,
        'correct': int((pick == actual).sum()),
        'n': len(actual),
        'log_loss': float(-np.log(np.clip(p_true, 1e-12, None)).mean()),
        'exp_draws': float(probs[:, labels.index('Draw')].sum()),
        'draws_hit': int(((pick == 'Draw') & (actual == 'Draw')).sum()),
        'draws': int((actual == 'Draw').sum()),
    }


def render_compare(r, labels, root):
    st.subheader('Is the extra complexity worth it?')
    st.write('For analysts: both models forecast the **same 2024/25 matches**. Compare accuracy, log loss and the matches where they disagree, then decide for yourself.')
    path = root / 'simple_replay.csv'
    if not path.exists():
        st.info('The simpler model\'s forecasts are not loaded yet. Add a file named **simple_replay.csv** next to app.py with one row per 2024/25 fixture and these columns: `home`, `away`, `Away win`, `Draw`, `Home win` (the three probabilities for each match).')
        return
    s = pd.read_csv(path, keep_default_na=False)
    need = ['home', 'away', *labels]
    if [c for c in need if c not in s.columns]:
        st.error('simple_replay.csv needs these columns: ' + ', '.join(need))
        return
    s[labels] = s[labels].apply(pd.to_numeric, errors='coerce')
    m = r[['date', 'home', 'away', 'actual', *labels]].merge(s[need], on=['home', 'away'], suffixes=('_full', '_simple'))
    m = m.dropna(subset=[l + '_simple' for l in labels])
    if len(m) != len(r):
        st.warning(f'Compared {len(m)} of {len(r)} fixtures; the rest had no matching row in simple_replay.csv.')
    if m.empty:
        return
    f = _metrics(m.actual, m[[l + '_full' for l in labels]], labels)
    p = _metrics(m.actual, m[[l + '_simple' for l in labels]], labels)
    rows = [
        ('Correct picks', f"{f['correct']} / {f['n']}", f"{p['correct']} / {p['n']}"),
        ('Accuracy', f"{f['correct']/f['n']:.1%}", f"{p['correct']/p['n']:.1%}"),
        ('Log loss (lower is better)', f"{f['log_loss']:.3f}", f"{p['log_loss']:.3f}"),
        ('Expected draws', f"{f['exp_draws']:.1f}", f"{p['exp_draws']:.1f}"),
        ('Draws identified', f"{f['draws_hit']} / {f['draws']}", f"{p['draws_hit']} / {p['draws']}"),
    ]
    st.table(pd.DataFrame(rows, columns=['Measure', 'Full model', 'Simpler model']).set_index('Measure'))
    d = f['correct'] - p['correct']
    dl = p['log_loss'] - f['log_loss']
    st.write(f"The full model got **{abs(d)} {'more' if d >= 0 else 'fewer'}** correct picks than the simpler model, and its log loss is **{abs(dl):.3f} {'lower (better)' if dl >= 0 else 'higher (worse)'}**.")
    st.caption('Over one season of 380 matches, a gap of a few picks can happen by chance, so judge the size of the gap, not just its sign. Log loss uses the whole probability, so it can separate models that tie on accuracy.')
    m['pick_full'], m['pick_simple'] = f['pick'], p['pick']
    m['Largest probability gap (points)'] = (100 * np.max(np.abs(m[[l + '_full' for l in labels]].to_numpy() - m[[l + '_simple' for l in labels]].to_numpy()), axis=1)).round(1)
    dis = m[m.pick_full != m.pick_simple]
    st.markdown(f'#### Matches where the two models disagree ({len(dis)})')
    if len(dis):
        out = pd.DataFrame({'Date': dis.date, 'Fixture': dis.home + ' vs ' + dis.away, 'Full model': dis.pick_full, 'Simpler model': dis.pick_simple, 'Actual': dis.actual,
                            'Who was right': np.where(dis.pick_full == dis.actual, 'Full', np.where(dis.pick_simple == dis.actual, 'Simpler', 'Neither'))})
        st.dataframe(out, hide_index=True, use_container_width=True)
    st.markdown('#### Where their probabilities differ most')
    top = m.sort_values('Largest probability gap (points)', ascending=False).head(10)
    st.dataframe(pd.DataFrame({'Date': top.date, 'Fixture': top.home + ' vs ' + top.away, 'Largest probability gap (points)': top['Largest probability gap (points)'],
                               'Full model pick': top.pick_full, 'Simpler model pick': top.pick_simple, 'Actual': top.actual}), hide_index=True, use_container_width=True)
    st.download_button('Download the comparison (CSV)', m.drop(columns=[]).to_csv(index=False), 'matchday_model_comparison.csv')
