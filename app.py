from __future__ import annotations
from pathlib import Path
import math
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analytics import ROOT, read_snapshots, summarize, community_counts, od_with_labels
from auth import authenticate, authorized, ROLE_LABELS, PERMISSIONS
st.set_page_config(page_title='NYC TLC | Business Analytics', layout='wide', initial_sidebar_state='expanded')

def cache_data_compat(*args, **kwargs):
    cache = getattr(st, 'cache_data', None) or getattr(st, 'experimental_memo', None)
    if cache is not None:
        return cache(*args, **kwargs)
    options = {k: v for k, v in kwargs.items() if k in {'ttl', 'show_spinner'}}
    return st.cache(*args, allow_output_mutation=True, **options)

def cache_resource_compat(*args, **kwargs):
    cache = getattr(st, 'cache_resource', None) or getattr(st, 'experimental_singleton', None)
    if cache is not None:
        return cache(*args, **kwargs)
    options = {k: v for k, v in kwargs.items() if k in {'ttl', 'show_spinner'}}
    return st.cache(*args, allow_output_mutation=True, **options)

def rerun_compat():
    rerun = getattr(st, 'rerun', None) or getattr(st, 'experimental_rerun', None)
    if rerun is None:
        raise RuntimeError('Streamlit terlalu lama. Instal ulang menggunakan requirements.txt.')
    rerun()

def dataframe_compat(data, **kwargs):
    try:
        return st.dataframe(data, **kwargs)
    except TypeError as exc:
        if 'hide_index' not in str(exc):
            raise
        kwargs.pop('hide_index', None)
        return st.dataframe(data, **kwargs)

def divider_compat(sidebar=False):
    target = st.sidebar if sidebar else st
    divider = getattr(target, 'divider', None)
    if divider is not None:
        return divider()
    return target.write('')
PAGE_ROLES = {'Ringkasan Eksekutif': 'overview', 'Machine Learning': 'ml', 'Graph Analytics': 'graph'}

def read_users() -> dict:
    try:
        users = st.secrets.get('users', {})
        return {str(k).lower(): dict(v) for k, v in users.items()}
    except (FileNotFoundError, KeyError, AttributeError):
        return {}

def login_view(users: dict):
    left, center, right = st.columns([1, 1.7, 1])
    with center:
        st.title('NYC TLC Business Analytics')
        if not users:
            st.error('Akun dashboard belum dikonfigurasi.')
            st.code('python scripts/create_secrets.py', language='bash')
            st.info('Jalankan perintah di komputer lokal. Salin isi .streamlit/secrets.toml ke Advanced settings → Secrets ketika membuat aplikasi di Streamlit Cloud. Jangan upload file rahasia itu ke GitHub.')
            st.stop()
        attempts = st.session_state.setdefault('login_attempts', 0)
        if attempts >= 5:
            st.error('Terlalu banyak percobaan gagal dalam sesi ini. Mulai ulang sesi browser.')
            st.stop()
        with st.form('login'):
            username = st.text_input('Username').strip().lower()
            password = st.text_input('Password', type='password')
            submitted = st.form_submit_button('Masuk')
        if submitted:
            valid_user = authenticate(users, username, password)
            if valid_user:
                st.session_state['auth_user'] = valid_user
                st.session_state['login_attempts'] = 0
                rerun_compat()
            st.session_state['login_attempts'] = attempts + 1
            st.error('Akun atau password tidak valid / akun tidak aktif.')
    st.stop()

def access_guard(user: dict, users: dict):
    record = users.get(user.get('username'))
    if not record or not record.get('active', True) or record.get('role') != user.get('role') or (user.get('role') not in ROLE_LABELS):
        st.session_state.pop('auth_user', None)
        st.warning('Sesi tidak valid. Silakan login ulang.')
        st.stop()

def as_int(number: float) -> str:
    return f'{int(number):,}'.replace(',', '.')

def fmt_decimal(number: float, decimals: int=2) -> str:
    return f'{float(number):,.{decimals}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')

def plot_chart(fig, key: str, height: int | None=None):
    if height is not None:
        fig.update_layout(height=height)
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=8, r=8, t=40, b=10), font=dict(size=12))
    try:
        st.plotly_chart(fig, use_container_width=True, key=key)
    except TypeError as exc:
        if 'key' not in str(exc):
            raise
        st.plotly_chart(fig, use_container_width=True)

def page_title(title: str, subtitle: str = ""):
    st.title(title)

def overview(data: dict):
    s = summarize(data)
    page_title('Executive Overview')
    a, b, c, d = st.columns(4)
    a.metric('Zona dalam graf', as_int(s['zones']))
    b.metric('Bobot perjalanan graf', as_int(s['trips_graph']))
    c.metric('Komunitas Neo4j', as_int(s['community_count']))
    d.metric('MAE terbaik ML', fmt_decimal(s['best_mae']) + ' menit')
    left, right = st.columns(2)
    with left:
        st.subheader('Model dengan kesalahan prediksi terendah')
        ml = data['ml'].copy()
        fig = px.bar(ml.sort_values('mae_minutes', ascending=False), x='mae_minutes', y='model', orientation='h', text='mae_minutes', color='model', labels={'mae_minutes': 'MAE (menit)', 'model': 'Algoritma'})
        fig.update_traces(texttemplate='%{text:.2f}', textposition='outside', cliponaxis=False)
        fig.update_layout(showlegend=False)
        plot_chart(fig, 'overview-ml', 340)
    with right:
        st.subheader('Lima pasangan zona dengan volume tertinggi')
        od = od_with_labels(data['od']).nlargest(5, 'trip_count')
        fig = px.bar(od.sort_values('trip_count'), x='trip_count', y='corridor', orientation='h', text='trip_count', labels={'trip_count': 'Perjalanan', 'corridor': 'Zona asal → tujuan'})
        fig.update_layout(yaxis=dict(automargin=True))
        plot_chart(fig, 'overview-od', 340)
    st.subheader('Tiga temuan prioritas bagi manajemen')
    c1, c2, c3 = st.columns(3)
    with c1:
        st.success('ML: Estimasi waktu')
        st.write(f"Random Forest Scikit-learn mencapai MAE {fmt_decimal(s['best_mae'])} menit, turun {fmt_decimal(s['mae_reduction_pct'], 1)}% dibanding Linear Regression.")
    with c2:
        st.info('Graph: Koridor prioritas')
        st.write(f"{s['top_od_origin']} → {s['top_od_dest']} mencatat {as_int(s['top_od_trips'])} perjalanan pada hasil Neo4j.")
    with c3:
        st.warning('Graph: Arus bandara')
        st.write(f"{s['worst_flow_zone']} memiliki net flow {as_int(s['worst_flow'])}, yang perlu ditinjau menurut jam dan status armada.")

def ml_page(data: dict, role: str):
    page_title('Machine Learning Analytics')
    ml = data['ml'].copy()
    baseline = float(ml.loc[ml.model.str.contains('Linear Regression'), 'mae_minutes'].iloc[0])
    rf = float(ml.loc[ml.model == 'Random Forest (Scikit-learn)', 'mae_minutes'].iloc[0])
    rfm = ml.loc[ml.model == 'Random Forest (Scikit-learn)'].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric('MAE Linear Regression', fmt_decimal(baseline) + ' menit')
    c2.metric('MAE Random Forest', fmt_decimal(rf) + ' menit', delta=f'-{fmt_decimal((baseline - rf) / baseline * 100, 1)}%')
    c3.metric('R² Random Forest', fmt_decimal(rfm.r2, 4), help='Bukan accuracy 76,60%')
    left, right = st.columns(2)
    with left:
        st.subheader('Perbandingan performa')
        fig = px.bar(ml, x='model', y=['mae_minutes', 'rmse_minutes'], barmode='group', labels={'value': 'Menit', 'model': 'Model', 'variable': 'Metrik'})
        fig.update_xaxes(tickangle=-15)
        plot_chart(fig, 'ml-metrics', 410)
        dataframe_compat(ml.rename(columns={'model': 'Model', 'mae_minutes': 'MAE (menit)', 'rmse_minutes': 'RMSE (menit)', 'r2': 'R²'}), use_container_width=True, hide_index=True)
    with right:
        st.subheader('Feature importance model Spark')
        f = data['features'].sort_values('importance', ascending=True)
        fig = px.bar(f, x='importance', y='feature', orientation='h', labels={'importance': 'Importance (relatif)', 'feature': 'Fitur'})
        plot_chart(fig, 'ml-features', 410)
    st.subheader('Di segmen mana prediksi paling sulit?')
    left, right = st.columns(2)
    with left:
        t = data['time_segments'].copy()
        fig = px.bar(t, x='segment', y='mae_minutes', text='mae_minutes', labels={'segment': 'Waktu', 'mae_minutes': 'MAE (menit)'})
        fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')
        plot_chart(fig, 'ml-time', 300)
    with right:
        d = data['distance_segments'].copy()
        fig = px.bar(d, x='distance_segment', y='mae_minutes', text='mae_minutes', labels={'distance_segment': 'Jarak', 'mae_minutes': 'MAE (menit)'})
        fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')
        plot_chart(fig, 'ml-distance', 300)
    st.info('Interpretasi bisnis: Random Forest merupakan kandidat estimasi durasi yang lebih akurat daripada baseline. Perjalanan panjang perlu evaluasi khusus (MAE sekitar 10,11 menit). Untuk ETA sebelum perjalanan, ganti jarak aktual dengan estimasi jarak rute dan jangan memakai fitur yang belum diketahui, seperti payment type.')
    with st.expander(' Opsional: Latih ulang model & simulasi ETA historis (hanya data lokal)'):
        local_file = find_local_parquet()
        if not local_file:
            st.info('Fitur pelatihan sampel tidak tersedia pada versi cloud karena file Parquet besar tidak ikut disertakan. Jalankan secara lokal dengan file di data/private/. Dashboard cloud tetap menampilkan semua hasil ML dari notebook.')
        elif not authorized(role, 'export'):
            st.info('Akun ini hanya diizinkan membaca hasil model, bukan melatih ulang.')
        else:
            sample = st.select_slider('Jumlah baris sampel', options=[20000, 40000, 60000, 80000, 100000], value=20000)
            if st.button('Latih Random Forest pada sampel', type='primary'):
                with st.spinner('Melatih model hanya pada sampel valid, bukan seluruh Parquet...'):
                    try:
                        local_training = train_local_cached(str(local_file), local_file.stat().st_mtime, int(sample))
                        st.session_state['local_trained_size'] = int(sample)
                        st.success('Model sampel telah dilatih.')
                    except Exception as exc:
                        st.error(f'Pelatihan gagal: {exc}')
            trained_size = st.session_state.get('local_trained_size')
            if trained_size:
                try:
                    result = train_local_cached(str(local_file), local_file.stat().st_mtime, int(trained_size))
                    c1, c2, c3 = st.columns(3)
                    c1.metric('MAE sampel', fmt_decimal(result['mae']) + ' menit')
                    c2.metric('RMSE sampel', fmt_decimal(result['rmse']) + ' menit')
                    c3.metric('R² sampel', fmt_decimal(result['r2'], 4))
                    zones = data['zones'].sort_values('zone_name')
                    options = list(zones['zone_id'].astype(int))
                    names = dict(zip(zones.zone_id.astype(int), zones.zone_name))
                    with st.form('trip-prediction-form'):
                        f1, f2, f3 = st.columns(3)
                        with f1:
                            km = st.number_input('Estimasi jarak (mil)', min_value=0.1, max_value=100.0, value=3.0, step=0.1)
                            passengers = st.number_input('Penumpang', min_value=0, max_value=8, value=1)
                            hour = st.slider('Jam pickup', 0, 23, 9)
                        with f2:
                            days = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
                            day = st.selectbox('Hari pickup', range(7), format_func=lambda x: days[x])
                            origin = st.selectbox('Zona pickup', options, format_func=lambda x: f'{names.get(x)} ({x})')
                        with f3:
                            dest = st.selectbox('Zona drop-off', options, format_func=lambda x: f'{names.get(x)} ({x})', index=min(1, len(options) - 1))
                            payment = st.selectbox('Payment type historis', [1, 2, 3, 4, 5, 6])
                        go = st.form_submit_button('Estimasi durasi')
                    if go:
                        row = pd.DataFrame([{'trip_distance': float(km), 'passenger_count': int(passengers), 'pickup_hour': int(hour), 'day_of_week': int(day), 'is_weekend': int(day >= 5), 'is_night': int(hour in [22, 23, 0, 1, 2, 3, 4, 5]), 'is_rush_hour': int(day < 5 and hour in [7, 8, 9, 16, 17, 18]), 'PULocationID': int(origin), 'DOLocationID': int(dest), 'payment_type': int(payment)}])
                        predicted = float(result['model'].predict(row)[0])
                        st.success(f'Estimasi durasi menurut model sampel: {fmt_decimal(predicted)} menit')
                    st.warning('Hanya simulasi berdasarkan data historis, bukan ETA real-time. Fitur metode pembayaran mungkin belum diketahui pada saat pemesanan.')
                except Exception as exc:
                    st.error(f'Model sampel tidak dapat digunakan: {exc}')

def graph_interactive(od: pd.DataFrame):
    import networkx as nx
    graph = nx.DiGraph()
    for row in od.itertuples(index=False):
        graph.add_edge(int(row.source_id), int(row.target_id), weight=int(row.trip_count))
    if not len(graph):
        return
    pos = nx.spring_layout(graph, seed=19, weight='weight')
    edge_x, edge_y = ([], [])
    annotations = []
    for u, v, meta in graph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
        if u != v:
            annotations.append(dict(ax=x0, ay=y0, x=x0 + 0.72 * (x1 - x0), y=y0 + 0.72 * (y1 - y0), xref='x', yref='y', axref='x', ayref='y', showarrow=True, arrowhead=2, arrowsize=0.75, arrowwidth=1.1, arrowcolor='#A9B9D7'))
    labels = dict(zip(od.source_id, od.source_zone))
    labels.update(dict(zip(od.target_id, od.target_zone)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(color='#647DA8', width=1.8), hoverinfo='none', showlegend=False))
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in graph.nodes], y=[pos[n][1] for n in graph.nodes], mode='markers+text', text=[str(n) for n in graph.nodes], textposition='top center', hovertext=[f'{labels.get(n, n)} (ID {n})' for n in graph.nodes], hoverinfo='text', marker=dict(size=24, color='#90AAF8', line=dict(color='white', width=1.5)), showlegend=False))
    fig.update_layout(annotations=annotations, xaxis=dict(visible=False), yaxis=dict(visible=False), title='Subgraf 10 pasangan OD teratas (bukan graf penuh)')
    plot_chart(fig, 'graph-network', 450)

def graph_page(data: dict):
    zones = data['zones']
    od = od_with_labels(data['od'])
    page_title('Graph Analytics – Neo4j')
    a, b, c, d = st.columns(4)
    a.metric('Zona', as_int(len(zones)))
    b.metric('Total bobot trip', as_int(zones['inbound'].sum()))
    c.metric('Komunitas', as_int(zones['community_id'].nunique()))
    d.metric('Top PageRank', fmt_decimal(zones['pagerank'].max(), 6))
    left, right = st.columns(2)
    with left:
        st.subheader('Koridor Origin–Destination terbesar')
        top = od.head(10).sort_values('trip_count')
        fig = px.bar(top, x='trip_count', y='corridor', orientation='h', text='trip_count', hover_data=['avg_duration_minutes', 'avg_distance', 'avg_fare'], labels={'trip_count': 'Perjalanan', 'corridor': 'Zona pickup → drop-off'})
        fig.update_layout(yaxis=dict(automargin=True))
        plot_chart(fig, 'graph-topod', 485)
    with right:
        st.subheader('Zona pickup dan drop-off dominan')
        zone_view = zones.nlargest(8, 'inbound')[['zone_name', 'inbound', 'outbound']]
        fig = px.bar(zone_view, x='zone_name', y=['inbound', 'outbound'], barmode='group', labels={'zone_name': 'Zona', 'value': 'Jumlah perjalanan'})
        fig.update_xaxes(tickangle=-30)
        plot_chart(fig, 'graph-flows', 485)
    st.subheader('Net Flow – indikator selisih arus historis')
    z = zones.nsmallest(8, 'net_flow')
    z2 = zones.nlargest(8, 'net_flow')
    view = pd.concat([z, z2]).drop_duplicates('zone_id').sort_values('net_flow')
    fig = px.bar(view, x='net_flow', y='zone_name', orientation='h', color='net_flow', color_continuous_scale='RdBu', color_continuous_midpoint=0, labels={'net_flow': 'Net flow', 'zone_name': 'Taxi zone'})
    fig.update_layout(coloraxis_showscale=False)
    plot_chart(fig, 'graph-netflow', 475)
    st.warning('JFK −111.482 adalah selisih perjalanan masuk dan keluar, bukan kekurangan 111.482 unit kendaraan. Analisis kebutuhan armada memerlukan data kendaraan kosong, GPS, status ketersediaan dan antrean pickup.')
    left, right = st.columns(2)
    with left:
        st.subheader('Sentralitas PageRank')
        pr = zones.nlargest(12, 'pagerank').sort_values('pagerank')
        fig = px.bar(pr, x='pagerank', y='zone_name', orientation='h', labels={'pagerank': 'PageRank', 'zone_name': 'Taxi zone'})
        plot_chart(fig, 'graph-pr', 400)
    with right:
        st.subheader('Komunitas dari Neo4j')
        co = community_counts(zones)
        fig = px.pie(co, names='community_id', values='zones', hole=0.5, title='Keanggotaan komunitas')
        plot_chart(fig, 'graph-comm', 400)
        dataframe_compat(co, use_container_width=True, hide_index=True)
    tab1, tab2, tab3 = st.tabs(['Subgraf OD', 'Visualisasi Neo4j', 'Tabel zona'])
    with tab1:
        graph_interactive(data['od'])
    with tab2:
        st.image(str(ROOT / 'assets' / 'neo4j_od.png'), caption='Visualisasi Neo4j asli: hubungan OD terpadat', use_column_width=True)
        st.image(str(ROOT / 'assets' / 'neo4j_community.png'), caption='Visualisasi Neo4j asli: subgraf komunitas', use_column_width=True)
        st.image(str(ROOT / 'assets' / 'neo4j_jfk.png'), caption='Visualisasi Neo4j asli: 15 hubungan keluar JFK', use_column_width=True)
    with tab3:
        dataframe_compat(zones.sort_values('pagerank', ascending=False), use_container_width=True, hide_index=True)

def business_card(number: int, question: str, evidence: str, decision: str, limit: str):
    with st.container():
        st.subheader(f'Insight {number} — {question}')
        st.write(f'Bukti hasil penelitian: {evidence}')
        st.write(f'Implikasi keputusan bisnis: {decision}')

def insights_page(data: dict):
    s = summarize(data)
    page_title('Business Insights & Decisions')
    focus = st.selectbox('Fokus manajemen', ['Semua insight', 'Estimasi ETA', 'Operasional zona', 'Bandara & mobilitas'])
    if focus in ('Semua insight', 'Estimasi ETA'):
        business_card(1, 'Model mana yang layak dikembangkan untuk estimasi waktu?', f"Random Forest Scikit-learn MAE {fmt_decimal(s['best_mae'])} menit; lebih rendah {fmt_decimal(s['mae_reduction_pct'], 1)}% dari Linear Regression.", 'Uji Random Forest sebagai kandidat komponen ETA; pantau MAE per zona, per jam, dan per kategori jarak.', 'Belum real-time. Pembagian uji acak dan fitur jarak aktual perlu diperbaiki untuk ETA sebelum perjalanan.')
        business_card(2, 'Data apa yang paling penting untuk meningkatkan estimasi?', 'Importance jarak 42,48%, zona pickup 31,58%, dan drop-off 20,19% pada Random Forest Spark.', 'Prioritaskan kualitas estimasi jarak rute dan identitas zona asal-tujuan.', 'Feature importance relatif, bukan hubungan sebab-akibat. Fitur model Spark dan Scikit-learn berbeda.')
    if focus in ('Semua insight', 'Operasional zona'):
        business_card(3, 'Koridor mana yang harus diprioritaskan?', f"{s['top_od_origin']} → {s['top_od_dest']} = {as_int(s['top_od_trips'])} perjalanan (ekspor Neo4j).", 'Pilih koridor volume tinggi untuk evaluasi ketepatan ETA dan pemantauan pola pickup per jam.', 'Volume trip historis bukan pengukuran kemacetan atau permintaan yang tidak terpenuhi.')
        business_card(5, 'Zona mana yang berperan penting dalam jaringan?', f"{s['pagerank_zone']} mencatat PageRank {fmt_decimal(s['pagerank_value'], 6)}; Neo4j mengelompokkan {s['zones']} zona menjadi {s['community_count']} komunitas.", 'Gunakan sentralitas dan komunitas sebagai dasar segmentasi wilayah analisis dan prioritas pemeriksaan layanan.', 'Community ID bukan rating; kualitas komunitas belum tervalidasi dengan modularity di file ekspor.')
    if focus in ('Semua insight', 'Bandara & mobilitas'):
        business_card(4, 'Di mana arus keberangkatan jauh lebih besar daripada kedatangan?', f"{s['worst_flow_zone']} mempunyai net flow {as_int(s['worst_flow'])} perjalanan.", 'Pantau pickup bandara berdasarkan jam, tujuan, dan ketersediaan kendaraan.', 'Selisih net flow bukan jumlah taksi yang kurang; data perjalanan kosong/vehicle status tidak tersedia.')
    st.success('Kesimpulan: Dashboard membantu menentukan prioritas analisis, bukan mengklaim optimasi armada atau penghematan operasional yang belum diuji.')

@cache_resource_compat(show_spinner=False)
def train_local_cached(file_path: str, mtime: float, sample_size: int):
    from local_model import sample_and_train
    return sample_and_train(file_path, sample_size)

def find_local_parquet():
    data_dir = ROOT / 'data' / 'private'
    if data_dir.exists():
        candidates = sorted(data_dir.glob('*.parquet'))
        return candidates[0] if candidates else None
    return None

@cache_data_compat(ttl=600, show_spinner=False)
def parquet_aggregate(path_string: str, mtime: float, start_date: str, end_date: str):
    import duckdb
    with duckdb.connect(database=':memory:') as con:
        daily = con.execute('\n\n            SELECT CAST(tpep_pickup_datetime AS DATE) AS tanggal,\n\n                   COUNT(*)::BIGINT AS perjalanan,\n\n                   SUM(total_amount) AS total_nominal,\n\n                   AVG(trip_distance) AS rata_jarak\n\n            FROM read_parquet(?)\n\n            WHERE CAST(tpep_pickup_datetime AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)\n\n              AND PULocationID BETWEEN 1 AND 263 AND DOLocationID BETWEEN 1 AND 263\n\n            GROUP BY 1 ORDER BY 1\n\n        ', [path_string, start_date, end_date]).df()
        hourly = con.execute('\n\n            SELECT HOUR(tpep_pickup_datetime) AS jam, COUNT(*)::BIGINT AS perjalanan\n\n            FROM read_parquet(?)\n\n            WHERE CAST(tpep_pickup_datetime AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)\n\n              AND PULocationID BETWEEN 1 AND 263 AND DOLocationID BETWEEN 1 AND 263\n\n            GROUP BY 1 ORDER BY 1\n\n        ', [path_string, start_date, end_date]).df()
    return (daily, hourly)

def data_page(data: dict, role: str):
    page_title('Sumber Data & Quality Control')
    m = data['manifest']
    st.warning('Belum direkonsiliasi: laporan terbaru menyebut dataset Januari 2025, sementara notebook ML menunjuk Januari 2026. Ekspor Neo4j tidak mempunyai kolom tanggal.')
    st.json(m, expanded=False)
    st.subheader('Verifikasi hasil ekspor')
    z = data['zones']
    a, b, c = st.columns(3)
    a.metric('Inbound total', as_int(z.inbound.sum()))
    b.metric('Outbound total', as_int(z.outbound.sum()))
    c.metric('Net flow total', as_int(z.net_flow.sum()))
    st.write('Neo4j constraint:')
    dataframe_compat(data['constraints'][['type', 'entityType', 'labelsOrTypes', 'properties']], use_container_width=True, hide_index=True)
    st.write('Data tersedia dalam repository: snapshot metrik ML dan tabel ekspor Neo4j. Dataset perjalanan lengkap tidak disertakan.')
    divider_compat()
    st.subheader('Mode opsional: Analisis Parquet lokal dengan DuckDB')
    file = find_local_parquet()
    if not file:
        st.info('Mode Parquet tidak aktif. Agar tidak membebani GitHub/Community Cloud, file Parquet tidak termasuk dalam ZIP. Untuk analisis lokal, taruh file di data/private/ (folder ini di-ignore oleh Git).')
    else:
        import re
        match = re.search('(20\\d{2})-(0[1-9]|1[0-2])', file.name)
        month_start = pd.Timestamp(f'{match.group(1)}-{match.group(2)}-01') if match else pd.Timestamp('2026-01-01')
        month_end = month_start + pd.offsets.MonthEnd(0)
        dates = st.date_input('Pilih rentang tanggal untuk menghitung agregasi', value=(month_start.date(), month_end.date()))
        if isinstance(dates, (tuple, list)) and len(dates) == 2:
            if st.button('Jalankan agregasi DuckDB', type='primary'):
                with st.spinner('Mengolah Parquet dengan DuckDB...'):
                    try:
                        daily, hourly = parquet_aggregate(str(file), file.stat().st_mtime, dates[0].isoformat(), dates[1].isoformat())
                        st.metric('Trip pada periode', as_int(daily.perjalanan.sum()) if not daily.empty else '0')
                        fig = px.line(daily, x='tanggal', y='perjalanan', markers=True, labels={'tanggal': 'Tanggal', 'perjalanan': 'Perjalanan'})
                        plot_chart(fig, 'parquet-daily', 370)
                        fig = px.bar(hourly, x='jam', y='perjalanan', labels={'jam': 'Jam pickup', 'perjalanan': 'Perjalanan'})
                        plot_chart(fig, 'parquet-hourly', 340)
                        if authorized(role, 'export'):
                            st.download_button('Ekspor agregat harian CSV', daily.to_csv(index=False).encode('utf-8'), 'nyc_tlc_daily_summary.csv', 'text/csv')
                    except Exception as exc:
                        st.error(f'Agregasi gagal: {exc}')
        else:
            st.info('Pilih dua tanggal untuk menjalankan query.')
    if authorized(role, 'export'):
        with st.expander('Ekspor snapshot zona hasil Neo4j'):
            st.download_button('Unduh 260 zona (CSV)', z.to_csv(index=False).encode('utf-8'), 'neo4j_zone_metrics.csv', 'text/csv')

def admin_page(users: dict):
    page_title('Administrasi Role-Based Access')
    rows = []
    for name, user in users.items():
        rows.append({'Username': name, 'Role': ROLE_LABELS.get(user.get('role'), 'Tidak diketahui'), 'Aktif': bool(user.get('active', True))})
    dataframe_compat(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    matrix = []
    for role in ROLE_LABELS:
        matrix.append({'Role': ROLE_LABELS[role], **{label: '' if action in PERMISSIONS[role] else '—' for label, action in PAGE_ROLES.items()}})
    dataframe_compat(pd.DataFrame(matrix), use_container_width=True, hide_index=True)
    st.info('Untuk menambah/mengubah/menonaktifkan pengguna pada versi deploy, perbarui [users.<username>] di Streamlit Community Cloud → App settings → Secrets. Akun tidak disimpan dalam file repo atau database lokal.')
    st.warning('RBAC dan session login ini untuk demonstrasi akademik. Untuk aplikasi produksi: gunakan OIDC/SSO, rate limiting terpusat, audit log persisten, HTTPS dan pengelolaan secret terkelola.')

def main():
    users = read_users()
    logged = st.session_state.get('auth_user')
    if not logged:
        login_view(users)
    access_guard(logged, users)
    role = logged['role']
    st.sidebar.title('NYC TLC')
    st.sidebar.write(f"Pengguna: {logged['username']}")
    st.sidebar.write(f'Role: {ROLE_LABELS[role]}')
    if st.sidebar.button('Keluar', use_container_width=True):
        st.session_state.pop('auth_user', None)
        rerun_compat()
    divider_compat(sidebar=True)
    allowed_pages = [name for name, p in PAGE_ROLES.items() if authorized(role, p)]
    page = st.sidebar.radio('Navigasi', allowed_pages)
    permission = PAGE_ROLES.get(page)
    if not authorized(role, permission):
        st.error('Anda tidak memiliki izin mengakses modul ini.')
        st.stop()
    try:
        data = read_snapshots_cached()
    except Exception as exc:
        st.error(f'Gagal membaca snapshot penelitian: {exc}')
        st.stop()
    divider_compat(sidebar=True)
    if page == 'Ringkasan Eksekutif':
        overview(data)
    elif page == 'Machine Learning':
        ml_page(data, role)
    elif page == 'Graph Analytics':
        graph_page(data)
    divider_compat()

@cache_data_compat(show_spinner=False)
def read_snapshots_cached():
    return read_snapshots()
if __name__ == '__main__':
    main()
