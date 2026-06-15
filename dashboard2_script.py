import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(layout='wide', page_title='CT Real Estate: Assessment Accuracy')
st.title('CT Real Estate: Assessment Accuracy & Sales Ratio')

# --- Load & clean data ---
@st.cache_data
def load_data(path):
    df = pd.read_csv(path, low_memory=False)

    for col in ['Assessed Value', 'Sale Amount']:
        df[col] = (
            df[col].astype(str)
            .str.replace(r'[\$,]', '', regex=True)
            .replace('nan', None)
        )
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['Sales Ratio'] = pd.to_numeric(df['Sales Ratio'], errors='coerce')
    df['List Year'] = pd.to_numeric(df['List Year'], errors='coerce')

    residential_property_types = ['Single Family', 'Two Family', 'Three Family', 'Four Family', 'Condo']
    df['Property Type'] = np.where(
        df['Property Type'].isin(residential_property_types),
        'Residential',
        df['Property Type']
    )

    # Filter out invalid / non-arm's-length sales
    df = df[(df['Sale Amount'] > 1000) & (df['Sale Amount'] < 5_000_000)]
    df = df[(df['Assessed Value'] > 0)]

    # Filter out rows flagged with a Non Use Code
    df = df[df['Non Use Code'].isna()]

    # Filter out extreme sales ratios
    df = df[(df['Sales Ratio'] > 0) & (df['Sales Ratio'] < 3)]

    # Filter out rows with List Year as NA
    df = df[df['List Year'].notna()]
    df['List Year'] = df['List Year'].astype(int)

    return df

DATASET_PATH = 'Real_Estate_Sales_2001-2023_GL_20260612.csv'
df = load_data(DATASET_PATH)

# --- Sidebar filters ---
st.sidebar.header('Filters')

year_min, year_max = int(df['List Year'].min()), int(df['List Year'].max())
year_range = st.sidebar.slider('List Year range', year_min, year_max, (year_min, year_max))

prop_types = sorted(df['Property Type'].dropna().unique())
selected_props = st.sidebar.multiselect('Property Type', prop_types, default=prop_types)

res_types = sorted(df['Residential Type'].dropna().unique())
selected_res = st.sidebar.multiselect('Residential Type', res_types, default=res_types)

towns = sorted(df['Town'].dropna().unique())
selected_towns = st.sidebar.multiselect('Town (leave empty = all)', towns, default=[])

# --- Apply filters ---
mask = df['List Year'].between(year_range[0], year_range[1])

if selected_props:
    mask &= df['Property Type'].isin(selected_props) | df['Property Type'].isna()
if selected_res:
    mask &= df['Residential Type'].isin(selected_res) | df['Residential Type'].isna()
if selected_towns:
    mask &= df['Town'].isin(selected_towns)

df = df[mask]

st.markdown(f'**{len(df):,} sales** matching current filters')

# --- KPI row ---
k1, k2, k3 = st.columns(3)
k1.metric('Median Sales Ratio', f'{df['Sales Ratio'].median():.2f}')
k2.metric('Ideal Ratio', '1.00 (Assessed = Sale)')
under = (df['Sales Ratio'] < 0.9).mean() * 100
over = (df['Sales Ratio'] > 1.1).mean() * 100
k3.metric('% Outside ±10% of Fair Value', f'{under + over:.1f}%')

# --- Row 1: Sales Ratios Distribution + Scatter Plot ---
col1, col2 = st.columns(2)

with col1:
    fig = px.histogram(df,
                       x='Sales Ratio',
                       nbins=60,
                       title='Distribution of Sales Ratios',
                       height=400
    )
    fig.add_vline(x=1.0, line_dash='dash', line_color='red', annotation_text='Ideal (1.0)')

    st.plotly_chart(fig, width='stretch')

with col2:
    sample = df.sample(min(100000, len(df)), random_state=1)
    fig = px.scatter(
        sample,
        x='Sale Amount',
        y='Assessed Value',
        color='Property Type',
        opacity=0.5,
        hover_data=['Town', 'List Year'],
        title='Assessed Value vs Sale Amount',
        height=400
    )
    max_val = max(sample['Sale Amount'].max(), sample['Assessed Value'].max())
    fig.add_shape(type='line', x0=0, y0=0, x1=max_val, y1=max_val, line=dict(color='red', dash='dash'))

    st.plotly_chart(fig, width='stretch')

# --- Row 2: Sales Ratio by town + Over time ---
col3, col4 = st.columns(2)

with col3:
    town_stats = (
        df.groupby('Town')['Sales Ratio']
        .agg(['median', 'count'])
        .query('count >= 30')
        .sort_values('median', ascending=False)
        .reset_index()
    )
    top_bottom = pd.concat([town_stats.head(10), town_stats.tail(10)])
    fig = px.bar(top_bottom,
                 x='median',
                 y='Town',
                 orientation='h',
                 title='Median Sales Ratio by Town (Top/Bottom 10, min 30 sales)',
                 color='median',
                 color_continuous_scale='RdBu_r',
                 height=400
    )
    fig.add_vline(x=1.0, line_dash='dash', line_color='black')
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})

    st.plotly_chart(fig, width='stretch')

with col4:
    yearly_ratio = df.groupby('List Year')['Sales Ratio'].median().reset_index()
    fig = px.line(yearly_ratio,
                  x='List Year',
                  y='Sales Ratio',
                  markers=True,
                  title='Median Sales Ratio Over Time',
                  height=400
    )
    fig.add_hline(y=1.0, line_dash='dash', line_color='red', annotation_text='Ideal (1.0)')

    st.plotly_chart(fig, width='stretch')

# --- Row 3: Box plot per Residential Type ---
st.subheader('Sales Ratio Distribution by Residential Type')
box_df = df[df['Residential Type'].notna()]
fig = px.box(box_df,
             x='Residential Type',
             y='Sales Ratio',
             title='Sales Ratio by Residential Type',
             height=600
)
fig.add_hline(y=1.0, line_dash='dash', line_color='red', annotation_text='Ideal (1.0)')

st.plotly_chart(fig, width='stretch')
