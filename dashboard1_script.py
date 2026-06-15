import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import re

st.set_page_config(layout='wide', page_title='CT Real Estate: Market Trends & Geography')
st.title('CT Real Estate: Market Trends & Geography')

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

    df['List Year'] = pd.to_numeric(df['List Year'], errors='coerce')

    residential_property_types = ['Single Family', 'Two Family', 'Three Family', 'Four Family', 'Condo']
    df['Property Type'] = np.where(
        df['Property Type'].isin(residential_property_types),
        'Residential',
        df['Property Type']
    )

    # Filter out non-market transactions
    df = df[(df['Sale Amount'] > 1000) & (df['Sale Amount'] < 5_000_000)]
    df = df[(df['Assessed Value'] > 0)]

    # Filter out rows flagged with a Non Use Code
    df = df[df['Non Use Code'].isna()]

    # Filter out rows with List Year as NA
    df = df[df['List Year'].notna()]
    df['List Year'] = df['List Year'].astype(int)

    # Extract Lat/Lon from Location ('POINT (lon lat)')
    def parse_point(val):
        if pd.isna(val):
            return (None, None)
        m = re.match(r'POINT \(([-\d\.]+) ([-\d\.]+)\)', str(val))
        if m:
            return (float(m.group(2)), float(m.group(1)))
        return (None, None)

    coords = df['Location'].apply(parse_point)
    df['Latitude'] = coords.apply(lambda x: x[0])
    df['Longitude'] = coords.apply(lambda x: x[1])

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

# --- Row 1: Price trend + Volume trend ---
col1, col2 = st.columns(2)

with col1:
    yearly = df.groupby('List Year')['Sale Amount'].median().reset_index()
    fig = px.line(yearly,
                  x='List Year',
                  y='Sale Amount',
                  markers=True,
                  title='Median Sale Price by Year',
                  height=400
    )
    fig.update_layout(yaxis_title='Median Sale Amount ($)')

    st.plotly_chart(fig, width='stretch')

with col2:
    volume = df.groupby('List Year').size().reset_index(name='Sales Count')
    fig = px.bar(volume,
                 x='List Year',
                 y='Sales Count',
                 title='Sales Count by Year',
                 height=400
    )

    st.plotly_chart(fig, width='stretch')

# --- Row 2: Property type mix + Top towns ---
col3, col4 = st.columns(2)

with col3:
    mix = df.groupby(['List Year', 'Property Type']).size().reset_index(name='Count')

    # Get order of property types by total count across all years
    order = (
        mix.groupby('Property Type')['Count']
        .sum()
        .sort_values(ascending=True)
        .index.tolist()
    )

    fig = px.area(mix,
                  x='List Year',
                  y='Count',
                  color='Property Type',
                  category_orders={'Property Type': order},
                  title='Property Type Mix Over Time',
                  height=400)

    st.plotly_chart(fig, width='stretch')

with col4:
    top_towns = (
        df.groupby('Town')['Sale Amount']
        .median()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    fig = px.bar(top_towns,
                 x='Sale Amount',
                 y='Town',
                 orientation='h',
                 title='Top 15 Towns by Median Sale Price',
                 height=400)
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})

    st.plotly_chart(fig, width='stretch')

# --- Row 3: Map ---
st.subheader('Geographic Distribution of Sales')

map_df = df.dropna(subset=['Latitude', 'Longitude'])

fig = px.scatter_map(
    map_df,
    lat='Latitude',
    lon='Longitude',
    color='Property Type',
    hover_name='Town',
    hover_data={'Sale Amount': ':$,.0f', 'List Year': True},
    zoom=7,
    title='Sale Locations (colored by Property Type)',
    height=600
)
fig.update_layout(mapbox_style='open-street-map', margin={'r': 0, 't': 40, 'l': 0, 'b': 0})

st.plotly_chart(fig, width='stretch')
