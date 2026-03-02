from typing import List, Dict
import numpy as np
import pandas as pd
import geopandas as gpd
from ca_markov_dicts import CATEGORY_COLOR
import datetime as dt


def process_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    '''
    From plot level to block level
    '''
    gdf = gdf.copy()

    gdf['SMP_idx'] = gdf['SMP'].str.split('-')
    gdf['SM'] = gdf['SMP_idx'].apply(lambda x: f'{x[0]}-{x[1]}')
    gdf['area'] = gdf.geometry.area

    gdf = gdf[gdf['CATEGORIA'] != 'UNIDENTIFIED'].copy()

    # Assign dominant category per block
    categorized = (gdf.groupby('SM').apply(lambda df: df.groupby('CATEGORIA')['area'].sum().idxmax()).reset_index(name='CATEGORIA'))

    blocks = gdf.dissolve(by='SM').reset_index()
    blocks = blocks.merge(categorized, on='SM', how='left')

    blocks['adj_block'] = compute_adjacency(blocks)

    return blocks


def plot_category_gdf(categorized, year):

    gdf = gpd.GeoDataFrame(categorized, geometry="geometry").to_crs(epsg=4326)

    import folium

    # Center map at dataset centroid
    center = gdf.geometry.centroid.iloc[0]
    m = folium.Map(location=[center.y, center.x], zoom_start=15)

    # Add GeoDataFrame directly
    folium.GeoJson(
        gdf,
        style_function=lambda feature: {
            "fillColor": CATEGORY_COLOR.get(
                feature["properties"]["CATEGORIA"], "gray"
            ),
            "color": "black",
            "weight": 1,
            "fillOpacity": 0.5,
        },
        tooltip=folium.GeoJsonTooltip(fields=["block"]),
        popup=folium.GeoJsonPopup(
            fields=["block", "CATEGORIA", "adj_block"],
            aliases=["Block:", "Category:", "Adjacent Blocks:"],
        ),
    ).add_to(m)

    m.save(f"{year}_{dt.datetime.now()}.html")

    return m


def compute_adjacency(blocks: gpd.GeoDataFrame) -> Dict[str, List[str]]:
    '''
    Get adjacency dict
    '''
    buffered = blocks.copy()
    buffered['geometry'] = buffered.geometry.buffer(30)

    joined = gpd.sjoin(buffered, buffered, how='inner', predicate='intersects')
    joined = joined[joined['block_left'] != joined['block_right']]

    adjacency = (joined.groupby('block_left')['block_right'].apply(list).to_dict())

    return adjacency


def combined_df(gdf_t0: gpd.GeoDataFrame, gdf_t1: gpd.GeoDataFrame, features: List[gpd.GeoDataFrame]) -> pd.DataFrame:
    '''
    Merging gdfs to create training and testing dataset for rf
    '''

    df = gdf_t0.merge(gdf_t1, on='SM', suffixes=('_x', '_y'))
    df['change'] = (df['CATEGORIA_x'] != df['CATEGORIA_y']).astype(int)

    categories = df['CATEGORIA_y'].unique()
    for cat in categories:
        df[f'to_{cat}'] = ((df['CATEGORIA_x'] != cat) &(df['CATEGORIA_y'] == cat)).astype(int)

    for feature_df in features:
        df = df.merge(feature_df, on='SM', how='left')
    # df = df.merge(dnpi, left_on='block', right_on='SM', how='left')
    # df = df.merge(hv[['SM', 'MEDIAN']], on='SM', how='left')
    # df = df.merge(zoning.groupby('SM')[['M2_CPU', 'M2TOT_ANT']].mean().reset_index(), on='SM', how='left')
    # df = df.merge(pop_density[['SM', 'DENSIDAD_P']], on='SM', how='left')

    return df


def transition_matrix(df_t0: gpd.GeoDataFrame, df_t1: gpd.GeoDataFrame) -> pd.DataFrame:
    '''
    Get Markov transition matrix
    '''
    df = df_t0[['SM', 'CATEGORIA']].merge(df_t1[['SM', 'CATEGORIA']], on='SM', suffixes=('_x', '_y'))

    matrix = (df.groupby(['CATEGORIA_x', 'CATEGORIA_y']).size().unstack(fill_value=0))

    matrix = matrix.div(matrix.sum(axis=1), axis=0)

    return matrix


def linear_ca(joined_predict):
    exploded = joined_predict[['block', 'adj_block_x']].explode('adj_block_x').rename(columns={'block': 'origin_block','adj_block_x': 'neighbor_block'})
    exploded = exploded.merge(joined_predict[['block', 'CATEGORIA_x']], left_on='neighbor_block', right_on='block', how='left')

    counts = exploded.groupby(['origin_block', 'CATEGORIA_x']).size().unstack(fill_value=0)
    counts.columns = [f"{col}_CA" for col in counts.columns]

    joined_predict = joined_predict.merge(counts, left_on='block', right_index=True, how='left')

    ca_cols = [c for c in joined_predict.columns if c.endswith('_CA')]
    joined_predict[ca_cols] = joined_predict[ca_cols].fillna(0)

    return joined_predict

def ca_markov(df: pd.DataFrame, final_gdf_lst: List[gpd.GeoDataFrame], alpha: float):
    '''
    Combine ML transition probabilities with spatial CA adjustments
    and empirical Markov constraints.
    '''
    joined_predict = linear_ca(df)

    tm = transition_matrix(final_gdf_lst[0], final_gdf_lst[1])

    # order of categories that algorithm will run
    no_change = np.diag(tm.to_numpy())
    category_order = [tm.columns[i][1] for i in np.argsort(no_change)]

    # calculate expected # of changed categories from each category
    cat_count = joined_predict.groupby('CATEGORIA_x').count()['block'].reset_index()
    tm.index.name = "CATEGORIA_x"
    change_matrix = tm.mul(cat_count.to_numpy(), axis=0).round()

    # initialize flagging and tracking vectors
    # changed = []
    joined_predict['not_changed'] = True

    # for each startign category
    for origin_cat in category_order:
        # take the maximum column cat num of rows and set category + "_CHANGE" to 1

        # assign categories in order of most to least likely change
        change_series = change_matrix.loc[origin_cat]
        '''idx = np.argsort(change_series)
        category_order_2 = change_matrix.columns[idx]
        category_order_2 = [x[1] for x in category_order_2]'''
        category_order_2 = [change_matrix.columns[i][1] for i in np.argsort(change_series)]
        for target_cat in category_order_2:
            num = int(change_series[('block', target_cat)])
            eligible = joined_predict[joined_predict['not_changed'] == True]
            top_index = eligible[origin_cat+'_TOTAL'].nlargest(num).index

            # update flags to keep track of changed plots
            joined_predict.loc[top_index, origin_cat+"_CHANGE"] = 1
            joined_predict.loc[top_index, 'predicted ending category'] = target_cat
            joined_predict.loc[top_index, 'not_changed'] = False

        joined_predict[origin_cat+"_CHANGE"] = joined_predict[origin_cat+"_CHANGE"].fillna(0)
        joined_predict[origin_cat+"_TOTAL"] = joined_predict[origin_cat+"_TOTAL"].fillna(0)

        # changed.extend(joined_predict[joined_predict[origin_cat + "_CHANGE"] == 1]['block'].tolist())
        #accuracy.append(len(joined_predict[(joined_predict[origin_cat+'_CHANGE']==1) & (joined_predict['to_'+origin_cat]==1)])/len(joined_predict[joined_predict['to_'+origin_cat]==1]))
    
    scores_cols = [column for column in joined_predict.columns if column.endswith('_TOTAL')]
    final_cols = ['SM', 'CATEGORIA_x', 'CATEGORIA_y','predicted_ending_category'].extend(scores_cols)
    final_df = joined_predict[final_cols].rename(columns={'CATEGORIA_x':'starting_category', 'CATEGORIA_y':'actual_ending_category'})

    return final_df
