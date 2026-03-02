
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix

from ca_markov_functions import process_gdf, combined_df, run_model_split, ca_markov
from ca_markov_dicts import CATEGORIES

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def _process_feature_df(df, df_type=None):
    '''Renaming and slicing random forest feature dataframes for use'''

    if df_type == 'housing value':
        df = df[['SM', 'MEDIAN']].rename(columns={'MEDIAN': 'hv median'}).copy()
    if df_type == 'zoning':
        df= df.groupby('SM')[['M2_CPU', 'M2TOT_ANT']].mean().reset_index().rename(columns={'M2_CPU': 'zoning CPU', 'M2TOT_ANT': 'zoning ANT'}).copy()
    if df_type == 'pop density':
        df = df[['SM', 'DENSIDAD_P']].copy()
    df.columns = [name + '_ft' if name != 'SM' else name for name in df.columns]
    return df
        

def load_processed_data():
    '''Load shp files and process gdf for t0 and t1'''
    
    lu_08 = gpd.read_file('data/RUS_2008_CATEGORIES.shp')
    lu_16 = gpd.read_file('data/RUS_2016_CATEGORIES.shp')
    lu_24 = gpd.read_file('data/RUS_2024_CATEGORIES.shp')

    dnpi_2008 = _process_feature_df(gpd.read_file('data/DNPI_2008.shp'))
    dnpi_2016 = _process_feature_df(gpd.read_file('data/DNPI_2016.shp'))

    hv_2008 = _process_feature_df(gpd.read_file('data/Housing_Value_2008.shp'), df_type='housing value')
    hv_2016 = _process_feature_df(gpd.read_file('data/Housing_Value_2017.shp'), df_type='housing value')

    zoning_2008 = _process_feature_df(gpd.read_file('data/Zoning_2008.shp'), df_type='zoning')
    zoning_2016 = _process_feature_df(gpd.read_file('data/Zoning_2016.shp'), df_type='zoning')

    pop_density_2008 = _process_feature_df(gpd.read_file('data/PopulationDensity_2008.shp'), df_type='pop density')
    pop_density_2016 = _process_feature_df(gpd.read_file('data/PopulationDensity_2016.shp'), df_type='pop density')

    t0_dfs = [hv_2008, dnpi_2008, zoning_2008, pop_density_2008]
    t1_dfs = [hv_2016, dnpi_2016, zoning_2016, pop_density_2016]

    return lu_08, lu_16, lu_24, t0_dfs, t1_dfs


def get_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    param_grid = {
        'n_estimators': [300, 500, 700],  
        'max_depth': [None, 10, 20], 
        'min_samples_split': [2, 5, 10],  
        'min_samples_leaf': [1, 2, 4], 
        'max_features': ['sqrt', 'log2', None],
        'criterion': ['gini', 'entropy']
    }
    model = RandomForestClassifier(random_state=RANDOM_STATE ,n_jobs=-1)
    grid_search = GridSearchCV(estimator=model, 
                           param_grid=param_grid, 
                           cv=5, 
                           n_jobs=-1, 
                           scoring='f1')

    grid_search.fit(X_train, y_train)
    print("best parameters:", grid_search.best_params_)
    print("best F1 score:", grid_search.best_score_)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    print("random forest classification report:")
    print(classification_report(y_test, y_pred))

    print("random forest confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    return best_model


def main():

    lu_08, lu_16, lu_24, t0_dfs, t1_dfs = load_processed_data()

    gdf_list = [lu_08, lu_16, lu_24]
    processed = [process_gdf(gdf) for gdf in gdf_list]

    train_df = combined_df(processed[0], processed[1], t0_dfs)
    predict_df = combined_df(processed[1], processed[2], t1_dfs)

    x_columns = [column for column in train_df.columns if column.endswith('_ft')]

    # get transition potential map probabilities
    for category in CATEGORIES:
        print(f'Running grid search for {category}')
        y = train_df[f'to_{category}']
        X_train = train_df[x_columns]
        X_predict = predict_df[x_columns]
        model = get_model(X_train, y)
        probs = model.predict_proba(X_predict)

        scaled = (probs[:,1] - probs[:,1].min()) / (probs[:,1].max() - probs[:,1].min())
        predict_df[f'{category}_tpm'] = scaled

    # run ca markov
    final_df = ca_markov(predict_df, processed, 1)

    print('final model classification report:')
    print(classification_report(final_df['actual_ending_categories'], final_df['predicted_ending_categories']))

    print("final model confusion matrix:")
    print(confusion_matrix(final_df['actual_ending_categories'], final_df['predicted_ending_categories']))


if __name__ == '__main__':
    main()