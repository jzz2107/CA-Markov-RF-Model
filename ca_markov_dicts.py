"""
Module: ca_markov_dicts.py

Description:
Land-use category definitions and visualization colors.
Separated for modularity and clarity.
"""

CATEGORY_COLOR = {
    'INDUSTRIAL (Exclusivo)': '#d73027',
    'COMERCIAL (Exclusivo)': '#fc8d59',
    'OFICINAS (Exclusivo)': '#fee08b',
    'MIXTO DE ACTIVIDADES ECONOMICAS SIN USO COMERCIAL': '#d9ef8b',
    'EQUIPAMIENTO (Exclusivo)': '#91cf60',
    'MIXTO DE ACTIVIDADES ECONOMICAS CON USO COMERCIAL': '#1a9850',
    'OTROS (Exclusivos)': '#bdbdbd',
    'RESIDENCIAL BAJA DENSIDAD (Exclusivo)': '#4575b4',
    'RESIDENCIAL ALTA DENSIDAD MIXTO COMERCIAL': '#74add1',
    'RESIDENCIAL BAJA DENSIDAD MIXTO COMERCIAL': '#abd9e9',
    'RESIDENCIAL ALTA DENSIDAD (Exclusivo)': '#313695',
    'COMERCIAL MIXTO INDUSTRIAL': '#fdae61'
}

CATEGORIES = list(CATEGORY_COLOR.keys())