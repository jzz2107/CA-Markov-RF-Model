# CA-Markov-RF Model Python Implementation

## Overview

This project implements a Cellular Automata Markov Random Forest (CA-Markov-RF) framework
to forecast urban functional zone transitions by block. A CA-Markov-RF model is a spatial prediction model
that combines:

- Temporal dynamics (Markov transition probabilities)
- Spatial neighborhood impacts (cellular automata rules)
- Socioecomomic factor effects (random forest model)

which encapsulates the various transformation drivers and dynamics of urban land-use changes. A spatial forecasting model that 
captures nonlinear relationships is useful in a variety of applications:

- Zoning policy impact evaluation
- Spatial economic activity forecasting
- Real estate or commercial developement strategies
- Urban resource allocation

## Data

The data is provided by Buenos Aires based real estate development company Terres and the Buenos Aires Urban Anthopology Team. Currently utilized
in the code are the following datasets:

- Pre-categorized land by plot (SMP) 
- Buildable Capacity 
- Housing Value 
- Population Density per block
- Daily Needs Proximity Index (DNPI)

Datasets must remain private at this moment.
