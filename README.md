# Multi-basin-Rainfall–Runoff-Modelling-with-LLM-based-Zero-Shot Basin Generalization

Final project submission for DATA\*6400\*01: Machine Learning for Sequences (2026-04-10)

    ABSTRACT
    
    Predicting streamflow in ungauged basins remains a persistent challenge in hydrology. This study investigates whether large language models (LLMs) can provide improved watershed representations for regional rainfall-runoff modelling by transforming structured basin descriptors into natural-language summaries and embedding them as fixed-length vectors. The proposed framework consists of a language-modelling pipeline that generates basin descriptions and embeddings, and a sequence-based rainfall–runoff model that uses these embeddings as static context alongside daily meteorological inputs. 
    
    Using data from 328 gauged watersheds in southern Ontario, Canada, we evaluate the proposed approach against a calibrated conceptual model and a neural baseline conditioned on conventional numerical descriptors. Results show that embedding-based representations achieve the strongest overall performance in calibrated settings, indicating that language-derived descriptions can effectively encode hydrologically relevant information. In zero-shot experiments on held-out basins, performance degrades relative to calibrated models and numerical descriptors remain more robust. These findings suggest that language-based watershed representations are a viable alternative to traditional feature engineering and offer a promising direction for knowledge-based representation in hydrological modelling.

## Sub-directories

- `llm` -- LLM Pipeline: Analysis, Embedding, and Basin Description Generation

- `sequence` -- is a set of scripts used to prepare dynamic/forcing data, static variables and test sampling

- `modelling` -- contains model outputs. 
    - `GR4J` was built using the [Raven hydrological framework](https://raven.uwaterloo.ca/) and calibrated using the [Ostrich Optimization Software Toolkit](https://www.civil.uwaterloo.ca/envmodelling/Ostrich.html). A sample model build is given for WSC gauge [02EC002: BLACK RIVER NEAR WASHAGO](https://wateroffice.ec.gc.ca/report/data_availability_e.html?type=historical&station=02EC002&parameter_type=Flow+and+Level).
    - `LSTM-BL2-ensemble` contains the ensemble output of the baseline 2: LSTM model. (`LSTM-global-concat.py` runs the model)
    - `LSTM-Emb114-ensemble` contains the ensemble output of the LSTM model parameterized with embedded vector.
    - `dat` contains static and forcing data in the `training` directory.